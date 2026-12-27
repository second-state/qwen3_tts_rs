// SPDX-License-Identifier: Apache-2.0

//! Rows of the text embedding table, read from the checkpoint file.

use crate::error::{Qwen3TTSError, Result};
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

/// A safetensors header larger than this is not a model checkpoint.
const MAX_HEADER_BYTES: u64 = 256 << 20;

enum Format {
    Bf16,
    F32,
}

impl Format {
    fn bytes(&self) -> usize {
        match self {
            Format::Bf16 => 2,
            Format::F32 => 4,
        }
    }
}

/// A two-dimensional tensor of a safetensors file whose rows are read on
/// demand.
///
/// The text table is the largest tensor of a checkpoint: 622 MB, a sixth of
/// the 1.7B file and a third of the 0.6B one. A request uses a few dozen of
/// its 151,936 rows, so holding it in memory buys nothing.
pub(super) struct TextTable {
    file: File,
    /// Position of row 0 in the file.
    offset: u64,
    rows: usize,
    width: usize,
    format: Format,
}

impl TextTable {
    /// Open `name` in the safetensors file at `path`. Returns `None` when the
    /// tensor is missing, is not a matrix, or has an element type this
    /// reader does not convert.
    pub(super) fn open(path: &Path, name: &str) -> Result<Option<Self>> {
        let file = File::open(path)?;
        let mut length = [0u8; 8];
        file.read_exact_at(&mut length, 0)?;
        let length = u64::from_le_bytes(length);
        if length > MAX_HEADER_BYTES {
            return Err(Qwen3TTSError::ModelLoad(format!(
                "{} has a {length} byte safetensors header",
                path.display()
            )));
        }
        let mut header = vec![0u8; length as usize];
        file.read_exact_at(&mut header, 8)?;
        let header: serde_json::Value = serde_json::from_slice(&header)?;
        let Some(entry) = header.get(name) else {
            return Ok(None);
        };
        let format = match entry["dtype"].as_str() {
            Some("BF16") => Format::Bf16,
            Some("F32") => Format::F32,
            _ => return Ok(None),
        };
        let numbers = |key: &str| -> Option<Vec<u64>> {
            entry[key].as_array()?.iter().map(|v| v.as_u64()).collect()
        };
        let (Some(shape), Some(span)) = (numbers("shape"), numbers("data_offsets")) else {
            return Ok(None);
        };
        let ([rows, width], [start, end]) = (shape.as_slice(), span.as_slice()) else {
            return Ok(None);
        };
        let (rows, width) = (*rows as usize, *width as usize);
        if end.checked_sub(*start) != Some((rows * width * format.bytes()) as u64) {
            return Err(Qwen3TTSError::ModelLoad(format!(
                "{name} in {} does not span its shape",
                path.display()
            )));
        }
        Ok(Some(Self {
            file,
            offset: 8 + length + start,
            rows,
            width,
            format,
        }))
    }

    pub(super) fn shape(&self) -> [i64; 2] {
        [self.rows as i64, self.width as i64]
    }

    /// The rows `ids`, one after another, as FP32. BF16 widens exactly.
    pub(super) fn rows(&self, ids: &[i64]) -> Result<Vec<f32>> {
        let mut values = Vec::with_capacity(ids.len() * self.width);
        let mut row = vec![0u8; self.width * self.format.bytes()];
        for &id in ids {
            let index = usize::try_from(id)
                .ok()
                .filter(|index| *index < self.rows)
                .ok_or_else(|| {
                    Qwen3TTSError::InvalidInput(format!(
                        "Text token {id} is outside the table of {} rows",
                        self.rows
                    ))
                })?;
            let position = self.offset + (index * row.len()) as u64;
            self.file.read_exact_at(&mut row, position)?;
            match self.format {
                Format::Bf16 => values.extend(
                    row.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|b| f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16)),
                ),
                Format::F32 => values.extend(
                    row.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|b| f32::from_le_bytes(*b)),
                ),
            }
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Write a safetensors file with a tensor before and after `table`.
    fn checkpoint(dtype: &str, shape: [usize; 2], data: &[u8]) -> tempfile::NamedTempFile {
        let header = serde_json::json!({
            "__metadata__": {"format": "pt"},
            "before": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]},
            "table": {"dtype": dtype, "shape": shape, "data_offsets": [4, 4 + data.len()]},
            "after": {"dtype": "F32", "shape": [1], "data_offsets": [4 + data.len(), 8 + data.len()]},
        })
        .to_string();
        let mut file = tempfile::NamedTempFile::new().unwrap();
        file.write_all(&(header.len() as u64).to_le_bytes())
            .unwrap();
        file.write_all(header.as_bytes()).unwrap();
        file.write_all(&9f32.to_le_bytes()).unwrap();
        file.write_all(data).unwrap();
        file.write_all(&9f32.to_le_bytes()).unwrap();
        file.flush().unwrap();
        file
    }

    #[test]
    fn bf16_rows_come_back_in_the_order_asked_for() {
        // Values a BF16 holds exactly: its 16 bits are the top half of an FP32.
        let values = [1.0f32, -2.5, 0.375, 1024.0, -0.0078125, 3.0];
        let data: Vec<u8> = values
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        let file = checkpoint("BF16", [3, 2], &data);
        let table = TextTable::open(file.path(), "table").unwrap().unwrap();
        assert_eq!(table.shape(), [3, 2]);
        assert_eq!(
            table.rows(&[2, 0, 2, 1]).unwrap(),
            [-0.0078125, 3.0, 1.0, -2.5, -0.0078125, 3.0, 0.375, 1024.0]
        );
        assert!(table.rows(&[]).unwrap().is_empty());
    }

    #[test]
    fn fp32_rows_are_read_unchanged() {
        let values = [0.1f32, 0.2, 0.3, 0.4];
        let data: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let file = checkpoint("F32", [2, 2], &data);
        let table = TextTable::open(file.path(), "table").unwrap().unwrap();
        assert_eq!(table.rows(&[1]).unwrap(), [0.3, 0.4]);
    }

    #[test]
    fn a_row_outside_the_table_is_an_error() {
        let file = checkpoint("BF16", [2, 1], &[0; 4]);
        let table = TextTable::open(file.path(), "table").unwrap().unwrap();
        for id in [2, -1] {
            let error = table.rows(&[0, id]).unwrap_err().to_string();
            assert!(error.contains("outside the table of 2 rows"), "{error}");
        }
    }

    #[test]
    fn tensors_this_reader_cannot_serve_are_declined() {
        let file = checkpoint("F16", [2, 1], &[0; 4]);
        assert!(TextTable::open(file.path(), "table").unwrap().is_none());
        assert!(TextTable::open(file.path(), "missing").unwrap().is_none());
        // "before" has one dimension.
        assert!(TextTable::open(file.path(), "before").unwrap().is_none());
    }

    #[test]
    fn a_span_that_disagrees_with_the_shape_is_an_error() {
        let file = checkpoint("BF16", [3, 1], &[0; 4]);
        assert!(TextTable::open(file.path(), "table").is_err());
    }
}
