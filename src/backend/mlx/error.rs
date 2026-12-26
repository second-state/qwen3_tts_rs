// SPDX-License-Identifier: Apache-2.0

//! MLX error reporting.
//!
//! mlx-c catches each C++ exception, hands the message to a process-wide
//! handler and returns a non-zero status. Its default handler prints the
//! message and calls `exit(-1)`, which would end an API server on one bad
//! request. Record the message instead and let the Rust wrapper panic. The
//! tch backend behaves the same way: its tensor operations panic on error.

use super::ffi;
use std::cell::RefCell;
use std::ffi::{c_char, c_int, c_void, CStr};
use std::sync::Once;

thread_local! {
    // mlx-c calls the handler on the thread that made the failing call.
    static LAST_ERROR: RefCell<Option<String>> = const { RefCell::new(None) };
}

extern "C" fn record(msg: *const c_char, _data: *mut c_void) {
    let text = if msg.is_null() {
        String::from("unknown error")
    } else {
        // SAFETY: mlx-c passes a NUL-terminated buffer that outlives this call.
        let text = unsafe { CStr::from_ptr(msg) }.to_string_lossy();
        without_location(&text).to_owned()
    };
    // The slot can be gone while a thread shuts down. Losing the text is fine.
    let _ = LAST_ERROR.try_with(|slot| {
        if let Ok(mut slot) = slot.try_borrow_mut() {
            *slot = Some(text);
        }
    });
}

/// mlx-c appends " at <file>:<line>" for its own wrapper source. That is a
/// path on the build machine, which an API client has no use for.
fn without_location(message: &str) -> &str {
    match message.rsplit_once(" at ") {
        Some((text, location))
            if location.rsplit_once(':').is_some_and(|(file, line)| {
                file.ends_with(".cpp") && line.bytes().all(|b| b.is_ascii_digit())
            }) =>
        {
            text
        }
        _ => message,
    }
}

/// Replace the handler that exits the process. Cheap to call repeatedly.
pub(crate) fn install() {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        // SAFETY: `record` is a plain function that needs no state or destructor.
        unsafe { ffi::mlx_set_error_handler(Some(record), std::ptr::null_mut(), None) };
    });
}

/// Message of the most recent failed call on this thread, if any.
pub(crate) fn take() -> Option<String> {
    LAST_ERROR
        .try_with(|slot| slot.borrow_mut().take())
        .ok()
        .flatten()
}

/// Panic with the MLX message when a call reports failure.
#[track_caller]
pub(crate) fn check(status: c_int) {
    if status != 0 {
        let message = take().unwrap_or_else(|| format!("status {status}"));
        panic!("MLX error: {message}");
    }
}

#[cfg(test)]
mod tests {
    use crate::backend::mlx::{array::MlxArray, ffi::mlx_dtype::MLX_FLOAT32, io, ops};
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[test]
    fn failed_operation_panics_with_the_mlx_message_and_the_process_continues() {
        crate::tensor::Device::select("cpu").unwrap();
        let a = MlxArray::zeros(&[2, 3], MLX_FLOAT32);
        let b = MlxArray::zeros(&[4, 5], MLX_FLOAT32);

        // With mlx-c's default handler this call would end the test process.
        let panic = catch_unwind(AssertUnwindSafe(|| ops::matmul(&a, &b))).unwrap_err();
        let message = panic.downcast_ref::<String>().unwrap();
        assert!(message.starts_with("MLX error: "), "{message}");
        assert!(message.contains("matmul"), "{message}");
        assert!(!message.contains(".cpp"), "{message}");

        // The backend keeps working, and the message is not reported twice.
        assert_eq!(ops::add(&a, &a).to_vec_f32(), vec![0.; 6]);
        assert!(super::take().is_none());
    }

    #[test]
    fn build_machine_source_location_is_removed() {
        use super::without_location;
        assert_eq!(
            without_location("[conv] bad shape (1,6,1) at /build/mlx-c/mlx/c/ops.cpp:659"),
            "[conv] bad shape (1,6,1)"
        );
        // Only a trailing source location is removed.
        assert_eq!(without_location("look at this"), "look at this");
        assert_eq!(without_location("failed at step 3:x"), "failed at step 3:x");
    }

    #[test]
    fn missing_weights_file_is_an_error_with_the_mlx_reason() {
        let path = std::path::Path::new("/nonexistent/model.safetensors");
        let error = io::load_safetensors(path).unwrap_err();
        assert!(
            error.starts_with("Failed to load safetensors from"),
            "{error}"
        );
        assert!(error.contains("model.safetensors"), "{error}");
    }
}
