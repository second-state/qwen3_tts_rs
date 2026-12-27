// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Safe Rust wrapper around MLX arrays.
//!
//! `MlxArray` provides RAII memory management (Drop) and safe methods
//! for creating, manipulating, and reading MLX arrays.

use super::error::check;
use super::ffi;
use super::stream::default_stream;
use std::fmt;

/// Safe wrapper around an MLX array handle.
///
/// MLX arrays are lazily evaluated. Operations build a computation graph
/// that is only materialized when `eval()` is called (or implicitly when
/// reading data).
pub struct MlxArray {
    pub(crate) ptr: ffi::mlx_array,
}

// MLX arrays are reference-counted and thread-safe.
unsafe impl Send for MlxArray {}
unsafe impl Sync for MlxArray {}

impl Drop for MlxArray {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::mlx_array_free(self.ptr) };
        }
    }
}

impl Clone for MlxArray {
    fn clone(&self) -> Self {
        // MLX arrays are reference-counted internally.
        // Creating a new handle increments the reference count.
        let mut new_ptr = unsafe { ffi::mlx_array_new() };
        check(unsafe { ffi::mlx_array_set(&mut new_ptr, self.ptr) });
        Self { ptr: new_ptr }
    }
}

impl fmt::Debug for MlxArray {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let shape = self.shape();
        let dtype = self.dtype();
        write!(f, "MlxArray(shape={:?}, dtype={:?})", shape, dtype)
    }
}

impl MlxArray {
    /// Create an uninitialized array handle.
    pub(crate) fn empty() -> Self {
        let ptr = unsafe { ffi::mlx_array_new() };
        Self { ptr }
    }

    /// Wrap a raw MLX array pointer. Takes ownership.
    pub(crate) fn from_raw(ptr: ffi::mlx_array) -> Self {
        Self { ptr }
    }

    // -----------------------------------------------------------------------
    // Creation
    // -----------------------------------------------------------------------

    /// Create array from a float32 slice with the given shape.
    pub fn from_f32(data: &[f32], shape: &[i32]) -> Self {
        let ptr = unsafe {
            ffi::mlx_array_new_data(
                data.as_ptr() as *const _,
                shape.as_ptr(),
                shape.len() as i32,
                ffi::mlx_dtype::MLX_FLOAT32,
            )
        };
        debug_assert!(!ptr.is_null(), "mlx_array_new_data failed");
        Self::from_raw(ptr)
    }

    /// Create array from an i64 slice with the given shape.
    pub fn from_i64(data: &[i64], shape: &[i32]) -> Self {
        let ptr = unsafe {
            ffi::mlx_array_new_data(
                data.as_ptr() as *const _,
                shape.as_ptr(),
                shape.len() as i32,
                ffi::mlx_dtype::MLX_INT64,
            )
        };
        debug_assert!(!ptr.is_null(), "mlx_array_new_data failed");
        Self::from_raw(ptr)
    }

    /// Create array from an i32 slice with the given shape.
    pub fn from_i32(data: &[i32], shape: &[i32]) -> Self {
        let ptr = unsafe {
            ffi::mlx_array_new_data(
                data.as_ptr() as *const _,
                shape.as_ptr(),
                shape.len() as i32,
                ffi::mlx_dtype::MLX_INT32,
            )
        };
        debug_assert!(!ptr.is_null(), "mlx_array_new_data failed");
        Self::from_raw(ptr)
    }

    /// Create array from a bool slice with the given shape.
    pub fn from_bool(data: &[bool], shape: &[i32]) -> Self {
        let ptr = unsafe {
            ffi::mlx_array_new_data(
                data.as_ptr() as *const _,
                shape.as_ptr(),
                shape.len() as i32,
                ffi::mlx_dtype::MLX_BOOL,
            )
        };
        debug_assert!(!ptr.is_null(), "mlx_array_new_data failed");
        Self::from_raw(ptr)
    }

    /// Create a scalar float32 array.
    pub fn scalar_f32(val: f32) -> Self {
        let ptr = unsafe { ffi::mlx_array_new_float(val) };
        Self::from_raw(ptr)
    }

    /// Create a scalar int32 array.
    pub fn scalar_i32(val: i32) -> Self {
        let ptr = unsafe { ffi::mlx_array_new_int(val) };
        Self::from_raw(ptr)
    }

    /// Create a scalar bool array.
    pub fn scalar_bool(val: bool) -> Self {
        let ptr = unsafe { ffi::mlx_array_new_bool(val) };
        Self::from_raw(ptr)
    }

    /// Create a zeros array with the given shape and dtype.
    pub fn zeros(shape: &[i32], dtype: ffi::mlx_dtype) -> Self {
        let mut res = Self::empty();
        let s = default_stream();
        check(unsafe { ffi::mlx_zeros(&mut res.ptr, shape.as_ptr(), shape.len(), dtype, s) });
        res
    }

    /// Create a ones array with the given shape and dtype.
    pub fn ones(shape: &[i32], dtype: ffi::mlx_dtype) -> Self {
        let mut res = Self::empty();
        let s = default_stream();
        check(unsafe { ffi::mlx_ones(&mut res.ptr, shape.as_ptr(), shape.len(), dtype, s) });
        res
    }

    /// Create an arange array.
    pub fn arange(start: f64, stop: f64, step: f64, dtype: ffi::mlx_dtype) -> Self {
        let mut res = Self::empty();
        let s = default_stream();
        check(unsafe { ffi::mlx_arange(&mut res.ptr, start, stop, step, dtype, s) });
        res
    }

    /// Create a full array (all elements set to `val`).
    pub fn full(shape: &[i32], val: &MlxArray, dtype: ffi::mlx_dtype) -> Self {
        let mut res = Self::empty();
        let s = default_stream();
        check(unsafe {
            ffi::mlx_full(&mut res.ptr, shape.as_ptr(), shape.len(), val.ptr, dtype, s)
        });
        res
    }

    // -----------------------------------------------------------------------
    // Metadata
    // -----------------------------------------------------------------------

    /// Number of dimensions.
    pub fn ndim(&self) -> i32 {
        unsafe { ffi::mlx_array_ndim(self.ptr) as i32 }
    }

    /// Shape along a specific dimension.
    pub fn shape_dim(&self, dim: i32) -> i32 {
        let shape_ptr = unsafe { ffi::mlx_array_shape(self.ptr) };
        assert!(!shape_ptr.is_null(), "shape pointer is null");
        unsafe { *shape_ptr.offset(dim as isize) }
    }

    /// Full shape as a vector.
    pub fn shape(&self) -> Vec<i32> {
        let ndim = self.ndim();
        let shape_ptr = unsafe { ffi::mlx_array_shape(self.ptr) };
        assert!(!shape_ptr.is_null(), "shape pointer is null");
        unsafe { std::slice::from_raw_parts(shape_ptr, ndim as usize).to_vec() }
    }

    /// Total number of elements.
    pub fn size(&self) -> i32 {
        unsafe { ffi::mlx_array_size(self.ptr) as i32 }
    }

    /// Data type.
    pub fn dtype(&self) -> ffi::mlx_dtype {
        unsafe { ffi::mlx_array_dtype(self.ptr) }
    }

    // -----------------------------------------------------------------------
    // Evaluation and data access
    // -----------------------------------------------------------------------

    /// Evaluate the array (materialize the computation graph).
    /// Must be called before reading data.
    pub fn eval(&self) {
        check(unsafe { ffi::mlx_array_eval(self.ptr) });
    }

    /// Start evaluating the arrays and return at once. A later read of any
    /// of them, or of an array that depends on them, waits for the result.
    pub fn async_eval(arrays: &[&Self]) {
        let outputs = unsafe { ffi::mlx_vector_array_new() };
        for array in arrays {
            check(unsafe { ffi::mlx_vector_array_append_value(outputs, array.ptr) });
        }
        let status = unsafe { ffi::mlx_async_eval(outputs) };
        unsafe { ffi::mlx_vector_array_free(outputs) };
        check(status);
    }

    /// Evaluate and return the array in row-major storage. A slice, a
    /// transpose or a no-op cast can leave a strided view of other storage,
    /// which must not be read as if it were packed.
    pub(crate) fn row_major(&self) -> Self {
        let mut rows = Self::empty();
        check(unsafe { ffi::mlx_contiguous(&mut rows.ptr, self.ptr, false, default_stream()) });
        check(unsafe { ffi::mlx_array_eval(rows.ptr) });
        rows
    }

    /// Read float32 data in logical row-major order, including strided views.
    pub fn to_vec_f32(&self) -> Vec<f32> {
        let size = self.size() as usize;
        if size == 0 {
            return Vec::new();
        }
        let rows = self.row_major();
        let ptr = unsafe { ffi::mlx_array_data_float32(rows.ptr) };
        assert!(!ptr.is_null(), "data pointer is null after eval");
        // SAFETY: rows owns the evaluated contiguous f32 storage until the copy completes.
        unsafe { std::slice::from_raw_parts(ptr, size).to_vec() }
    }

    /// Read int64 data in logical row-major order, including strided views.
    pub fn to_vec_i64(&self) -> Vec<i64> {
        assert_eq!(self.dtype(), ffi::mlx_dtype::MLX_INT64);
        let size = unsafe { ffi::mlx_array_size(self.ptr) };
        if size == 0 {
            return Vec::new();
        }
        let rows = self.row_major();
        let ptr = unsafe { ffi::mlx_array_data_int64(rows.ptr) };
        assert!(!ptr.is_null(), "data pointer is null after eval");
        // SAFETY: rows owns the evaluated contiguous i64 storage until the copy completes.
        unsafe { std::slice::from_raw_parts(ptr, size).to_vec() }
    }

    /// Read int32 data in logical row-major order, including strided views.
    pub fn to_vec_i32(&self) -> Vec<i32> {
        let size = self.size() as usize;
        if size == 0 {
            return Vec::new();
        }
        let rows = self.row_major();
        let ptr = unsafe { ffi::mlx_array_data_int32(rows.ptr) };
        assert!(!ptr.is_null(), "data pointer is null after eval");
        // SAFETY: rows owns the evaluated contiguous i32 storage until the copy completes.
        unsafe { std::slice::from_raw_parts(ptr, size).to_vec() }
    }

    /// Read a scalar float32 value. Calls eval automatically.
    pub fn item_f32(&self) -> f32 {
        self.eval();
        let mut val: f32 = 0.0;
        check(unsafe { ffi::mlx_array_item_float32(&mut val, self.ptr) });
        val
    }

    /// Read a scalar int64 value. Calls eval automatically.
    pub fn item_i64(&self) -> i64 {
        self.eval();
        let mut val: i64 = 0;
        check(unsafe { ffi::mlx_array_item_int64(&mut val, self.ptr) });
        val
    }

    /// Read a scalar int32 value. Calls eval automatically.
    pub fn item_i32(&self) -> i32 {
        self.eval();
        let mut val: i32 = 0;
        check(unsafe { ffi::mlx_array_item_int32(&mut val, self.ptr) });
        val
    }

    // -----------------------------------------------------------------------
    // Type conversion
    // -----------------------------------------------------------------------

    /// Cast array to a different dtype.
    pub fn astype(&self, dtype: ffi::mlx_dtype) -> Self {
        let mut res = Self::empty();
        let s = default_stream();
        check(unsafe { ffi::mlx_astype(&mut res.ptr, self.ptr, dtype, s) });
        res
    }
}
