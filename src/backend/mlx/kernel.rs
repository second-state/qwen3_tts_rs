// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Custom Metal kernels.
//!
//! MLX runs one GPU kernel per operation, and each kernel reads and writes
//! its whole input. A chain of elementwise operations over a large array
//! therefore moves the array through memory once per operation. A custom
//! kernel computes the chain in a single pass. MLX compiles the source the
//! first time the kernel runs. GPU stream only.

use super::array::MlxArray;
use super::error::check;
use super::ffi;
use super::stream::default_stream;
use std::ffi::{c_char, CString};
use std::sync::OnceLock;

/// A kernel that writes one output array, one thread per output element.
pub struct MetalKernel {
    ptr: ffi::mlx_fast_metal_kernel,
}

// The handle is created once and only read afterwards.
unsafe impl Send for MetalKernel {}
unsafe impl Sync for MetalKernel {}

impl MetalKernel {
    /// `source` is the body of the kernel. It sees each input under its
    /// name, `<name>_shape` when it mentions it, the output as `out`, the
    /// output element type as `T` and `thread_position_in_grid`.
    pub fn new(name: &str, inputs: &[&str], source: &str) -> Self {
        let text = |s: &str| CString::new(s).expect("kernel text has no NUL");
        let (name, source, header, out) = (text(name), text(source), text(""), text("out"));
        let inputs: Vec<CString> = inputs.iter().map(|s| text(s)).collect();
        let input_ptrs: Vec<*const c_char> = inputs.iter().map(|s| s.as_ptr()).collect();
        let output_ptrs = [out.as_ptr()];
        // SAFETY: mlx-c copies the strings before these calls return.
        let ptr = unsafe {
            let input_names =
                ffi::mlx_vector_string_new_data(input_ptrs.as_ptr(), input_ptrs.len());
            let output_names = ffi::mlx_vector_string_new_data(output_ptrs.as_ptr(), 1);
            let ptr = ffi::mlx_fast_metal_kernel_new(
                name.as_ptr(),
                input_names,
                output_names,
                source.as_ptr(),
                header.as_ptr(),
                true,
                false,
            );
            ffi::mlx_vector_string_free(input_names);
            ffi::mlx_vector_string_free(output_names);
            ptr
        };
        Self { ptr }
    }

    /// Run the kernel over `inputs` and return an array shaped like the first one.
    pub fn apply(&self, inputs: &[&MlxArray]) -> MlxArray {
        let like = inputs[0];
        let (shape, dtype) = (like.shape(), like.dtype());
        let mut result = MlxArray::empty();
        // SAFETY: every handle stays alive until the calls return, and each
        // status is checked before the next handle is used.
        unsafe {
            let config = ffi::mlx_fast_metal_kernel_config_new();
            let arrays = ffi::mlx_vector_array_new();
            let mut outputs = ffi::mlx_vector_array_new();
            let status = (|| {
                for input in inputs {
                    let status = ffi::mlx_vector_array_append_value(arrays, input.ptr);
                    if status != 0 {
                        return status;
                    }
                }
                let steps = [
                    ffi::mlx_fast_metal_kernel_config_add_output_arg(
                        config,
                        shape.as_ptr(),
                        shape.len(),
                        dtype,
                    ),
                    ffi::mlx_fast_metal_kernel_config_set_grid(config, like.size(), 1, 1),
                    ffi::mlx_fast_metal_kernel_config_set_thread_group(config, 256, 1, 1),
                    ffi::mlx_fast_metal_kernel_config_add_template_arg_dtype(
                        config,
                        c"T".as_ptr(),
                        dtype,
                    ),
                ];
                if let Some(&failed) = steps.iter().find(|&&status| status != 0) {
                    return failed;
                }
                let status = ffi::mlx_fast_metal_kernel_apply(
                    &mut outputs,
                    self.ptr,
                    arrays,
                    config,
                    default_stream(),
                );
                if status != 0 {
                    return status;
                }
                ffi::mlx_vector_array_get(&mut result.ptr, outputs, 0)
            })();
            ffi::mlx_vector_array_free(arrays);
            ffi::mlx_vector_array_free(outputs);
            ffi::mlx_fast_metal_kernel_config_free(config);
            check(status);
        }
        result
    }
}

/// `x + sin(x * a)^2 / b`, where `a` and `b` hold one value per entry of the
/// last axis of `x`. This is the Snake activation of the vocoder in one pass
/// instead of five. The result is bit-identical to the separate operations.
pub fn snake(x: &MlxArray, a: &MlxArray, b: &MlxArray) -> MlxArray {
    static KERNEL: OnceLock<MetalKernel> = OnceLock::new();
    KERNEL
        .get_or_init(|| {
            MetalKernel::new(
                "snake_beta",
                &["x", "a", "b"],
                "uint elem = thread_position_in_grid.x;
                 uint c = elem % a_shape[0];
                 T v = x[elem];
                 T s = metal::precise::sin(v * a[c]);
                 out[elem] = v + (s * s) / b[c];",
            )
        })
        .apply(&[x, a, b])
}
