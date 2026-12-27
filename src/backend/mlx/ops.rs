// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Safe wrappers for MLX array operations.
#![allow(missing_docs)]

use super::array::MlxArray;
use super::error::check;
use super::ffi;
use super::stream::default_stream;

// ---------------------------------------------------------------------------
// Arithmetic
// ---------------------------------------------------------------------------

pub fn add(a: &MlxArray, b: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_add(&mut res.ptr, a.ptr, b.ptr, default_stream()) });
    res
}

pub fn subtract(a: &MlxArray, b: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_subtract(&mut res.ptr, a.ptr, b.ptr, default_stream()) });
    res
}

pub fn multiply(a: &MlxArray, b: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_multiply(&mut res.ptr, a.ptr, b.ptr, default_stream()) });
    res
}

pub fn divide(a: &MlxArray, b: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_divide(&mut res.ptr, a.ptr, b.ptr, default_stream()) });
    res
}

pub fn negative(a: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_negative(&mut res.ptr, a.ptr, default_stream()) });
    res
}

pub fn abs(a: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_abs(&mut res.ptr, a.ptr, default_stream()) });
    res
}

pub fn power(a: &MlxArray, b: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_power(&mut res.ptr, a.ptr, b.ptr, default_stream()) });
    res
}

pub fn maximum(a: &MlxArray, b: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_maximum(&mut res.ptr, a.ptr, b.ptr, default_stream()) });
    res
}

pub fn minimum(a: &MlxArray, b: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_minimum(&mut res.ptr, a.ptr, b.ptr, default_stream()) });
    res
}

pub fn clip(a: &MlxArray, min: &MlxArray, max: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_clip(&mut res.ptr, a.ptr, min.ptr, max.ptr, default_stream()) });
    res
}

// ---------------------------------------------------------------------------
// Matrix multiplication
// ---------------------------------------------------------------------------

pub fn matmul(a: &MlxArray, b: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_matmul(&mut res.ptr, a.ptr, b.ptr, default_stream()) });
    res
}

// ---------------------------------------------------------------------------
// Shape manipulation
// ---------------------------------------------------------------------------

pub fn reshape(a: &MlxArray, shape: &[i32]) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe {
        ffi::mlx_reshape(
            &mut res.ptr,
            a.ptr,
            shape.as_ptr(),
            shape.len(),
            default_stream(),
        )
    });
    res
}

pub fn transpose(a: &MlxArray, axes: &[i32]) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe {
        ffi::mlx_transpose_axes(
            &mut res.ptr,
            a.ptr,
            axes.as_ptr(),
            axes.len(),
            default_stream(),
        )
    });
    res
}

pub fn swapaxes(a: &MlxArray, axis1: i32, axis2: i32) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_swapaxes(&mut res.ptr, a.ptr, axis1, axis2, default_stream()) });
    res
}

pub fn expand_dims(a: &MlxArray, axes: &[i32]) -> MlxArray {
    // MLX C API expand_dims takes a single axis.
    // For multiple axes, apply expand_dims iteratively.
    let mut result = a.clone();
    for &axis in axes {
        let mut res = MlxArray::empty();
        check(unsafe { ffi::mlx_expand_dims(&mut res.ptr, result.ptr, axis, default_stream()) });
        result = res;
    }
    result
}

pub fn squeeze(a: &MlxArray, axes: &[i32]) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe {
        ffi::mlx_squeeze_axes(
            &mut res.ptr,
            a.ptr,
            axes.as_ptr(),
            axes.len(),
            default_stream(),
        )
    });
    res
}

pub fn slice(a: &MlxArray, start: &[i32], stop: &[i32], strides: &[i32]) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe {
        ffi::mlx_slice(
            &mut res.ptr,
            a.ptr,
            start.as_ptr(),
            start.len(),
            stop.as_ptr(),
            stop.len(),
            strides.as_ptr(),
            strides.len(),
            default_stream(),
        )
    });
    res
}

pub fn broadcast_to(a: &MlxArray, shape: &[i32]) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe {
        ffi::mlx_broadcast_to(
            &mut res.ptr,
            a.ptr,
            shape.as_ptr(),
            shape.len(),
            default_stream(),
        )
    });
    res
}

pub fn flatten(a: &MlxArray, start_axis: i32, end_axis: i32) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_flatten(&mut res.ptr, a.ptr, start_axis, end_axis, default_stream()) });
    res
}

// ---------------------------------------------------------------------------
// Concatenation
// ---------------------------------------------------------------------------

pub fn concatenate(arrays: &[&MlxArray], axis: i32) -> MlxArray {
    let vec = unsafe { ffi::mlx_vector_array_new() };
    for a in arrays {
        check(unsafe { ffi::mlx_vector_array_append_value(vec, a.ptr) });
    }
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_concatenate_axis(&mut res.ptr, vec, axis, default_stream()) });
    unsafe { ffi::mlx_vector_array_free(vec) };
    res
}

pub fn stack(arrays: &[&MlxArray], axis: i32) -> MlxArray {
    let vec = unsafe { ffi::mlx_vector_array_new() };
    for a in arrays {
        check(unsafe { ffi::mlx_vector_array_append_value(vec, a.ptr) });
    }
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_stack_axis(&mut res.ptr, vec, axis, default_stream()) });
    unsafe { ffi::mlx_vector_array_free(vec) };
    res
}

// ---------------------------------------------------------------------------
// Indexing
// ---------------------------------------------------------------------------

pub fn take(a: &MlxArray, indices: &MlxArray, axis: i32) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_take_axis(&mut res.ptr, a.ptr, indices.ptr, axis, default_stream()) });
    res
}

pub fn take_along_axis(a: &MlxArray, indices: &MlxArray, axis: i32) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe {
        ffi::mlx_take_along_axis(&mut res.ptr, a.ptr, indices.ptr, axis, default_stream())
    });
    res
}

// ---------------------------------------------------------------------------
// Reduction
// ---------------------------------------------------------------------------

pub fn sum(a: &MlxArray, axes: &[i32], keepdims: bool) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe {
        ffi::mlx_sum_axes(
            &mut res.ptr,
            a.ptr,
            axes.as_ptr(),
            axes.len(),
            keepdims,
            default_stream(),
        )
    });
    res
}

pub fn mean(a: &MlxArray, axes: &[i32], keepdims: bool) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe {
        ffi::mlx_mean_axes(
            &mut res.ptr,
            a.ptr,
            axes.as_ptr(),
            axes.len(),
            keepdims,
            default_stream(),
        )
    });
    res
}

pub fn var(a: &MlxArray, axes: &[i32], keepdims: bool, ddof: i32) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe {
        ffi::mlx_var_axes(
            &mut res.ptr,
            a.ptr,
            axes.as_ptr(),
            axes.len(),
            keepdims,
            ddof,
            default_stream(),
        )
    });
    res
}

pub fn mean_all(a: &MlxArray, keepdims: bool) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_mean(&mut res.ptr, a.ptr, keepdims, default_stream()) });
    res
}

pub fn argmax(a: &MlxArray, axis: i32, keepdims: bool) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_argmax_axis(&mut res.ptr, a.ptr, axis, keepdims, default_stream()) });
    res
}

pub fn argmin(a: &MlxArray, axis: i32, keepdims: bool) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_argmin_axis(&mut res.ptr, a.ptr, axis, keepdims, default_stream()) });
    res
}

// ---------------------------------------------------------------------------
// Math functions
// ---------------------------------------------------------------------------

pub fn exp(a: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_exp(&mut res.ptr, a.ptr, default_stream()) });
    res
}

pub fn log(a: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_log(&mut res.ptr, a.ptr, default_stream()) });
    res
}

pub fn sqrt(a: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_sqrt(&mut res.ptr, a.ptr, default_stream()) });
    res
}

pub fn rsqrt(a: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_rsqrt(&mut res.ptr, a.ptr, default_stream()) });
    res
}

pub fn sin(a: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_sin(&mut res.ptr, a.ptr, default_stream()) });
    res
}

pub fn cos(a: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_cos(&mut res.ptr, a.ptr, default_stream()) });
    res
}

pub fn sigmoid(a: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_sigmoid(&mut res.ptr, a.ptr, default_stream()) });
    res
}

pub fn tanh(a: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_tanh(&mut res.ptr, a.ptr, default_stream()) });
    res
}

// ---------------------------------------------------------------------------
// Activation helpers
// ---------------------------------------------------------------------------

pub fn softmax(a: &MlxArray, axes: &[i32]) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe {
        ffi::mlx_softmax_axes(
            &mut res.ptr,
            a.ptr,
            axes.as_ptr(),
            axes.len(),
            true, // precise – required for numerically stable sampling
            default_stream(),
        )
    });
    res
}

/// relu(x) = max(x, 0)
pub fn relu(a: &MlxArray) -> MlxArray {
    let zero = MlxArray::scalar_f32(0.0);
    maximum(a, &zero)
}

/// silu(x) = x * sigmoid(x)
pub fn silu(a: &MlxArray) -> MlxArray {
    let sig = sigmoid(a);
    multiply(a, &sig)
}

/// gelu(x) ≈ x * sigmoid(1.702 * x) (fast approximation)
pub fn gelu(a: &MlxArray) -> MlxArray {
    let coeff = MlxArray::scalar_f32(1.702);
    let scaled = multiply(a, &coeff);
    let sig = sigmoid(&scaled);
    multiply(a, &sig)
}

/// elu(x) = x if x > 0, exp(x) - 1 otherwise
pub fn elu(a: &MlxArray) -> MlxArray {
    let zero = MlxArray::scalar_f32(0.0);
    let one = MlxArray::scalar_f32(1.0);
    let exp_a = exp(a);
    let exp_minus_one = subtract(&exp_a, &one);
    let cond = greater(a, &zero);
    where_cond(&cond, a, &exp_minus_one)
}

// ---------------------------------------------------------------------------
// Comparison / logical
// ---------------------------------------------------------------------------

pub fn less(a: &MlxArray, b: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_less(&mut res.ptr, a.ptr, b.ptr, default_stream()) });
    res
}

pub fn greater(a: &MlxArray, b: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_greater(&mut res.ptr, a.ptr, b.ptr, default_stream()) });
    res
}

pub fn equal(a: &MlxArray, b: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_equal(&mut res.ptr, a.ptr, b.ptr, default_stream()) });
    res
}

pub fn logical_or(a: &MlxArray, b: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_logical_or(&mut res.ptr, a.ptr, b.ptr, default_stream()) });
    res
}

pub fn logical_not(a: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_logical_not(&mut res.ptr, a.ptr, default_stream()) });
    res
}

pub fn where_cond(cond: &MlxArray, x: &MlxArray, y: &MlxArray) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_where(&mut res.ptr, cond.ptr, x.ptr, y.ptr, default_stream()) });
    res
}

// ---------------------------------------------------------------------------
// Triangular
// ---------------------------------------------------------------------------

pub fn triu(a: &MlxArray, k: i32) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_triu(&mut res.ptr, a.ptr, k, default_stream()) });
    res
}

pub fn tril(a: &MlxArray, k: i32) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_tril(&mut res.ptr, a.ptr, k, default_stream()) });
    res
}

// ---------------------------------------------------------------------------
// Top-k and sorting
// ---------------------------------------------------------------------------

fn optional_int(value: i32) -> ffi::mlx_optional_int {
    ffi::mlx_optional_int {
        value,
        has_value: true,
    }
}

/// Affine quantization of a weight matrix in groups along its last axis.
/// Returns the packed weights, the scales and the biases.
pub fn quantize(w: &MlxArray, group_size: i32, bits: i32) -> (MlxArray, MlxArray, MlxArray) {
    let mut parts = unsafe { ffi::mlx_vector_array_new() };
    check(unsafe {
        ffi::mlx_quantize(
            &mut parts,
            w.ptr,
            optional_int(group_size),
            optional_int(bits),
            c"affine".as_ptr(),
            default_stream(),
        )
    });
    let part = |index| {
        let mut array = MlxArray::empty();
        check(unsafe { ffi::mlx_vector_array_get(&mut array.ptr, parts, index) });
        array
    };
    let result = (part(0), part(1), part(2));
    unsafe { ffi::mlx_vector_array_free(parts) };
    result
}

/// `x @ dequantize(w).T` without materializing the dequantized weights.
pub fn quantized_matmul(
    x: &MlxArray,
    w: &MlxArray,
    scales: &MlxArray,
    biases: &MlxArray,
    group_size: i32,
    bits: i32,
) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe {
        ffi::mlx_quantized_matmul(
            &mut res.ptr,
            x.ptr,
            w.ptr,
            scales.ptr,
            biases.ptr,
            true,
            optional_int(group_size),
            optional_int(bits),
            c"affine".as_ptr(),
            default_stream(),
        )
    });
    res
}

pub fn topk(a: &MlxArray, k: i32, axis: i32) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_topk_axis(&mut res.ptr, a.ptr, k, axis, default_stream()) });
    res
}

pub fn argsort(a: &MlxArray, axis: i32) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_argsort_axis(&mut res.ptr, a.ptr, axis, default_stream()) });
    res
}

// ---------------------------------------------------------------------------
// Convolution
// ---------------------------------------------------------------------------

pub fn conv1d(
    input: &MlxArray,
    weight: &MlxArray,
    stride: i32,
    padding: i32,
    dilation: i32,
    groups: i32,
) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe {
        ffi::mlx_conv1d(
            &mut res.ptr,
            input.ptr,
            weight.ptr,
            stride,
            padding,
            dilation,
            groups,
            default_stream(),
        )
    });
    res
}

pub fn conv_transpose1d(
    input: &MlxArray,
    weight: &MlxArray,
    stride: i32,
    padding: i32,
    dilation: i32,
    groups: i32,
) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe {
        ffi::mlx_conv_transpose1d(
            &mut res.ptr,
            input.ptr,
            weight.ptr,
            stride,
            padding,
            dilation,
            0, // output_padding
            groups,
            default_stream(),
        )
    });
    res
}

// ---------------------------------------------------------------------------
// Padding
// ---------------------------------------------------------------------------

pub fn pad(
    a: &MlxArray,
    axes: &[i32],
    low_pad: &[i32],
    high_pad: &[i32],
    val: &MlxArray,
) -> MlxArray {
    let mut res = MlxArray::empty();
    let mode = c"constant".as_ptr();
    check(unsafe {
        ffi::mlx_pad(
            &mut res.ptr,
            a.ptr,
            axes.as_ptr(),
            axes.len(),
            low_pad.as_ptr(),
            low_pad.len(),
            high_pad.as_ptr(),
            high_pad.len(),
            val.ptr,
            mode,
            default_stream(),
        )
    });
    res
}

// ---------------------------------------------------------------------------
// Fast ML ops
// ---------------------------------------------------------------------------

pub fn fast_rms_norm(x: &MlxArray, weight: &MlxArray, eps: f32) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe {
        ffi::mlx_fast_rms_norm(&mut res.ptr, x.ptr, weight.ptr, eps, default_stream())
    });
    res
}

pub fn fast_layer_norm(
    x: &MlxArray,
    weight: &MlxArray,
    bias: Option<&MlxArray>,
    eps: f32,
) -> MlxArray {
    let mut res = MlxArray::empty();
    let bias_ptr = bias.map_or(std::ptr::null_mut(), |b| b.ptr);
    check(unsafe {
        ffi::mlx_fast_layer_norm(
            &mut res.ptr,
            x.ptr,
            weight.ptr,
            bias_ptr,
            eps,
            default_stream(),
        )
    });
    res
}

pub fn fast_rope(
    x: &MlxArray,
    dims: i32,
    traditional: bool,
    base: Option<&MlxArray>,
    scale: f32,
    offset: i32,
) -> MlxArray {
    let mut res = MlxArray::empty();
    let opt_base = match base {
        Some(_b) => {
            // Extract scalar float from the base array
            let val = _b.item_f32();
            ffi::mlx_optional_float {
                value: val,
                has_value: true,
            }
        }
        None => ffi::mlx_optional_float {
            value: 0.0,
            has_value: false,
        },
    };
    let freqs_ptr: ffi::mlx_array = std::ptr::null_mut(); // no custom freqs
    check(unsafe {
        ffi::mlx_fast_rope(
            &mut res.ptr,
            x.ptr,
            dims,
            traditional,
            opt_base,
            scale,
            offset,
            freqs_ptr,
            default_stream(),
        )
    });
    res
}

pub fn fast_scaled_dot_product_attention(
    queries: &MlxArray,
    keys: &MlxArray,
    values: &MlxArray,
    scale: f32,
    mask: Option<&MlxArray>,
) -> MlxArray {
    let mut res = MlxArray::empty();
    let mask_arr = mask.map_or(std::ptr::null_mut(), |m| m.ptr);
    // mask_mode must be a valid C string (never null!).
    // Valid values: "" (default/auto), "causal", "array".
    // "" with a mask_arr uses the array mask; "" without uses no mask.
    let mask_mode = c"".as_ptr();
    let sinks: ffi::mlx_array = std::ptr::null_mut();
    check(unsafe {
        ffi::mlx_fast_scaled_dot_product_attention(
            &mut res.ptr,
            queries.ptr,
            keys.ptr,
            values.ptr,
            scale,
            mask_mode,
            mask_arr,
            sinks,
            default_stream(),
        )
    });
    res
}

// ---------------------------------------------------------------------------
// FFT
// ---------------------------------------------------------------------------

pub fn rfft(a: &MlxArray, n: i32, axis: i32) -> MlxArray {
    let mut res = MlxArray::empty();
    check(unsafe { ffi::mlx_fft_rfft(&mut res.ptr, a.ptr, n, axis, default_stream()) });
    res
}

// ---------------------------------------------------------------------------
// Random
// ---------------------------------------------------------------------------

pub fn random_categorical(logits: &MlxArray, axis: i32, _num_samples: i32) -> MlxArray {
    let mut key = MlxArray::empty();
    check(unsafe { ffi::mlx_random_key(&mut key.ptr, rand_seed()) });
    let mut res = MlxArray::empty();
    check(unsafe {
        ffi::mlx_random_categorical(&mut res.ptr, logits.ptr, axis, key.ptr, default_stream())
    });
    res
}

/// Generate a pseudo-random seed from system entropy.
fn rand_seed() -> u64 {
    use std::time::SystemTime;
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(42)
}
