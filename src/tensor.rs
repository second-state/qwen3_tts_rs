// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Unified tensor abstraction over tch (libtorch) and MLX backends.
//!
//! This module provides `Tensor`, `Device`, `Precision` and `DType` types that work
//! identically regardless of which backend feature is enabled. All neural
//! network modules use these types instead of importing `tch` directly.

use std::path::Path;

// ---------------------------------------------------------------------------
// Precision and tensor element types
// ---------------------------------------------------------------------------

/// Inference precision for the Talker and CodePredictor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, clap::ValueEnum)]
pub enum Precision {
    /// BF16 on the MLX GPU, where it is the checkpoint's own format and
    /// about 1.6 times faster than FP32. FP32 everywhere else.
    #[default]
    Auto,
    /// Full precision, compatible with the original inference engine.
    Fp32,
    /// IEEE half precision.
    Fp16,
    /// Brain floating point, matching Qwen3's BF16 checkpoints.
    Bf16,
    /// 8-bit linear weights. libtorch CPU: one scale per output channel,
    /// FP32 activations. MLX GPU: MLX's affine scheme in groups of 64
    /// columns, BF16 activations.
    Int8,
}

impl Precision {
    /// The precision that `auto` stands for on `device`. Other values are
    /// returned unchanged.
    pub fn resolve(self, device: Device) -> Self {
        match self {
            Self::Auto if cfg!(feature = "mlx") && matches!(device, Device::Gpu(_)) => Self::Bf16,
            Self::Auto => Self::Fp32,
            chosen => chosen,
        }
    }

    /// Activation and cache dtype. INT8 only changes linear weight storage.
    /// `auto` must be resolved first; unresolved it means FP32.
    pub(crate) fn dtype(self) -> DType {
        match self {
            // MLX keeps BF16 activations beside its 8-bit weights.
            Self::Int8 if cfg!(feature = "mlx") => DType::BFloat16,
            Self::Auto | Self::Fp32 | Self::Int8 => DType::Float32,
            Self::Fp16 => DType::Float16,
            Self::Bf16 => DType::BFloat16,
        }
    }

    /// Probe the selected device before allocating the model. A device can
    /// support storing half tensors without supporting half matrix products.
    pub(crate) fn check(self, device: Device) -> crate::error::Result<()> {
        let this = self.resolve(device);
        if this != self {
            return this.check(device);
        }
        // MLX runs INT8 weights with BF16 activations on the GPU, so that
        // case continues to the half-precision probe below.
        let mlx_gpu = cfg!(feature = "mlx") && matches!(device, Device::Gpu(_));
        if self == Self::Int8 && !mlx_gpu {
            if cfg!(feature = "tch-backend") && device == Device::Cpu {
                return Ok(());
            }
            return Err(crate::error::Qwen3TTSError::Unsupported(
                "INT8 requires libtorch with --device cpu, or MLX with --device metal. Use --precision fp32 on other devices.".into(),
            ));
        }
        #[cfg(feature = "mlx")]
        device
            .init_mlx()
            .map_err(|e| crate::error::Qwen3TTSError::Unsupported(e.to_string()))?;
        if self == Self::Fp32 {
            return Ok(());
        }
        let dtype = self.dtype();
        let unsupported = |detail: &str| {
            crate::error::Qwen3TTSError::Unsupported(format!(
                "Cannot run {self} matrix multiplication on {device}: {detail}. Try --precision fp32."
            ))
        };
        #[cfg(feature = "tch-backend")]
        {
            let probe = || -> tch::Result<f64> {
                let x = tch::Tensor::f_ones([2, 16, 16], (dtype.into(), device.into()))?;
                let y = x.f_bmm(&x)?;
                y.f_double_value(&[0, 0, 0])
            };
            let value = probe().map_err(|e| unsupported(&e.to_string()))?;
            if value != 16.0 {
                return Err(unsupported("unexpected result"));
            }
        }
        #[cfg(feature = "mlx")]
        {
            use crate::backend::mlx::{array::MlxArray, ffi, stream};
            let shape = [2, 16, 16];
            let mut x = MlxArray::empty();
            let mut y = MlxArray::empty();
            let stream = stream::default_stream();
            // SAFETY: Both arrays, shape and stream stay alive through evaluation.
            // Short-circuit on errors before using each output handle.
            let ok = unsafe {
                ffi::mlx_ones(
                    &mut x.ptr,
                    shape.as_ptr(),
                    shape.len(),
                    dtype.into(),
                    stream,
                ) == 0
                    && ffi::mlx_matmul(&mut y.ptr, x.ptr, x.ptr, stream) == 0
                    && ffi::mlx_array_eval(y.ptr) == 0
            };
            if !ok {
                // The probe reads the status itself. Drop the recorded message.
                let reason = crate::backend::mlx::error::take();
                tracing::debug!("MLX dtype probe failed: {reason:?}");
                return Err(unsupported("MLX rejected the requested dtype"));
            }
            if y.dtype() != dtype.into() {
                return Err(unsupported("MLX rejected the requested dtype"));
            }
        }
        Ok(())
    }
}

impl std::fmt::Display for Precision {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Auto => "auto",
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
        })
    }
}

/// Tensor element data type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DType {
    /// 32-bit floating point (default for computation).
    Float32,
    /// 16-bit floating point.
    Float16,
    /// 16-bit brain floating point.
    BFloat16,
    /// 64-bit signed integer.
    Int64,
    /// 32-bit signed integer.
    Int32,
    /// Boolean.
    Bool,
}

#[cfg(feature = "tch-backend")]
impl From<DType> for tch::Kind {
    fn from(dt: DType) -> Self {
        match dt {
            DType::Float32 => tch::Kind::Float,
            DType::Float16 => tch::Kind::Half,
            DType::BFloat16 => tch::Kind::BFloat16,
            DType::Int64 => tch::Kind::Int64,
            DType::Int32 => tch::Kind::Int,
            DType::Bool => tch::Kind::Bool,
        }
    }
}

#[cfg(feature = "tch-backend")]
impl From<tch::Kind> for DType {
    fn from(kind: tch::Kind) -> Self {
        match kind {
            tch::Kind::Float => DType::Float32,
            tch::Kind::Half => DType::Float16,
            tch::Kind::BFloat16 => DType::BFloat16,
            tch::Kind::Int64 => DType::Int64,
            tch::Kind::Int => DType::Int32,
            tch::Kind::Bool => DType::Bool,
            _ => DType::Float32,
        }
    }
}

#[cfg(feature = "mlx")]
impl From<DType> for crate::backend::mlx::ffi::mlx_dtype {
    fn from(dt: DType) -> Self {
        use crate::backend::mlx::ffi::mlx_dtype::*;
        match dt {
            DType::Float32 => MLX_FLOAT32,
            DType::Float16 => MLX_FLOAT16,
            DType::BFloat16 => MLX_BFLOAT16,
            DType::Int64 => MLX_INT64,
            DType::Int32 => MLX_INT32,
            DType::Bool => MLX_BOOL,
        }
    }
}

#[cfg(feature = "mlx")]
impl From<crate::backend::mlx::ffi::mlx_dtype> for DType {
    fn from(dt: crate::backend::mlx::ffi::mlx_dtype) -> Self {
        use crate::backend::mlx::ffi::mlx_dtype::*;
        match dt {
            MLX_FLOAT32 | MLX_FLOAT64 => DType::Float32,
            MLX_FLOAT16 => DType::Float16,
            MLX_BFLOAT16 => DType::BFloat16,
            MLX_INT64 => DType::Int64,
            MLX_INT32 | MLX_INT8 | MLX_INT16 => DType::Int32,
            MLX_BOOL => DType::Bool,
            _ => DType::Float32,
        }
    }
}

// ---------------------------------------------------------------------------
// Device — compute device abstraction
// ---------------------------------------------------------------------------

/// Compute device.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {
    /// CPU computation.
    Cpu,
    /// GPU computation (CUDA for tch, Metal for MLX).
    Gpu(usize),
}

impl Device {
    /// Default GPU device (index 0).
    pub fn gpu() -> Self {
        Device::Gpu(0)
    }

    /// Resolve a CLI device before loading weights. Only auto may fall back to CPU.
    #[cfg(feature = "tch-backend")]
    pub fn select(name: &str) -> anyhow::Result<Self> {
        let index = match name {
            "cpu" => return Ok(Self::Cpu),
            "auto" | "gpu" | "cuda" => 0,
            _ => name
                .strip_prefix("cuda:")
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or_else(|| anyhow::anyhow!("Expected auto, cpu, cuda or cuda:N, got {name}"))?,
        };
        #[cfg(target_os = "linux")]
        if cfg!(libtorch_cuda) {
            // Cargo link arguments only cover this package's executables.
            // Downstream binaries may drop torch_cuda under --as-needed.
            // Load it before libtorch caches its first CUDA availability check.
            use std::sync::OnceLock;
            static CUDA: OnceLock<Result<libloading::Library, libloading::Error>> = OnceLock::new();
            let library = CUDA.get_or_init(|| {
                // SAFETY: Load the same libtorch dependency as our binaries
                // through the system loader. Keep its registered kernels alive
                // for the process lifetime and never access symbols directly.
                unsafe { libloading::Library::new("libtorch_cuda.so") }
            });
            if let Err(e) = library {
                if name != "auto" {
                    anyhow::bail!("Cannot load libtorch_cuda.so: {e}");
                }
                tracing::warn!("Cannot load libtorch_cuda.so, falling back to CPU: {e}");
                return Ok(Self::Cpu);
            }
        }
        if name == "auto" && !tch::Cuda::is_available() {
            return Ok(Self::Cpu);
        }
        let count = tch::Cuda::device_count();
        anyhow::ensure!(
            index < count as usize,
            "CUDA device {index} unavailable ({count} visible). Check the driver and CUDA libtorch build."
        );
        // Check kernel registration before attempting to move the model.
        if let Err(e) = tch::Tensor::f_zeros([1], (tch::Kind::Float, tch::Device::Cuda(index))) {
            if name != "auto" {
                anyhow::bail!("Cannot initialize CUDA device {index}: {e}");
            }
            tracing::warn!("CUDA initialization failed, falling back to CPU: {e}");
            return Ok(Self::Cpu);
        }
        Ok(Self::Gpu(index))
    }

    /// Resolve a CLI device and initialize the process-wide MLX stream.
    #[cfg(feature = "mlx")]
    pub fn select(name: &str) -> anyhow::Result<Self> {
        let device = match name {
            "cpu" => Self::Cpu,
            "auto" if !crate::backend::mlx::stream::metal_available() => Self::Cpu,
            "auto" | "metal" | "gpu" => Self::gpu(),
            _ => anyhow::bail!("Expected auto, cpu or metal, got {name}"),
        };
        device.init_mlx()?;
        Ok(device)
    }

    #[cfg(feature = "mlx")]
    fn init_mlx(self) -> anyhow::Result<()> {
        use crate::backend::mlx::stream;
        let gpu = match self {
            Self::Cpu => false,
            Self::Gpu(0) => {
                anyhow::ensure!(stream::metal_available(), "Metal GPU unavailable");
                true
            }
            Self::Gpu(index) => anyhow::bail!("Metal GPU {index} unavailable"),
        };
        stream::init_mlx(gpu);
        anyhow::ensure!(
            stream::using_gpu() == gpu,
            "MLX already initialized on another device"
        );
        Ok(())
    }
}

impl std::fmt::Display for Device {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cpu => write!(f, "cpu"),
            #[cfg(feature = "tch-backend")]
            Self::Gpu(index) => write!(f, "cuda:{index}"),
            #[cfg(feature = "mlx")]
            Self::Gpu(_) => write!(f, "metal"),
        }
    }
}

#[cfg(feature = "tch-backend")]
impl From<Device> for tch::Device {
    fn from(d: Device) -> Self {
        match d {
            Device::Cpu => tch::Device::Cpu,
            Device::Gpu(i) => tch::Device::Cuda(i),
        }
    }
}

#[cfg(feature = "tch-backend")]
impl From<tch::Device> for Device {
    fn from(d: tch::Device) -> Self {
        match d {
            tch::Device::Cpu => Device::Cpu,
            tch::Device::Cuda(i) => Device::Gpu(i),
            _ => Device::Cpu,
        }
    }
}

// ---------------------------------------------------------------------------
// Tensor — unified tensor type
// ---------------------------------------------------------------------------

/// Unified tensor type backed by either tch::Tensor or MLX array.
pub struct Tensor {
    #[cfg(feature = "tch-backend")]
    pub(crate) inner: tch::Tensor,

    #[cfg(feature = "mlx")]
    pub(crate) inner: crate::backend::mlx::array::MlxArray,
}

impl std::fmt::Debug for Tensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Tensor(shape={:?}, dtype={:?})",
            self.size(),
            self.kind()
        )
    }
}

impl Clone for Tensor {
    fn clone(&self) -> Self {
        #[cfg(feature = "tch-backend")]
        {
            Tensor {
                inner: self.inner.shallow_clone(),
            }
        }
        #[cfg(feature = "mlx")]
        {
            Tensor {
                inner: self.inner.clone(),
            }
        }
    }
}

// ===== tch backend implementation =====

#[cfg(feature = "tch-backend")]
#[allow(missing_docs)]
impl Tensor {
    /// Wrap a raw tch::Tensor.
    pub fn from_tch(t: tch::Tensor) -> Self {
        Tensor { inner: t }
    }

    /// Get the underlying tch::Tensor reference.
    pub fn as_tch(&self) -> &tch::Tensor {
        &self.inner
    }

    /// Consume and return the underlying tch::Tensor.
    pub fn into_tch(self) -> tch::Tensor {
        self.inner
    }

    // -- Creation --

    pub fn from_slice_f32(data: &[f32]) -> Self {
        Tensor::from_tch(tch::Tensor::from_slice(data))
    }

    pub fn from_slice_i64(data: &[i64]) -> Self {
        Tensor::from_tch(tch::Tensor::from_slice(data))
    }

    pub fn from_slice_i32(data: &[i32]) -> Self {
        Tensor::from_tch(tch::Tensor::from_slice(data))
    }

    pub fn zeros(shape: &[i64], dtype: DType, device: Device) -> Self {
        let opts = (tch::Kind::from(dtype), tch::Device::from(device));
        Tensor::from_tch(tch::Tensor::zeros(shape, opts))
    }

    pub fn ones(shape: &[i64], dtype: DType, device: Device) -> Self {
        let opts = (tch::Kind::from(dtype), tch::Device::from(device));
        Tensor::from_tch(tch::Tensor::ones(shape, opts))
    }

    pub fn full(shape: &[i64], val: f64, dtype: DType, device: Device) -> Self {
        let opts = (tch::Kind::from(dtype), tch::Device::from(device));
        Tensor::from_tch(tch::Tensor::full(shape, val, opts))
    }

    pub fn arange(start: i64, end: i64, device: Device) -> Self {
        let t =
            tch::Tensor::arange(end - start, (tch::Kind::Int64, tch::Device::from(device))) + start;
        Tensor::from_tch(t)
    }

    pub fn arange_f(start: f64, end: f64, step: f64, dtype: DType, device: Device) -> Self {
        let t = tch::Tensor::arange_start_step(
            start,
            end,
            step,
            (tch::Kind::from(dtype), tch::Device::from(device)),
        );
        Tensor::from_tch(t)
    }

    pub fn cat(tensors: &[Tensor], dim: i64) -> Self {
        let inner: Vec<&tch::Tensor> = tensors.iter().map(|t| &t.inner).collect();
        Tensor::from_tch(tch::Tensor::cat(&inner, dim))
    }

    pub fn stack(tensors: &[Tensor], dim: i64) -> Self {
        let inner: Vec<&tch::Tensor> = tensors.iter().map(|t| &t.inner).collect();
        Tensor::from_tch(tch::Tensor::stack(&inner, dim))
    }

    pub fn embedding(weight: &Tensor, indices: &Tensor) -> Self {
        Tensor::from_tch(tch::Tensor::embedding(
            &weight.inner,
            &indices.inner,
            -1,    // padding_idx (none)
            false, // scale_grad_by_freq
            false, // sparse
        ))
    }

    pub fn hann_window(size: i64, device: Device) -> Self {
        Tensor::from_tch(tch::Tensor::hann_window(
            size,
            (tch::Kind::Float, tch::Device::from(device)),
        ))
    }

    /// Load tensors from a safetensors file.
    pub fn load_safetensors(path: &Path) -> crate::error::Result<Vec<(String, Tensor)>> {
        let tensors = tch::Tensor::read_safetensors(path)?;
        Ok(tensors
            .into_iter()
            .map(|(name, t)| (name, Tensor::from_tch(t)))
            .collect())
    }

    // -- Shape --

    pub fn size(&self) -> Vec<i64> {
        self.inner.size()
    }

    pub fn dim(&self) -> usize {
        self.inner.dim()
    }

    pub fn numel(&self) -> i64 {
        self.inner.numel() as i64
    }

    pub fn view(&self, shape: &[i64]) -> Self {
        Tensor::from_tch(self.inner.view(shape))
    }

    pub fn reshape(&self, shape: &[i64]) -> Self {
        Tensor::from_tch(self.inner.reshape(shape))
    }

    pub fn narrow(&self, dim: i64, start: i64, len: i64) -> Self {
        Tensor::from_tch(self.inner.narrow(dim, start, len))
    }

    pub fn unsqueeze(&self, dim: i64) -> Self {
        Tensor::from_tch(self.inner.unsqueeze(dim))
    }

    pub fn squeeze_dim(&self, dim: i64) -> Self {
        Tensor::from_tch(self.inner.squeeze_dim(dim))
    }

    pub fn transpose(&self, dim0: i64, dim1: i64) -> Self {
        Tensor::from_tch(self.inner.transpose(dim0, dim1))
    }

    pub fn permute(&self, dims: &[i64]) -> Self {
        Tensor::from_tch(self.inner.permute(dims))
    }

    pub fn expand(&self, size: &[i64], implicit: bool) -> Self {
        Tensor::from_tch(self.inner.expand(size, implicit))
    }

    pub fn expand_as(&self, other: &Tensor) -> Self {
        Tensor::from_tch(self.inner.expand_as(&other.inner))
    }

    pub fn contiguous(&self) -> Self {
        Tensor::from_tch(self.inner.contiguous())
    }

    pub fn tr(&self) -> Self {
        Tensor::from_tch(self.inner.tr())
    }

    pub fn select(&self, dim: i64, index: i64) -> Self {
        Tensor::from_tch(self.inner.select(dim, index))
    }

    // -- Arithmetic --

    pub fn matmul(&self, other: &Tensor) -> Self {
        Tensor::from_tch(self.inner.matmul(&other.inner))
    }

    pub fn pow_scalar(&self, exp: f64) -> Self {
        Tensor::from_tch(self.inner.pow_tensor_scalar(exp))
    }

    pub fn neg(&self) -> Self {
        Tensor::from_tch(self.inner.neg())
    }

    pub fn clamp(&self, min: f64, max: f64) -> Self {
        Tensor::from_tch(self.inner.clamp(min, max))
    }

    pub fn clamp_min(&self, min: f64) -> Self {
        Tensor::from_tch(self.inner.clamp_min(min))
    }

    // -- Activations --

    pub fn softmax(&self, dim: i64) -> Self {
        Tensor::from_tch(self.inner.softmax(dim, tch::Kind::Float))
    }

    pub fn relu(&self) -> Self {
        Tensor::from_tch(self.inner.relu())
    }

    pub fn gelu(&self) -> Self {
        Tensor::from_tch(self.inner.gelu("none"))
    }

    pub fn elu(&self) -> Self {
        Tensor::from_tch(self.inner.elu())
    }

    pub fn silu(&self) -> Self {
        Tensor::from_tch(self.inner.silu())
    }

    pub fn sigmoid(&self) -> Self {
        Tensor::from_tch(self.inner.sigmoid())
    }

    pub fn tanh(&self) -> Self {
        Tensor::from_tch(self.inner.tanh())
    }

    pub fn sin(&self) -> Self {
        Tensor::from_tch(self.inner.sin())
    }

    pub fn cos(&self) -> Self {
        Tensor::from_tch(self.inner.cos())
    }

    pub fn exp(&self) -> Self {
        Tensor::from_tch(self.inner.exp())
    }

    pub fn log(&self) -> Self {
        Tensor::from_tch(self.inner.log())
    }

    pub fn abs(&self) -> Self {
        Tensor::from_tch(self.inner.abs())
    }

    pub fn sqrt(&self) -> Self {
        Tensor::from_tch(self.inner.sqrt())
    }

    pub fn rsqrt(&self) -> Self {
        // tch doesn't have rsqrt directly; compute 1/sqrt
        let s = self.inner.sqrt();
        Tensor::from_tch(s.reciprocal())
    }

    // -- Reduction --

    pub fn mean_dim(&self, dims: &[i64], keepdim: bool) -> Self {
        Tensor::from_tch(self.inner.mean_dim(dims, keepdim, tch::Kind::Float))
    }

    pub fn sum_dim(&self, dims: &[i64], keepdim: bool) -> Self {
        Tensor::from_tch(self.inner.sum_dim_intlist(dims, keepdim, tch::Kind::Float))
    }

    pub fn var_dim(&self, dims: &[i64], unbiased: bool, keepdim: bool) -> Self {
        Tensor::from_tch(self.inner.var_dim(dims, unbiased, keepdim))
    }

    pub fn std_dim(&self, dims: &[i64], unbiased: bool, keepdim: bool) -> Self {
        // std = sqrt(var)
        self.var_dim(dims, unbiased, keepdim).sqrt()
    }

    pub fn mean_all(&self) -> Self {
        Tensor::from_tch(self.inner.mean(tch::Kind::Float))
    }

    // -- Indexing --

    pub fn index_select(&self, dim: i64, index: &Tensor) -> Self {
        Tensor::from_tch(self.inner.index_select(dim, &index.inner))
    }

    pub fn argmax(&self, dim: i64, keepdim: bool) -> Self {
        Tensor::from_tch(self.inner.argmax(dim, keepdim))
    }

    pub fn argmin(&self, dim: i64, keepdim: bool) -> Self {
        Tensor::from_tch(self.inner.argmin(dim, keepdim))
    }

    pub fn topk(&self, k: i64, dim: i64, largest: bool, sorted: bool) -> (Self, Self) {
        let (values, indices) = self.inner.topk(k, dim, largest, sorted);
        (Tensor::from_tch(values), Tensor::from_tch(indices))
    }

    pub fn multinomial(&self, num_samples: i64, replacement: bool) -> Self {
        Tensor::from_tch(self.inner.multinomial(num_samples, replacement))
    }

    /// The k-th largest value along the last dimension, which is kept with
    /// size 1.
    pub fn kth_largest(&self, k: i64) -> Self {
        let (values, _) = self.inner.topk(k, -1, true, true);
        Tensor::from_tch(values.narrow(-1, k - 1, 1))
    }

    /// Draw one index per row from unnormalized log-probabilities in the last
    /// dimension, which is removed. An entry of negative infinity is never drawn.
    pub fn sample_logits(&self) -> Self {
        Tensor::from_tch(
            self.inner
                .softmax(-1, tch::Kind::Float)
                .multinomial(1, true)
                .squeeze_dim(-1),
        )
    }

    pub fn masked_fill(&self, mask: &Tensor, value: f64) -> Self {
        Tensor::from_tch(self.inner.masked_fill(&mask.inner, value))
    }

    pub fn triu(&self, diagonal: i64) -> Self {
        Tensor::from_tch(self.inner.triu(diagonal))
    }

    pub fn tril(&self, diagonal: i64) -> Self {
        Tensor::from_tch(self.inner.tril(diagonal))
    }

    // -- Comparison --

    pub fn lt_tensor(&self, other: &Tensor) -> Self {
        Tensor::from_tch(self.inner.lt_tensor(&other.inner))
    }

    pub(crate) fn eq_i32(&self, value: i32) -> Self {
        Tensor::from_tch(self.inner.eq(i64::from(value)))
    }

    pub(crate) fn where_cond(&self, yes: &Tensor, no: &Tensor) -> Self {
        Tensor::from_tch(yes.inner.where_self(&self.inner, &no.inner))
    }

    pub fn logical_or(&self, other: &Tensor) -> Self {
        Tensor::from_tch(self.inner.logical_or(&other.inner))
    }

    // -- Signal processing --

    pub fn conv1d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: &[i64],
        padding: &[i64],
        dilation: &[i64],
        groups: i64,
    ) -> Self {
        let bias_inner = bias.map(|b| &b.inner);
        Tensor::from_tch(self.inner.conv1d(
            &weight.inner,
            bias_inner,
            stride,
            padding,
            dilation,
            groups,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: &[i64],
        padding: &[i64],
        output_padding: &[i64],
        groups: i64,
        dilation: &[i64],
    ) -> Self {
        let bias_inner = bias.map(|b| &b.inner);
        Tensor::from_tch(self.inner.conv_transpose1d(
            &weight.inner,
            bias_inner,
            stride,
            padding,
            output_padding,
            groups,
            dilation,
        ))
    }

    pub fn constant_pad_nd(&self, pad: &[i64]) -> Self {
        Tensor::from_tch(self.inner.constant_pad_nd(pad))
    }

    pub fn reflection_pad1d(&self, pad: &[i64]) -> Self {
        Tensor::from_tch(self.inner.reflection_pad1d(pad))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stft(
        &self,
        n_fft: i64,
        hop_length: i64,
        win_length: i64,
        window: &Tensor,
        normalized: bool,
        onesided: bool,
        return_complex: bool,
    ) -> Self {
        Tensor::from_tch(self.inner.stft(
            n_fft,
            Some(hop_length),
            Some(win_length),
            Some(&window.inner),
            normalized,
            onesided,
            return_complex,
            false,
        ))
    }

    // -- Normalization --

    pub fn layer_norm(
        &self,
        normalized_shape: &[i64],
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        eps: f64,
    ) -> Self {
        Tensor::from_tch(self.inner.layer_norm(
            normalized_shape,
            weight.map(|w| &w.inner),
            bias.map(|b| &b.inner),
            eps,
            true,
        ))
    }

    // -- Misc --

    pub fn view_as(&self, other: &Tensor) -> Self {
        Tensor::from_tch(self.inner.view_as(&other.inner))
    }

    // -- Type / Device --

    pub fn to_dtype(&self, dtype: DType) -> Self {
        Tensor::from_tch(self.inner.to_kind(tch::Kind::from(dtype)))
    }

    pub fn to_device(&self, device: Device) -> Self {
        Tensor::from_tch(self.inner.to_device(tch::Device::from(device)))
    }

    /// Convert directly to the target dtype during transfer.
    pub(crate) fn to_device_dtype(&self, device: Device, dtype: DType) -> Self {
        Tensor::from_tch(
            self.inner
                .to_device_(device.into(), dtype.into(), false, false),
        )
    }

    pub fn kind(&self) -> DType {
        DType::from(self.inner.kind())
    }

    pub fn device(&self) -> Device {
        Device::from(self.inner.device())
    }

    /// libtorch runs every operation as it is issued, so there is nothing to start.
    pub fn start(_tensors: &[&Tensor]) {}

    pub fn shallow_clone(&self) -> Self {
        Tensor::from_tch(self.inner.shallow_clone())
    }

    // -- Data extraction --

    pub fn int64_value(&self, indices: &[i64]) -> i64 {
        self.inner.int64_value(indices)
    }

    pub fn f64_value(&self, indices: &[i64]) -> f64 {
        self.inner.double_value(indices)
    }

    pub fn to_vec_i64(&self) -> Vec<i64> {
        let mut result = vec![0i64; self.inner.numel()];
        self.inner
            .to_kind(tch::Kind::Int64)
            .copy_data(&mut result, self.inner.numel());
        result
    }

    pub fn to_vec_f32(&self) -> Vec<f32> {
        // reshape copies a strided view, which view would reject.
        let flat = self.inner.reshape(-1);
        let numel = flat.numel();
        let mut result = vec![0.0f32; numel];
        flat.to_kind(tch::Kind::Float).copy_data(&mut result, numel);
        result
    }

    pub fn try_into_f64(&self) -> Result<f64, String> {
        let val: Result<f64, _> = (&self.inner).try_into();
        val.map_err(|e| format!("{e}"))
    }
}

// ===== MLX backend implementation =====

#[cfg(feature = "mlx")]
#[allow(missing_docs)]
impl Tensor {
    /// Wrap an MlxArray.
    pub fn from_mlx(a: crate::backend::mlx::array::MlxArray) -> Self {
        Tensor { inner: a }
    }

    /// Get the underlying MlxArray reference.
    pub fn as_mlx(&self) -> &crate::backend::mlx::array::MlxArray {
        &self.inner
    }

    /// Compute the tensor into storage of its own, in row-major order. A
    /// transposed weight kept as a view is copied again by every operation
    /// that needs it packed.
    pub(crate) fn packed(&self) -> Self {
        Tensor::from_mlx(self.inner.row_major())
    }

    /// Start computing the tensors without waiting for them. MLX builds a
    /// graph and only runs it when asked, so this lets the GPU work while
    /// the caller builds the next part of the graph.
    pub fn start(tensors: &[&Tensor]) {
        let arrays: Vec<_> = tensors.iter().map(|t| &t.inner).collect();
        crate::backend::mlx::array::MlxArray::async_eval(&arrays);
    }

    // -- Creation --

    pub fn from_slice_f32(data: &[f32]) -> Self {
        let shape = [data.len() as i32];
        Tensor::from_mlx(crate::backend::mlx::array::MlxArray::from_f32(data, &shape))
    }

    pub fn from_slice_i64(data: &[i64]) -> Self {
        let shape = [data.len() as i32];
        Tensor::from_mlx(crate::backend::mlx::array::MlxArray::from_i64(data, &shape))
    }

    pub fn from_slice_i32(data: &[i32]) -> Self {
        let shape = [data.len() as i32];
        Tensor::from_mlx(crate::backend::mlx::array::MlxArray::from_i32(data, &shape))
    }

    pub fn zeros(shape: &[i64], dtype: DType, _device: Device) -> Self {
        let shape_i32: Vec<i32> = shape.iter().map(|&s| s as i32).collect();
        Tensor::from_mlx(crate::backend::mlx::array::MlxArray::zeros(
            &shape_i32,
            dtype.into(),
        ))
    }

    pub fn ones(shape: &[i64], dtype: DType, _device: Device) -> Self {
        let shape_i32: Vec<i32> = shape.iter().map(|&s| s as i32).collect();
        Tensor::from_mlx(crate::backend::mlx::array::MlxArray::ones(
            &shape_i32,
            dtype.into(),
        ))
    }

    pub fn full(shape: &[i64], val: f64, dtype: DType, _device: Device) -> Self {
        let shape_i32: Vec<i32> = shape.iter().map(|&s| s as i32).collect();
        let val_arr = crate::backend::mlx::array::MlxArray::scalar_f32(val as f32);
        Tensor::from_mlx(crate::backend::mlx::array::MlxArray::full(
            &shape_i32,
            &val_arr,
            dtype.into(),
        ))
    }

    pub fn arange(start: i64, end: i64, _device: Device) -> Self {
        Tensor::from_mlx(crate::backend::mlx::array::MlxArray::arange(
            start as f64,
            end as f64,
            1.0,
            crate::backend::mlx::ffi::mlx_dtype::MLX_INT64,
        ))
    }

    pub fn arange_f(start: f64, end: f64, step: f64, dtype: DType, _device: Device) -> Self {
        Tensor::from_mlx(crate::backend::mlx::array::MlxArray::arange(
            start,
            end,
            step,
            dtype.into(),
        ))
    }

    pub fn cat(tensors: &[Tensor], dim: i64) -> Self {
        let refs: Vec<&crate::backend::mlx::array::MlxArray> =
            tensors.iter().map(|t| &t.inner).collect();
        Tensor::from_mlx(crate::backend::mlx::ops::concatenate(&refs, dim as i32))
    }

    pub fn stack(tensors: &[Tensor], dim: i64) -> Self {
        let refs: Vec<&crate::backend::mlx::array::MlxArray> =
            tensors.iter().map(|t| &t.inner).collect();
        Tensor::from_mlx(crate::backend::mlx::ops::stack(&refs, dim as i32))
    }

    pub fn embedding(weight: &Tensor, indices: &Tensor) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::take(
            &weight.inner,
            &indices.inner,
            0,
        ))
    }

    pub fn hann_window(size: i64, _device: Device) -> Self {
        Tensor::from_mlx(crate::backend::mlx::signal::hann_window(size as i32))
    }

    /// Load tensors from a safetensors file.
    pub fn load_safetensors(path: &Path) -> crate::error::Result<Vec<(String, Tensor)>> {
        let map = crate::backend::mlx::io::load_safetensors(path)
            .map_err(crate::error::Qwen3TTSError::ModelLoad)?;
        Ok(map
            .into_iter()
            .map(|(name, arr)| (name, Tensor::from_mlx(arr)))
            .collect())
    }

    // -- Shape --

    pub fn size(&self) -> Vec<i64> {
        self.inner.shape().iter().map(|&s| s as i64).collect()
    }

    pub fn dim(&self) -> usize {
        self.inner.ndim() as usize
    }

    pub fn numel(&self) -> i64 {
        self.inner.size() as i64
    }

    pub fn view(&self, shape: &[i64]) -> Self {
        let shape_i32: Vec<i32> = shape.iter().map(|&s| s as i32).collect();
        Tensor::from_mlx(crate::backend::mlx::ops::reshape(&self.inner, &shape_i32))
    }

    pub fn reshape(&self, shape: &[i64]) -> Self {
        self.view(shape)
    }

    pub fn narrow(&self, dim: i64, start: i64, len: i64) -> Self {
        let ndim = self.inner.ndim();
        let dim = if dim < 0 { ndim as i64 + dim } else { dim } as i32;
        let shape = self.inner.shape();
        let mut starts = vec![0i32; ndim as usize];
        let mut stops: Vec<i32> = shape.clone();
        let strides = vec![1i32; ndim as usize];
        starts[dim as usize] = start as i32;
        stops[dim as usize] = (start + len) as i32;
        Tensor::from_mlx(crate::backend::mlx::ops::slice(
            &self.inner,
            &starts,
            &stops,
            &strides,
        ))
    }

    pub fn unsqueeze(&self, dim: i64) -> Self {
        let dim = if dim < 0 {
            self.inner.ndim() as i64 + dim + 1
        } else {
            dim
        } as i32;
        Tensor::from_mlx(crate::backend::mlx::ops::expand_dims(&self.inner, &[dim]))
    }

    pub fn squeeze_dim(&self, dim: i64) -> Self {
        let dim = if dim < 0 {
            self.inner.ndim() as i64 + dim
        } else {
            dim
        } as i32;
        Tensor::from_mlx(crate::backend::mlx::ops::squeeze(&self.inner, &[dim]))
    }

    pub fn transpose(&self, dim0: i64, dim1: i64) -> Self {
        let ndim = self.inner.ndim();
        let dim0 = if dim0 < 0 { ndim as i64 + dim0 } else { dim0 } as i32;
        let dim1 = if dim1 < 0 { ndim as i64 + dim1 } else { dim1 } as i32;
        Tensor::from_mlx(crate::backend::mlx::ops::swapaxes(&self.inner, dim0, dim1))
    }

    pub fn permute(&self, dims: &[i64]) -> Self {
        let dims_i32: Vec<i32> = dims.iter().map(|&d| d as i32).collect();
        Tensor::from_mlx(crate::backend::mlx::ops::transpose(&self.inner, &dims_i32))
    }

    pub fn expand(&self, size: &[i64], _implicit: bool) -> Self {
        // PyTorch expand: -1 means "keep current size for this dimension"
        let current = self.inner.shape();
        let shape_i32: Vec<i32> = size
            .iter()
            .enumerate()
            .map(|(i, &s)| if s == -1 { current[i] } else { s as i32 })
            .collect();
        Tensor::from_mlx(crate::backend::mlx::ops::broadcast_to(
            &self.inner,
            &shape_i32,
        ))
    }

    pub fn expand_as(&self, other: &Tensor) -> Self {
        let shape = other.inner.shape();
        Tensor::from_mlx(crate::backend::mlx::ops::broadcast_to(&self.inner, &shape))
    }

    pub fn contiguous(&self) -> Self {
        // MLX uses unified memory; contiguous is effectively a no-op.
        self.clone()
    }

    pub fn tr(&self) -> Self {
        // Transpose 2D matrix
        self.transpose(-2, -1)
    }

    pub fn select(&self, dim: i64, index: i64) -> Self {
        // Use a 1-d index [index] so take keeps the axis with size 1,
        // then squeeze removes it. (A scalar 0-d index would already
        // remove the axis, making the subsequent squeeze fail.)
        let idx = crate::backend::mlx::array::MlxArray::from_i32(&[index as i32], &[1]);
        let dim = if dim < 0 {
            self.inner.ndim() as i64 + dim
        } else {
            dim
        } as i32;
        let taken = crate::backend::mlx::ops::take(&self.inner, &idx, dim);
        Tensor::from_mlx(crate::backend::mlx::ops::squeeze(&taken, &[dim]))
    }

    // -- Arithmetic --

    pub fn matmul(&self, other: &Tensor) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::matmul(&self.inner, &other.inner))
    }

    pub fn pow_scalar(&self, exp: f64) -> Self {
        let exp_arr = crate::backend::mlx::array::MlxArray::scalar_f32(exp as f32);
        Tensor::from_mlx(crate::backend::mlx::ops::power(&self.inner, &exp_arr))
    }

    pub fn neg(&self) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::negative(&self.inner))
    }

    pub fn clamp(&self, min: f64, max: f64) -> Self {
        let min_arr = crate::backend::mlx::array::MlxArray::scalar_f32(min as f32);
        let max_arr = crate::backend::mlx::array::MlxArray::scalar_f32(max as f32);
        Tensor::from_mlx(crate::backend::mlx::ops::clip(
            &self.inner,
            &min_arr,
            &max_arr,
        ))
    }

    pub fn clamp_min(&self, min: f64) -> Self {
        let min_arr = crate::backend::mlx::array::MlxArray::scalar_f32(min as f32);
        Tensor::from_mlx(crate::backend::mlx::ops::maximum(&self.inner, &min_arr))
    }

    // -- Activations --

    pub fn softmax(&self, dim: i64) -> Self {
        let dim = if dim < 0 {
            self.inner.ndim() as i64 + dim
        } else {
            dim
        } as i32;
        Tensor::from_mlx(crate::backend::mlx::ops::softmax(&self.inner, &[dim]))
    }

    pub fn relu(&self) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::relu(&self.inner))
    }

    pub fn gelu(&self) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::gelu(&self.inner))
    }

    pub fn elu(&self) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::elu(&self.inner))
    }

    pub fn silu(&self) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::silu(&self.inner))
    }

    pub fn sigmoid(&self) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::sigmoid(&self.inner))
    }

    pub fn tanh(&self) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::tanh(&self.inner))
    }

    pub fn sin(&self) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::sin(&self.inner))
    }

    pub fn cos(&self) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::cos(&self.inner))
    }

    pub fn exp(&self) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::exp(&self.inner))
    }

    pub fn log(&self) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::log(&self.inner))
    }

    pub fn abs(&self) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::abs(&self.inner))
    }

    pub fn sqrt(&self) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::sqrt(&self.inner))
    }

    pub fn rsqrt(&self) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::rsqrt(&self.inner))
    }

    // -- Reduction --

    pub fn mean_dim(&self, dims: &[i64], keepdim: bool) -> Self {
        let dims_i32: Vec<i32> = dims
            .iter()
            .map(|&d| {
                if d < 0 {
                    self.inner.ndim() + d as i32
                } else {
                    d as i32
                }
            })
            .collect();
        Tensor::from_mlx(crate::backend::mlx::ops::mean(
            &self.inner,
            &dims_i32,
            keepdim,
        ))
    }

    pub fn sum_dim(&self, dims: &[i64], keepdim: bool) -> Self {
        let dims_i32: Vec<i32> = dims
            .iter()
            .map(|&d| {
                if d < 0 {
                    self.inner.ndim() + d as i32
                } else {
                    d as i32
                }
            })
            .collect();
        Tensor::from_mlx(crate::backend::mlx::ops::sum(
            &self.inner,
            &dims_i32,
            keepdim,
        ))
    }

    pub fn var_dim(&self, dims: &[i64], unbiased: bool, keepdim: bool) -> Self {
        let ddof = if unbiased { 1 } else { 0 };
        let dims_i32: Vec<i32> = dims
            .iter()
            .map(|&d| {
                if d < 0 {
                    self.inner.ndim() + d as i32
                } else {
                    d as i32
                }
            })
            .collect();
        Tensor::from_mlx(crate::backend::mlx::ops::var(
            &self.inner,
            &dims_i32,
            keepdim,
            ddof,
        ))
    }

    pub fn std_dim(&self, dims: &[i64], unbiased: bool, keepdim: bool) -> Self {
        self.var_dim(dims, unbiased, keepdim).sqrt()
    }

    pub fn mean_all(&self) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::mean_all(&self.inner, false))
    }

    // -- Indexing --

    pub fn index_select(&self, dim: i64, index: &Tensor) -> Self {
        let dim = if dim < 0 {
            self.inner.ndim() as i64 + dim
        } else {
            dim
        } as i32;
        Tensor::from_mlx(crate::backend::mlx::ops::take(
            &self.inner,
            &index.inner,
            dim,
        ))
    }

    pub fn argmax(&self, dim: i64, keepdim: bool) -> Self {
        let dim = if dim < 0 {
            self.inner.ndim() as i64 + dim
        } else {
            dim
        } as i32;
        Tensor::from_mlx(crate::backend::mlx::ops::argmax(&self.inner, dim, keepdim))
    }

    pub fn argmin(&self, dim: i64, keepdim: bool) -> Self {
        let dim = if dim < 0 {
            self.inner.ndim() as i64 + dim
        } else {
            dim
        } as i32;
        Tensor::from_mlx(crate::backend::mlx::ops::argmin(&self.inner, dim, keepdim))
    }

    /// The k largest values along `dim`, largest first, with their indices.
    /// This is the order of PyTorch's `topk` with `sorted = true`.
    pub fn topk(&self, k: i64, dim: i64, _largest: bool, _sorted: bool) -> (Self, Self) {
        use crate::backend::mlx::ops;
        let dim = if dim < 0 {
            self.inner.ndim() as i64 + dim
        } else {
            dim
        } as i32;
        // MLX's own topk returns its values in ascending order, so the entry
        // at k - 1 is the maximum and not the k-th largest. Sort the negated
        // input instead: its first k positions are the largest, in order.
        let order = ops::argsort(&ops::negative(&self.inner), dim);
        let ndim = self.inner.ndim() as usize;
        let starts = vec![0i32; ndim];
        let mut stops = self.inner.shape();
        stops[dim as usize] = k as i32;
        let strides = vec![1i32; ndim];
        let indices = ops::slice(&order, &starts, &stops, &strides);
        let values = ops::take_along_axis(&self.inner, &indices, dim);
        (Tensor::from_mlx(values), Tensor::from_mlx(indices))
    }

    /// The k-th largest value along the last dimension, which is kept with
    /// size 1.
    pub fn kth_largest(&self, k: i64) -> Self {
        use crate::backend::mlx::ops;
        let last = self.inner.ndim() - 1;
        // MLX's topk partitions: the k largest values come back with the
        // smallest of them first. Reading that one avoids the argsort and
        // gather that a sorted top-k needs.
        if k as i32 == self.inner.shape_dim(last) {
            // topk returns its input untouched when asked for everything.
            // The smallest value is the largest of the negated input.
            let smallest = ops::topk(&ops::negative(&self.inner), 1, last);
            return Tensor::from_mlx(ops::negative(&smallest));
        }
        let largest = ops::topk(&self.inner, k as i32, last);
        let ndim = self.inner.ndim() as usize;
        let starts = vec![0i32; ndim];
        let mut stops = largest.shape();
        stops[ndim - 1] = 1;
        let strides = vec![1i32; ndim];
        Tensor::from_mlx(ops::slice(&largest, &starts, &stops, &strides))
    }

    /// Draw one index per row from unnormalized log-probabilities in the last
    /// dimension, which is removed. An entry of negative infinity is never drawn.
    pub fn sample_logits(&self) -> Self {
        // random_categorical adds Gumbel noise to its input and takes the
        // argmax, so it needs neither a softmax nor a logarithm first.
        Tensor::from_mlx(crate::backend::mlx::ops::random_categorical(
            &self.inner,
            -1,
            1,
        ))
    }

    pub fn multinomial(&self, num_samples: i64, _replacement: bool) -> Self {
        // MLX uses mlx_random_categorical which takes log-probabilities.
        // Convert probabilities to log-probs first.
        let log_probs = crate::backend::mlx::ops::log(&self.inner);
        let result = crate::backend::mlx::ops::random_categorical(
            &log_probs,
            -1, // last axis
            num_samples as i32,
        );
        // random_categorical returns shape [...] (last dim removed).
        // PyTorch multinomial returns [..., num_samples]. Add the dim back.
        let result = crate::backend::mlx::ops::expand_dims(&result, &[-1]);
        Tensor::from_mlx(result)
    }

    pub fn masked_fill(&self, mask: &Tensor, value: f64) -> Self {
        let val = crate::backend::mlx::array::MlxArray::scalar_f32(value as f32);
        // where(mask, val, self) — fill with val where mask is true
        Tensor::from_mlx(crate::backend::mlx::ops::where_cond(
            &mask.inner,
            &val,
            &self.inner,
        ))
    }

    pub fn triu(&self, diagonal: i64) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::triu(&self.inner, diagonal as i32))
    }

    pub fn tril(&self, diagonal: i64) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::tril(&self.inner, diagonal as i32))
    }

    // -- Comparison --

    pub fn lt_tensor(&self, other: &Tensor) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::less(&self.inner, &other.inner))
    }

    pub(crate) fn eq_i32(&self, value: i32) -> Self {
        let value = crate::backend::mlx::array::MlxArray::scalar_i32(value);
        Tensor::from_mlx(crate::backend::mlx::ops::equal(&self.inner, &value))
    }

    pub(crate) fn where_cond(&self, yes: &Tensor, no: &Tensor) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::where_cond(
            &self.inner,
            &yes.inner,
            &no.inner,
        ))
    }

    pub fn logical_or(&self, other: &Tensor) -> Self {
        Tensor::from_mlx(crate::backend::mlx::ops::logical_or(
            &self.inner,
            &other.inner,
        ))
    }

    // -- Signal processing --

    pub fn conv1d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: &[i64],
        padding: &[i64],
        dilation: &[i64],
        groups: i64,
    ) -> Self {
        // MLX conv1d expects input [N, L, C_in], weight [C_out, K, C_in]
        // PyTorch expects input [N, C_in, L], weight [C_out, C_in, K]
        // We need to transpose input and weight, then transpose output back.
        let input_t = self.transpose(1, 2); // [N, C_in, L] -> [N, L, C_in]
                                            // Weight transpose: [C_out, C_in, K] -> [C_out, K, C_in]
        let weight_t = weight.transpose(1, 2);
        let result = crate::backend::mlx::ops::conv1d(
            &input_t.inner,
            &weight_t.inner,
            stride[0] as i32,
            padding[0] as i32,
            dilation[0] as i32,
            groups as i32,
        );
        // Add the bias while the result is channels-last and packed, then
        // transpose back: [N, L_out, C_out] -> [N, C_out, L_out]
        let out = Tensor::from_mlx(result);
        let out = match bias {
            Some(b) => &out + b,
            None => out,
        };
        out.transpose(1, 2)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv_transpose1d(
        &self,
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: &[i64],
        padding: &[i64],
        _output_padding: &[i64],
        groups: i64,
        dilation: &[i64],
    ) -> Self {
        // MLX conv_transpose1d expects input [N, L, C_in], weight [C_out, K, C_in].
        // PyTorch has input [N, C_in, L], weight [C_in, C_out, K].
        // Input: [N, C, L] -> [N, L, C]
        let input_t = self.transpose(1, 2);
        // Weight: [C_in, C_out, K] -> [C_out, K, C_in] via permute [1, 2, 0]
        let weight_t = weight.permute(&[1, 2, 0]);
        let result = crate::backend::mlx::ops::conv_transpose1d(
            &input_t.inner,
            &weight_t.inner,
            stride[0] as i32,
            padding[0] as i32,
            dilation[0] as i32,
            groups as i32,
        );
        let out = Tensor::from_mlx(result);
        let out = match bias {
            Some(b) => &out + b,
            None => out,
        };
        // Output: [N, L, C] -> [N, C, L]
        out.transpose(1, 2)
    }

    pub fn constant_pad_nd(&self, pad: &[i64]) -> Self {
        let pad_i32: Vec<i32> = pad.iter().map(|&p| p as i32).collect();
        Tensor::from_mlx(crate::backend::mlx::signal::constant_pad_nd(
            &self.inner,
            &pad_i32,
            0.0,
        ))
    }

    pub fn reflection_pad1d(&self, pad: &[i64]) -> Self {
        Tensor::from_mlx(crate::backend::mlx::signal::reflection_pad1d(
            &self.inner,
            pad[0] as i32,
            pad[1] as i32,
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn stft(
        &self,
        n_fft: i64,
        hop_length: i64,
        _win_length: i64,
        window: &Tensor,
        _normalized: bool,
        _onesided: bool,
        _return_complex: bool,
    ) -> Self {
        // stft_magnitude returns [n_frames, freq_bins].
        // Transpose to [freq_bins, n_frames] to match tch STFT output layout.
        let mag = crate::backend::mlx::signal::stft_magnitude(
            &self.inner,
            n_fft as i32,
            hop_length as i32,
            &window.inner,
        );
        Tensor::from_mlx(crate::backend::mlx::ops::swapaxes(&mag, 0, 1))
    }

    // -- Normalization --

    pub fn layer_norm(
        &self,
        _normalized_shape: &[i64],
        weight: Option<&Tensor>,
        bias: Option<&Tensor>,
        eps: f64,
    ) -> Self {
        if let Some(w) = weight {
            // Use MLX fused layer norm kernel for better performance
            Tensor::from_mlx(crate::backend::mlx::ops::fast_layer_norm(
                &self.inner,
                &w.inner,
                bias.map(|b| &b.inner),
                eps as f32,
            ))
        } else {
            // No weight: fall back to manual computation
            let mean = self.mean_dim(&[-1], true);
            let var = self.var_dim(&[-1], false, true);
            let normalized = &(self - &mean) / &(&var + eps).sqrt();
            if let Some(b) = bias {
                &normalized + b
            } else {
                normalized
            }
        }
    }

    // -- Misc --

    pub fn view_as(&self, other: &Tensor) -> Self {
        let shape: Vec<i64> = other.size();
        self.view(&shape)
    }

    // -- Type / Device --

    pub fn to_dtype(&self, dtype: DType) -> Self {
        Tensor::from_mlx(self.inner.astype(dtype.into()))
    }

    pub fn to_device(&self, _device: Device) -> Self {
        // MLX unified memory: arrays are accessible from any device.
        self.clone()
    }

    pub(crate) fn to_device_dtype(&self, _device: Device, dtype: DType) -> Self {
        self.to_dtype(dtype)
    }

    pub fn kind(&self) -> DType {
        DType::from(self.inner.dtype())
    }

    pub fn device(&self) -> Device {
        // MLX arrays don't track device; computation device is global.
        if crate::backend::mlx::stream::using_gpu() {
            Device::gpu()
        } else {
            Device::Cpu
        }
    }

    pub fn shallow_clone(&self) -> Self {
        self.clone()
    }

    // -- Data extraction --

    pub fn int64_value(&self, indices: &[i64]) -> i64 {
        // Index into the array at the given coordinates, then extract scalar.
        if indices.is_empty() {
            return self.inner.item_i64();
        }
        let starts: Vec<i32> = indices.iter().map(|&i| i as i32).collect();
        let stops: Vec<i32> = indices.iter().map(|&i| i as i32 + 1).collect();
        let strides: Vec<i32> = vec![1; indices.len()];
        let sliced = crate::backend::mlx::ops::slice(&self.inner, &starts, &stops, &strides);
        sliced.item_i64()
    }

    pub fn f64_value(&self, indices: &[i64]) -> f64 {
        if indices.is_empty() {
            return self.inner.item_f32() as f64;
        }
        let starts: Vec<i32> = indices.iter().map(|&i| i as i32).collect();
        let stops: Vec<i32> = indices.iter().map(|&i| i as i32 + 1).collect();
        let strides: Vec<i32> = vec![1; indices.len()];
        let sliced = crate::backend::mlx::ops::slice(&self.inner, &starts, &stops, &strides);
        sliced.item_f32() as f64
    }

    pub fn to_vec_i64(&self) -> Vec<i64> {
        self.inner
            .astype(crate::backend::mlx::ffi::mlx_dtype::MLX_INT64)
            .to_vec_i64()
    }

    pub fn to_vec_f32(&self) -> Vec<f32> {
        let f32_arr = self
            .inner
            .astype(crate::backend::mlx::ffi::mlx_dtype::MLX_FLOAT32);
        f32_arr.to_vec_f32()
    }

    pub fn try_into_f64(&self) -> Result<f64, String> {
        Ok(self.inner.item_f32() as f64)
    }
}

// ---------------------------------------------------------------------------
// Operator overloads (both backends)
// ---------------------------------------------------------------------------

// Add: Tensor + Tensor
impl std::ops::Add<&Tensor> for &Tensor {
    type Output = Tensor;
    fn add(self, rhs: &Tensor) -> Tensor {
        #[cfg(feature = "tch-backend")]
        {
            Tensor::from_tch(&self.inner + &rhs.inner)
        }
        #[cfg(feature = "mlx")]
        {
            Tensor::from_mlx(crate::backend::mlx::ops::add(&self.inner, &rhs.inner))
        }
    }
}

impl std::ops::Add<Tensor> for &Tensor {
    type Output = Tensor;
    fn add(self, rhs: Tensor) -> Tensor {
        self + &rhs
    }
}

impl std::ops::Add<&Tensor> for Tensor {
    type Output = Tensor;
    fn add(self, rhs: &Tensor) -> Tensor {
        &self + rhs
    }
}

impl std::ops::Add<Tensor> for Tensor {
    type Output = Tensor;
    fn add(self, rhs: Tensor) -> Tensor {
        &self + &rhs
    }
}

// Add: Tensor + f64
impl std::ops::Add<f64> for &Tensor {
    type Output = Tensor;
    fn add(self, rhs: f64) -> Tensor {
        #[cfg(feature = "tch-backend")]
        {
            Tensor::from_tch(&self.inner + rhs)
        }
        #[cfg(feature = "mlx")]
        {
            let scalar = crate::backend::mlx::array::MlxArray::scalar_f32(rhs as f32);
            Tensor::from_mlx(crate::backend::mlx::ops::add(&self.inner, &scalar))
        }
    }
}

impl std::ops::Add<f64> for Tensor {
    type Output = Tensor;
    fn add(self, rhs: f64) -> Tensor {
        &self + rhs
    }
}

// Sub: Tensor - Tensor
impl std::ops::Sub<&Tensor> for &Tensor {
    type Output = Tensor;
    fn sub(self, rhs: &Tensor) -> Tensor {
        #[cfg(feature = "tch-backend")]
        {
            Tensor::from_tch(&self.inner - &rhs.inner)
        }
        #[cfg(feature = "mlx")]
        {
            Tensor::from_mlx(crate::backend::mlx::ops::subtract(&self.inner, &rhs.inner))
        }
    }
}

impl std::ops::Sub<Tensor> for &Tensor {
    type Output = Tensor;
    fn sub(self, rhs: Tensor) -> Tensor {
        self - &rhs
    }
}

impl std::ops::Sub<&Tensor> for Tensor {
    type Output = Tensor;
    fn sub(self, rhs: &Tensor) -> Tensor {
        &self - rhs
    }
}

impl std::ops::Sub<Tensor> for Tensor {
    type Output = Tensor;
    fn sub(self, rhs: Tensor) -> Tensor {
        &self - &rhs
    }
}

// Mul: Tensor * Tensor
impl std::ops::Mul<&Tensor> for &Tensor {
    type Output = Tensor;
    fn mul(self, rhs: &Tensor) -> Tensor {
        #[cfg(feature = "tch-backend")]
        {
            Tensor::from_tch(&self.inner * &rhs.inner)
        }
        #[cfg(feature = "mlx")]
        {
            Tensor::from_mlx(crate::backend::mlx::ops::multiply(&self.inner, &rhs.inner))
        }
    }
}

impl std::ops::Mul<Tensor> for &Tensor {
    type Output = Tensor;
    fn mul(self, rhs: Tensor) -> Tensor {
        self * &rhs
    }
}

impl std::ops::Mul<&Tensor> for Tensor {
    type Output = Tensor;
    fn mul(self, rhs: &Tensor) -> Tensor {
        &self * rhs
    }
}

impl std::ops::Mul<Tensor> for Tensor {
    type Output = Tensor;
    fn mul(self, rhs: Tensor) -> Tensor {
        &self * &rhs
    }
}

// Mul: Tensor * f64
impl std::ops::Mul<f64> for &Tensor {
    type Output = Tensor;
    fn mul(self, rhs: f64) -> Tensor {
        #[cfg(feature = "tch-backend")]
        {
            Tensor::from_tch(&self.inner * rhs)
        }
        #[cfg(feature = "mlx")]
        {
            let scalar = crate::backend::mlx::array::MlxArray::scalar_f32(rhs as f32);
            Tensor::from_mlx(crate::backend::mlx::ops::multiply(&self.inner, &scalar))
        }
    }
}

impl std::ops::Mul<f64> for Tensor {
    type Output = Tensor;
    fn mul(self, rhs: f64) -> Tensor {
        &self * rhs
    }
}

// Mul: f64 * Tensor (commutative)
impl std::ops::Mul<&Tensor> for f64 {
    type Output = Tensor;
    fn mul(self, rhs: &Tensor) -> Tensor {
        rhs * self
    }
}

impl std::ops::Mul<Tensor> for f64 {
    type Output = Tensor;
    fn mul(self, rhs: Tensor) -> Tensor {
        &rhs * self
    }
}

// Div: Tensor / Tensor
impl std::ops::Div<&Tensor> for &Tensor {
    type Output = Tensor;
    fn div(self, rhs: &Tensor) -> Tensor {
        #[cfg(feature = "tch-backend")]
        {
            Tensor::from_tch(&self.inner / &rhs.inner)
        }
        #[cfg(feature = "mlx")]
        {
            Tensor::from_mlx(crate::backend::mlx::ops::divide(&self.inner, &rhs.inner))
        }
    }
}

impl std::ops::Div<Tensor> for &Tensor {
    type Output = Tensor;
    fn div(self, rhs: Tensor) -> Tensor {
        self / &rhs
    }
}

impl std::ops::Div<&Tensor> for Tensor {
    type Output = Tensor;
    fn div(self, rhs: &Tensor) -> Tensor {
        &self / rhs
    }
}

impl std::ops::Div<Tensor> for Tensor {
    type Output = Tensor;
    fn div(self, rhs: Tensor) -> Tensor {
        &self / &rhs
    }
}

// Div: Tensor / f64
impl std::ops::Div<f64> for &Tensor {
    type Output = Tensor;
    fn div(self, rhs: f64) -> Tensor {
        #[cfg(feature = "tch-backend")]
        {
            Tensor::from_tch(&self.inner / rhs)
        }
        #[cfg(feature = "mlx")]
        {
            let scalar = crate::backend::mlx::array::MlxArray::scalar_f32(rhs as f32);
            Tensor::from_mlx(crate::backend::mlx::ops::divide(&self.inner, &scalar))
        }
    }
}

impl std::ops::Div<f64> for Tensor {
    type Output = Tensor;
    fn div(self, rhs: f64) -> Tensor {
        &self / rhs
    }
}

// AddAssign: Tensor += Tensor
impl std::ops::AddAssign<&Tensor> for Tensor {
    fn add_assign(&mut self, rhs: &Tensor) {
        *self = &*self + rhs;
    }
}

impl std::ops::AddAssign<Tensor> for Tensor {
    fn add_assign(&mut self, rhs: Tensor) {
        *self = &*self + &rhs;
    }
}

#[cfg(test)]
mod tests {
    use super::{Device, Precision, Tensor};

    // The sampler reads the k-th largest logit at index k - 1, so both
    // backends must return the largest values first.
    #[test]
    fn topk_returns_the_largest_values_first_with_their_indices() {
        Device::select("cpu").unwrap();
        let x = Tensor::from_slice_f32(&[1., 5., 3., 9., 7., 2.]).view(&[1, 6]);
        let (values, indices) = x.topk(3, -1, true, true);
        assert_eq!(values.size(), vec![1, 3]);
        assert_eq!(values.to_vec_f32(), vec![9., 7., 5.]);
        assert_eq!(indices.to_vec_i64(), vec![3, 4, 1]);
    }

    #[test]
    fn kth_largest_is_the_top_k_threshold_for_every_row() {
        Device::select("cpu").unwrap();
        let x = Tensor::from_slice_f32(&[1., 5., 3., 9., 7., 2., -4., -1., -3., -2., -6., -5.])
            .view(&[2, 6]);
        for (k, expected) in [(1, [9., -1.]), (3, [5., -3.]), (6, [1., -6.])] {
            let threshold = x.kth_largest(k);
            assert_eq!(threshold.size(), vec![2, 1]);
            assert_eq!(threshold.to_vec_f32(), expected, "k = {k}");
        }
    }

    #[test]
    fn sample_logits_draws_only_unmasked_entries_and_varies() {
        Device::select("cpu").unwrap();
        let masked = f32::NEG_INFINITY;
        let logits = Tensor::from_slice_f32(&[masked, 0., masked, 0.5, masked, masked, 2., 2.])
            .view(&[2, 4]);
        let mut seen = [
            std::collections::BTreeSet::new(),
            std::collections::BTreeSet::new(),
        ];
        for _ in 0..200 {
            let ids = logits.sample_logits();
            assert_eq!(ids.size(), vec![2]);
            for (row, id) in ids.to_vec_i64().into_iter().enumerate() {
                seen[row].insert(id);
            }
        }
        assert_eq!(seen[0].iter().copied().collect::<Vec<_>>(), [1, 3]);
        assert_eq!(seen[1].iter().copied().collect::<Vec<_>>(), [2, 3]);
    }

    // A column of a matrix is a strided view of the matrix's storage.
    #[test]
    fn host_copies_follow_the_logical_order_of_strided_views() {
        Device::select("cpu").unwrap();
        let x = Tensor::from_slice_f32(&[1., 2., 3., 4., 5., 6.]).view(&[2, 3]);
        assert_eq!(x.narrow(1, 1, 1).to_vec_f32(), [2., 5.]);
        assert_eq!(x.transpose(0, 1).to_vec_f32(), [1., 4., 2., 5., 3., 6.]);
        let ids = Tensor::from_slice_i64(&[1, 2, 3, 4, 5, 6]).view(&[2, 3]);
        assert_eq!(ids.narrow(1, 2, 1).to_vec_i64(), [3, 6]);
    }

    #[test]
    fn started_tensors_read_back_their_values() {
        Device::select("cpu").unwrap();
        let a = Tensor::from_slice_f32(&[1., 2., 3.]);
        let sum = &a + &a;
        let product = &sum * &a;
        // Starting a result and one that depends on it must not change either.
        Tensor::start(&[&sum]);
        Tensor::start(&[&product, &sum]);
        assert_eq!(product.to_vec_f32(), [2., 8., 18.]);
        assert_eq!(sum.to_vec_f32(), [2., 4., 6.]);
    }

    #[test]
    fn auto_precision_is_bf16_on_the_mlx_gpu_and_fp32_elsewhere() {
        let on_gpu = if cfg!(feature = "mlx") {
            Precision::Bf16
        } else {
            Precision::Fp32
        };
        assert_eq!(Precision::default(), Precision::Auto);
        assert_eq!(Precision::Auto.resolve(Device::gpu()), on_gpu);
        assert_eq!(Precision::Auto.resolve(Device::Cpu), Precision::Fp32);
        for chosen in [
            Precision::Fp32,
            Precision::Fp16,
            Precision::Bf16,
            Precision::Int8,
        ] {
            assert_eq!(chosen.resolve(Device::gpu()), chosen);
        }
    }

    #[test]
    fn int8_is_available_on_libtorch_cpu_and_the_mlx_gpu() {
        // libtorch keeps FP32 activations, MLX keeps BF16 ones.
        let (on_cpu, activations) = if cfg!(feature = "mlx") {
            (false, super::DType::BFloat16)
        } else {
            (true, super::DType::Float32)
        };
        assert_eq!(Precision::Int8.check(Device::Cpu).is_ok(), on_cpu);
        assert_eq!(Precision::Int8.dtype(), activations);
        #[cfg(feature = "tch-backend")]
        assert!(Precision::Int8.check(Device::gpu()).is_err());
    }

    #[test]
    fn integer_extraction_preserves_logical_order_for_views() {
        #[cfg(feature = "mlx")]
        crate::backend::mlx::stream::init_mlx(false);

        let repeated = Tensor::from_slice_i64(&[7]).expand(&[4], false);
        assert_eq!(repeated.to_vec_i64(), [7, 7, 7, 7]);
        let matrix = Tensor::from_slice_i64(&[1, 2, 3, 4, 5, 6]).view(&[2, 3]);
        assert_eq!(matrix.transpose(0, 1).to_vec_i64(), [1, 4, 2, 5, 3, 6]);
        assert_eq!(matrix.narrow(1, 1, 2).to_vec_i64(), [2, 3, 5, 6]);
        assert!(matrix.narrow(0, 0, 0).to_vec_i64().is_empty());
        assert_eq!(Tensor::from_slice_i32(&[-1, 9]).to_vec_i64(), [-1, 9]);
    }

    #[cfg(feature = "tch-backend")]
    #[test]
    fn explicit_device_does_not_silently_fall_back() {
        assert_eq!(Device::select("cpu").unwrap(), Device::Cpu);
        for invalid in ["cuda:", "cuda:-1", "cuda:x", "metal", "unknown"] {
            assert!(Device::select(invalid).is_err());
        }
        let count = tch::Cuda::device_count();
        assert!(Device::select(&format!("cuda:{count}")).is_err());
        if count == 0 {
            assert_eq!(Device::select("auto").unwrap(), Device::Cpu);
            assert!(Device::select("cuda").is_err());
        }
    }
}
