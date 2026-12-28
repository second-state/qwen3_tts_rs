// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! MLX device and stream management.
//!
//! MLX operations are dispatched to a device (CPU or GPU/Metal) via a stream.
//! On Apple Silicon with unified memory, arrays can be used by any device
//! without explicit transfers.

use super::error::{self, check};
use super::ffi;
use std::sync::OnceLock;

/// The default stream used for all MLX operations.
/// Initialized once on first use.
static DEFAULT_STREAM: OnceLock<MlxStream> = OnceLock::new();

/// Safe wrapper around an MLX stream handle.
pub struct MlxStream {
    pub(crate) ptr: ffi::mlx_stream,
    gpu: bool,
}

// MlxStream is created once and lives for the program duration.
// The underlying MLX stream is thread-safe.
unsafe impl Send for MlxStream {}
unsafe impl Sync for MlxStream {}

impl Drop for MlxStream {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { ffi::mlx_stream_free(self.ptr) };
        }
    }
}

pub(crate) fn metal_available() -> bool {
    error::install();
    let mut available = false;
    check(unsafe { ffi::mlx_metal_is_available(&mut available) });
    available
}

pub(crate) fn using_gpu() -> bool {
    DEFAULT_STREAM.get().expect("MLX not initialized").gpu
}

/// Initialize the MLX backend with the given device type.
/// Should be called once at startup. Sets the default device and creates
/// the default stream.
///
/// If `use_gpu` is true and Metal is available, uses the GPU.
/// Otherwise falls back to CPU.
pub fn init_mlx(use_gpu: bool) {
    error::install();
    DEFAULT_STREAM.get_or_init(|| {
        let gpu = use_gpu && metal_available();
        let device_type = if gpu {
            ffi::mlx_device_type::MLX_GPU
        } else {
            if use_gpu {
                tracing::warn!("Metal GPU not available, falling back to CPU");
            }
            ffi::mlx_device_type::MLX_CPU
        };

        let device = unsafe { ffi::mlx_device_new_type(device_type, 0) };
        check(unsafe { ffi::mlx_set_default_device(device) });

        let stream = unsafe { ffi::mlx_stream_new_device(device) };
        unsafe { ffi::mlx_device_free(device) };

        MlxStream { ptr: stream, gpu }
    });
}

/// Get the default stream for operations.
/// Panics if `init_mlx` has not been called.
pub fn default_stream() -> ffi::mlx_stream {
    // Every operation fetches its stream first, so the handler is in place
    // before any call that can fail.
    error::install();
    DEFAULT_STREAM
        .get()
        .expect("MLX not initialized. Call init_mlx() first.")
        .ptr
}

/// Return the buffers MLX keeps for reuse to the system. MLX holds on to
/// freed memory, so what loading a model allocated and released, such as the
/// source of a converted weight, otherwise stays in the process for good.
pub fn clear_cache() {
    error::install();
    check(unsafe { ffi::mlx_clear_cache() });
}

/// Limit how many bytes of freed buffers MLX keeps for reuse. Returns the
/// previous limit.
pub fn set_cache_limit(bytes: usize) -> usize {
    error::install();
    let mut previous = 0usize;
    check(unsafe { ffi::mlx_set_cache_limit(&mut previous, bytes) });
    previous
}

/// Sets how much memory live arrays may hold before graph evaluation waits
/// for running work to finish. Returns the previous limit.
///
/// MLX schedules a graph much faster than the GPU computes it and allocates
/// every result when it schedules, so a large graph holds all of its
/// intermediates at once. Above this limit it stops scheduling until running
/// work completes and releases its inputs. It also frees cached buffers
/// before allocating past the limit. Nothing fails when the limit is
/// exceeded.
pub fn set_memory_limit(bytes: usize) -> usize {
    let mut previous = 0usize;
    check(unsafe { ffi::mlx_set_memory_limit(&mut previous, bytes) });
    previous
}

/// The limit set by [`set_memory_limit`].
pub fn memory_limit() -> usize {
    let mut limit = 0usize;
    check(unsafe { ffi::mlx_get_memory_limit(&mut limit) });
    limit
}

/// Memory held by live arrays.
pub fn active_memory() -> usize {
    let mut active = 0usize;
    check(unsafe { ffi::mlx_get_active_memory(&mut active) });
    active
}

/// Bounds the memory a computation adds for as long as the value lives: the
/// memory limit is what live arrays hold now plus `bytes`. Dropping it puts
/// the previous limit back.
pub struct WorkingMemoryLimit {
    previous: usize,
}

impl WorkingMemoryLimit {
    /// Start limiting working memory to `bytes` above the present use.
    pub fn new(bytes: usize) -> Self {
        Self {
            previous: set_memory_limit(active_memory() + bytes),
        }
    }
}

impl Drop for WorkingMemoryLimit {
    fn drop(&mut self) {
        set_memory_limit(self.previous);
    }
}

/// Synchronize the default stream (wait for all pending operations).
pub fn synchronize() {
    let stream = default_stream();
    check(unsafe { ffi::mlx_synchronize(stream) });
}

/// MLX's own account of its memory, in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryUse {
    /// Held by live arrays.
    pub active: usize,
    /// Freed buffers kept for reuse.
    pub cache: usize,
    /// Highest `active` since the last call to [`memory_use`].
    pub peak: usize,
}

/// Read MLX's memory counters and restart the peak measurement.
pub fn memory_use() -> MemoryUse {
    error::install();
    let (mut active, mut cache, mut peak) = (0usize, 0usize, 0usize);
    check(unsafe { ffi::mlx_get_active_memory(&mut active) });
    check(unsafe { ffi::mlx_get_cache_memory(&mut cache) });
    check(unsafe { ffi::mlx_get_peak_memory(&mut peak) });
    check(unsafe { ffi::mlx_reset_peak_memory() });
    MemoryUse {
        active,
        cache,
        peak,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn working_memory_limit_lasts_as_long_as_its_guard() {
        crate::tensor::Device::select("cpu").unwrap();
        let before = memory_limit();
        {
            let _limit = WorkingMemoryLimit::new(64 << 20);
            assert_eq!(memory_limit(), active_memory() + (64 << 20));
        }
        assert_eq!(memory_limit(), before);
    }
}
