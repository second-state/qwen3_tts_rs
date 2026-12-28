// Copyright 2026 Claude Code on behalf of Michael Yuan.
// SPDX-License-Identifier: Apache-2.0

//! Apple MLX backend via the mlx-c library.
//!
//! This module provides safe Rust wrappers around the MLX C API for
//! tensor operations on Apple Silicon with Metal GPU acceleration.

pub mod array;
pub(crate) mod error;
pub mod ffi;
pub mod io;
pub mod kernel;
pub mod ops;
pub mod signal;
pub mod stream;
