//! Decode thread-count default for heterogeneous (hybrid) CPUs.
//!
//! Candle's quantized matvec and fused decode attention run on a barrier
//! pool sized by CANDLE_NUM_THREADS (default: all physical cores) with a
//! static equal work split. On hybrid CPUs (performance + efficiency +
//! low-power-efficiency cores) every barrier then waits for the slowest
//! core, which measurably halves decode throughput: on a 16-core
//! Core Ultra 7 255H, Qwen3-4B decode ran at 10 tok/s with 16 threads and
//! 20 tok/s with 12, and Qwen3-1.7B at 13 vs 46 tok/s. The cliff appears
//! exactly when the low-power cores join the pool.
//!
//! This module sets a bandwidth-friendly default before the pool is first
//! created: with 12 or more physical cores, leave 4 cores out. Memory-bound
//! decode saturates DRAM bandwidth below the full core count, so on
//! homogeneous many-core CPUs the cap costs little, while on hybrid CPUs it
//! removes the straggler penalty. An explicit CANDLE_NUM_THREADS always
//! wins; the default is only applied when the variable is unset.

use std::sync::Once;

static ONCE: Once = Once::new();

/// Applies the decode thread-count default once per process by setting
/// `CANDLE_NUM_THREADS` (Candle exposes no other way to size its pool).
/// Must run before the first generation: the barrier pool is created
/// lazily on the first quantized matmul and never resized.
///
/// # Safety
///
/// Writing the process environment is always sound on Windows. On every
/// other OS it is only sound while no other thread reads or writes the
/// environment, so call this from single-threaded startup: the top of
/// `main`, before an async runtime or thread pool exists.
pub unsafe fn init_decode_thread_default() {
    ONCE.call_once(|| {
        if std::env::var_os("CANDLE_NUM_THREADS").is_some() {
            return; // an explicit setting always wins
        }
        let physical = num_cpus::get_physical();
        if physical >= 12 {
            let capped = physical - 4;
            // SAFETY: upheld by this function's contract.
            unsafe { std::env::set_var("CANDLE_NUM_THREADS", capped.to_string()) };
        }
    });
}

/// Load-time hook. Model loads can happen on worker threads (an HTTP
/// handler, a Python host), where writing the environment is only sound on
/// Windows; elsewhere this is a no-op and the default must have been applied
/// at startup through [`init_decode_thread_default`].
pub fn apply_decode_thread_default() {
    // SAFETY: `set_var` is sound on Windows regardless of other threads.
    #[cfg(windows)]
    unsafe {
        init_decode_thread_default()
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn respects_existing_env_and_is_idempotent() {
        // ONCE 가 이미 소모됐을 수 있으므로 두 번 불러도 패닉이 없어야 한다는
        // 것과, 명시 설정이 있으면 그대로 남는다는 것만 확인한다.
        unsafe { std::env::set_var("CANDLE_NUM_THREADS", "5") };
        apply_decode_thread_default();
        apply_decode_thread_default();
        assert_eq!(std::env::var("CANDLE_NUM_THREADS").unwrap(), "5");
    }
}
