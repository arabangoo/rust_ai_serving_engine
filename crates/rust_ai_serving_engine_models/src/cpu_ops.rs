//! Small CPU building blocks of the Qwen3 forward pass.

use std::sync::{
    Mutex, PoisonError,
    atomic::{AtomicUsize, Ordering},
};

/// Below this many multiply-adds a parallel region costs more than it saves.
pub(crate) const PARALLEL_MIN_WORK: usize = 32 * 1024;

/// Elements per task of [`silu_mul`].
const SILU_BLOCK: usize = 64 * 1024;

/// Runs `task(0..count)` on candle's decode pool and collects the results.
/// Tasks are claimed one at a time, so a slow core does not hold up the rest.
pub(crate) fn run_tasks<T: Send>(
    count: usize,
    parallel: bool,
    task: impl Fn(usize) -> T + Sync,
) -> Vec<T> {
    if !parallel || count == 1 {
        return (0..count).map(task).collect();
    }
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<T>>> = (0..count).map(|_| Mutex::new(None)).collect();
    candle_core::utils::barrier_pool().execute(|_| {
        loop {
            let index = next.fetch_add(1, Ordering::Relaxed);
            let Some(slot) = slots.get(index) else { break };
            let result = task(index);
            *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(result);
        }
    });
    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(PoisonError::into_inner)
                .expect("every task ran")
        })
        .collect()
}

/// exp(x) for x <= 0, accurate to about 2 ulp, written so that loops over it
/// vectorize. Inputs below -87 (including -inf) give exactly zero.
#[inline(always)]
pub(crate) fn exp_non_positive(x: f32) -> f32 {
    // Adding and removing 1.5 * 2^23 rounds to the nearest integer and leaves
    // that integer in the low mantissa bits.
    const ROUND: f32 = 12_582_912.0;
    let clamped = x.max(-87.0);
    let shifted = clamped * std::f32::consts::LOG2_E + ROUND;
    let n = shifted - ROUND;
    let r = clamped - n * 0.693_359_4 - n * -2.121_944_4e-4;
    let p = 1.0
        + r * (1.0
            + r * (0.5
                + r * (0.166_666_67
                    + r * (0.041_666_67 + r * (0.008_333_334 + r * 0.001_388_888_9)))));
    let scale = f32::from_bits(
        shifted
            .to_bits()
            .wrapping_sub(ROUND.to_bits())
            .wrapping_add(127)
            << 23,
    );
    if x < -87.0 { 0.0 } else { p * scale }
}

/// `silu(gate) * up`, element by element.
pub(crate) fn silu_mul(gate: &[f32], up: &[f32]) -> Vec<f32> {
    assert_eq!(gate.len(), up.len());
    let block = |range: std::ops::Range<usize>, out: &mut Vec<f32>| {
        out.extend(gate[range.clone()].iter().zip(&up[range]).map(|(&x, &up)| {
            let e = exp_non_positive(-x.abs());
            let sigmoid = if x >= 0.0 { 1.0 } else { e } / (1.0 + e);
            x * sigmoid * up
        }));
    };
    let mut out = Vec::with_capacity(gate.len());
    let blocks = gate.len().div_ceil(SILU_BLOCK);
    if blocks <= 1 {
        block(0..gate.len(), &mut out);
        return out;
    }
    let parts = run_tasks(blocks, true, |index| {
        let start = index * SILU_BLOCK;
        let mut part = Vec::with_capacity(SILU_BLOCK);
        block(start..(start + SILU_BLOCK).min(gate.len()), &mut part);
        part
    });
    for part in parts {
        out.extend_from_slice(&part);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_exp_is_accurate() {
        for step in 0..87_000 {
            let x = -(step as f32) * 1e-3;
            let (got, want) = (exp_non_positive(x), x.exp());
            assert!((got - want).abs() <= want * 1e-6, "{x}: {got} vs {want}");
        }
        assert_eq!(exp_non_positive(f32::NEG_INFINITY), 0.0);
        assert_eq!(exp_non_positive(0.0), 1.0);
    }

    #[test]
    fn silu_mul_matches_the_definition() {
        let gate: Vec<f32> = (0..SILU_BLOCK + 100)
            .map(|i| (i as f32 - 32_000.0) * 1e-3)
            .collect();
        let up: Vec<f32> = gate.iter().map(|x| 1.0 + x * 0.01).collect();
        for (i, got) in silu_mul(&gate, &up).into_iter().enumerate() {
            let x = gate[i] as f64;
            let want = x / (1.0 + (-x).exp()) * up[i] as f64;
            assert!(
                (got as f64 - want).abs() <= want.abs() * 1e-5 + 1e-7,
                "{x}: {got} vs {want}"
            );
        }
    }
}
