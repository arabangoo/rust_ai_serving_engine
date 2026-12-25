//! KV storage of one sequence and layer, and the CPU attention kernel that
//! reads it.
//!
//! There is a single copy of every key and value. Storage grows in fixed
//! chunks, so appending never moves what is already stored, truncating to a
//! prefix is a length change, and forking a sequence shares full chunks and
//! copies only the chunk it writes to. Inside a chunk the keys (then the
//! values) of one head are contiguous, which is the order the kernel reads.

use std::{cell::RefCell, collections::HashSet, sync::Arc};

use candle_core::cpu::kernels::VecOps;
use half::{f16, slice::HalfFloatSliceExt};

use crate::cpu_ops::{PARALLEL_MIN_WORK, exp_non_positive, run_tasks};

/// Positions per storage chunk, and per step of the attention kernel.
pub const KV_CHUNK: usize = 128;

/// Query rows per attention task. All rows of a task share one pass over the
/// keys and values.
const QUERY_ROWS: usize = 32;

/// Tasks with at least this many query rows use matrix kernels; smaller ones
/// (decode) use one dot product per pair.
const GEMM_MIN_ROWS: usize = 8;

/// Element type keys and values are stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvDtype {
    /// Half precision: half the memory, expanded to f32 while reading.
    F16,
    F32,
}

impl KvDtype {
    /// `RASE_KV_DTYPE=f32` selects full precision; the default is f16.
    pub fn from_env() -> Self {
        match std::env::var("RASE_KV_DTYPE") {
            Ok(value) if value.eq_ignore_ascii_case("f32") => Self::F32,
            _ => Self::F16,
        }
    }

    pub(crate) fn size(self) -> usize {
        match self {
            Self::F16 => 2,
            Self::F32 => 4,
        }
    }
}

trait KvElement: Copy + Default + Send + Sync + 'static {
    fn store(src: &[f32], dst: &mut [Self]);
    /// Returns `src` as f32, using `scratch` when a conversion is needed.
    fn load<'a>(src: &'a [Self], scratch: &'a mut [f32]) -> &'a [f32];

    /// Fused form of "load, then dot every query with every key" for a few
    /// queries: `scores[i][j] = queries[i] . keys[j]`. False when there is none.
    fn dots(_queries: &[f32], _keys: &[Self], _dim: usize, _scores: &mut [f32]) -> bool {
        false
    }

    /// Fused form of `acc[i] += sum over j of weights[i][j] * values[j]`.
    fn accumulate(_weights: &[f32], _values: &[Self], _dim: usize, _acc: &mut [f32]) -> bool {
        false
    }
}

impl KvElement for f32 {
    fn store(src: &[f32], dst: &mut [Self]) {
        dst.copy_from_slice(src);
    }

    fn load<'a>(src: &'a [Self], _: &'a mut [f32]) -> &'a [f32] {
        src
    }
}

impl KvElement for f16 {
    fn store(src: &[f32], dst: &mut [Self]) {
        dst.convert_from_f32_slice(src);
    }

    fn load<'a>(src: &'a [Self], scratch: &'a mut [f32]) -> &'a [f32] {
        let scratch = &mut scratch[..src.len()];
        src.convert_to_f32_slice(scratch);
        scratch
    }

    #[cfg(target_arch = "x86_64")]
    fn dots(queries: &[f32], keys: &[Self], dim: usize, scores: &mut [f32]) -> bool {
        f16c::dots(queries, keys, dim, scores)
    }

    #[cfg(target_arch = "x86_64")]
    fn accumulate(weights: &[f32], values: &[Self], dim: usize, acc: &mut [f32]) -> bool {
        f16c::accumulate(weights, values, dim, acc)
    }
}

/// Half-precision kernels that convert in registers. Converting to a buffer
/// first costs as much as the arithmetic when only a few queries share it.
#[cfg(target_arch = "x86_64")]
mod f16c {
    use half::f16;
    use std::arch::x86_64::*;

    const LANES: usize = 8;

    fn usable(dim: usize) -> bool {
        dim.is_multiple_of(LANES)
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
            && is_x86_feature_detected!("f16c")
    }

    pub fn dots(queries: &[f32], keys: &[f16], dim: usize, scores: &mut [f32]) -> bool {
        if !usable(dim) {
            return false;
        }
        let n = keys.len() / dim;
        assert!(keys.len() == n * dim && scores.len() == queries.len() / dim * n);
        for (queries, scores) in queries.chunks(4 * dim).zip(scores.chunks_mut(4 * n)) {
            // SAFETY: the features were detected and the lengths checked.
            unsafe {
                match queries.len() / dim {
                    1 => dots_n::<1>(queries, keys, dim, scores),
                    2 => dots_n::<2>(queries, keys, dim, scores),
                    3 => dots_n::<3>(queries, keys, dim, scores),
                    _ => dots_n::<4>(queries, keys, dim, scores),
                }
            }
        }
        true
    }

    /// # Safety
    /// Needs the enabled features, `queries` of `Q * dim` elements and
    /// `scores` of `Q` per key; `dim` is a multiple of `LANES`.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn dots_n<const Q: usize>(
        queries: &[f32],
        keys: &[f16],
        dim: usize,
        scores: &mut [f32],
    ) {
        let n = keys.len() / dim;
        for j in 0..n {
            let mut sums = [_mm256_setzero_ps(); Q];
            for t in (0..dim).step_by(LANES) {
                // SAFETY: j < n and t + LANES <= dim keep every read in bounds.
                unsafe {
                    let key = _mm_loadu_si128(keys.as_ptr().add(j * dim + t).cast());
                    let key = _mm256_cvtph_ps(key);
                    for (q, sum) in sums.iter_mut().enumerate() {
                        let query = _mm256_loadu_ps(queries.as_ptr().add(q * dim + t));
                        *sum = _mm256_fmadd_ps(key, query, *sum);
                    }
                }
            }
            for (q, sum) in sums.into_iter().enumerate() {
                let half = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps::<1>(sum));
                let half = _mm_add_ps(half, _mm_movehl_ps(half, half));
                let total = _mm_add_ss(half, _mm_shuffle_ps::<1>(half, half));
                scores[q * n + j] = _mm_cvtss_f32(total);
            }
        }
    }

    pub fn accumulate(weights: &[f32], values: &[f16], dim: usize, acc: &mut [f32]) -> bool {
        if !usable(dim) {
            return false;
        }
        let n = values.len() / dim;
        assert!(values.len() == n * dim && weights.len() == acc.len() / dim * n);
        for (weights, acc) in weights.chunks(4 * n).zip(acc.chunks_mut(4 * dim)) {
            // SAFETY: the features were detected and the lengths checked.
            unsafe {
                match acc.len() / dim {
                    1 => accumulate_n::<1>(weights, values, dim, acc),
                    2 => accumulate_n::<2>(weights, values, dim, acc),
                    3 => accumulate_n::<3>(weights, values, dim, acc),
                    _ => accumulate_n::<4>(weights, values, dim, acc),
                }
            }
        }
        true
    }

    /// Walks down the rows for 8 columns at a time, so the running sums stay
    /// in registers.
    ///
    /// # Safety
    /// Needs the enabled features, `acc` of `Q * dim` elements and `weights`
    /// of `Q` per value row; `dim` is a multiple of `LANES`.
    #[target_feature(enable = "avx2,fma,f16c")]
    unsafe fn accumulate_n<const Q: usize>(
        weights: &[f32],
        values: &[f16],
        dim: usize,
        acc: &mut [f32],
    ) {
        let n = values.len() / dim;
        for t in (0..dim).step_by(LANES) {
            // SAFETY: j < n, q < Q and t + LANES <= dim keep every access in
            // bounds.
            unsafe {
                let mut sums = [_mm256_setzero_ps(); Q];
                for (q, sum) in sums.iter_mut().enumerate() {
                    *sum = _mm256_loadu_ps(acc.as_ptr().add(q * dim + t));
                }
                for j in 0..n {
                    let value = _mm_loadu_si128(values.as_ptr().add(j * dim + t).cast());
                    let value = _mm256_cvtph_ps(value);
                    for (q, sum) in sums.iter_mut().enumerate() {
                        let weight = _mm256_broadcast_ss(&*weights.as_ptr().add(q * n + j));
                        *sum = _mm256_fmadd_ps(value, weight, *sum);
                    }
                }
                for (q, sum) in sums.into_iter().enumerate() {
                    _mm256_storeu_ps(acc.as_mut_ptr().add(q * dim + t), sum);
                }
            }
        }
    }
}

type Chunks<E> = Vec<Arc<Vec<E>>>;

#[derive(Clone, Debug)]
enum Storage {
    F16(Chunks<f16>),
    F32(Chunks<f32>),
}

/// Keys and values of one layer for one sequence.
#[derive(Clone, Debug)]
pub struct KvStore {
    storage: Storage,
    heads: usize,
    dim: usize,
    len: usize,
}

/// Start of the keys of `head` in a chunk; its values follow the keys.
fn head_offset(head: usize, dim: usize) -> usize {
    head * 2 * KV_CHUNK * dim
}

fn append_to<E: KvElement>(
    chunks: &mut Chunks<E>,
    (heads, dim, len): (usize, usize, usize),
    keys: &[f32],
    values: &[f32],
    count: usize,
) {
    let mut done = 0;
    while done < count {
        let position = len + done;
        let (index, row) = (position / KV_CHUNK, position % KV_CHUNK);
        if index == chunks.len() {
            chunks.push(Arc::new(vec![E::default(); 2 * heads * KV_CHUNK * dim]));
        }
        let rows = (KV_CHUNK - row).min(count - done);
        // Copies the chunk first when another sequence still shares it.
        let chunk = Arc::make_mut(&mut chunks[index]);
        for head in 0..heads {
            let source = (head * count + done) * dim..(head * count + done + rows) * dim;
            let key_at = head_offset(head, dim) + row * dim;
            let value_at = key_at + KV_CHUNK * dim;
            E::store(
                &keys[source.clone()],
                &mut chunk[key_at..key_at + rows * dim],
            );
            E::store(&values[source], &mut chunk[value_at..value_at + rows * dim]);
        }
        done += rows;
    }
}

impl KvStore {
    pub fn new(dtype: KvDtype, heads: usize, dim: usize) -> Self {
        Self {
            storage: match dtype {
                KvDtype::F16 => Storage::F16(Vec::new()),
                KvDtype::F32 => Storage::F32(Vec::new()),
            },
            heads,
            dim,
            len: 0,
        }
    }

    /// Positions currently stored.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn dtype(&self) -> KvDtype {
        match self.storage {
            Storage::F16(_) => KvDtype::F16,
            Storage::F32(_) => KvDtype::F32,
        }
    }

    /// Appends `count` positions laid out `[heads][count][dim]`.
    pub fn append(&mut self, keys: &[f32], values: &[f32], count: usize) {
        assert_eq!(keys.len(), self.heads * count * self.dim);
        assert_eq!(values.len(), keys.len());
        let shape = (self.heads, self.dim, self.len);
        match &mut self.storage {
            Storage::F16(chunks) => append_to(chunks, shape, keys, values, count),
            Storage::F32(chunks) => append_to(chunks, shape, keys, values, count),
        }
        self.len += count;
    }

    /// Keeps the first `len` positions and frees the chunks past them.
    pub fn truncate(&mut self, len: usize) {
        if len >= self.len {
            return;
        }
        let keep = len.div_ceil(KV_CHUNK);
        match &mut self.storage {
            Storage::F16(chunks) => chunks.truncate(keep),
            Storage::F32(chunks) => chunks.truncate(keep),
        }
        self.len = len;
    }

    /// Bytes held by chunks not yet recorded in `seen`, so shared chunks are
    /// counted once across sequences.
    pub fn unique_bytes(&self, seen: &mut HashSet<usize>) -> usize {
        fn count<E>(chunks: &Chunks<E>, seen: &mut HashSet<usize>) -> usize {
            chunks
                .iter()
                .filter(|chunk| seen.insert(Arc::as_ptr(chunk) as usize))
                .map(|chunk| chunk.len() * size_of::<E>())
                .sum()
        }
        match &self.storage {
            Storage::F16(chunks) => count(chunks, seen),
            Storage::F32(chunks) => count(chunks, seen),
        }
    }

    /// Passes the stored bytes to `sink`: per chunk and head, the filled key
    /// rows and then the filled value rows.
    pub fn write_to<X>(&self, mut sink: impl FnMut(&[u8]) -> Result<(), X>) -> Result<(), X> {
        match &self.storage {
            Storage::F16(chunks) => self.write_chunks(chunks, &mut sink),
            Storage::F32(chunks) => self.write_chunks(chunks, &mut sink),
        }
    }

    fn write_chunks<E: bytemuck::Pod, X>(
        &self,
        chunks: &Chunks<E>,
        sink: &mut impl FnMut(&[u8]) -> Result<(), X>,
    ) -> Result<(), X> {
        for (index, chunk) in chunks.iter().enumerate() {
            let rows = (self.len - index * KV_CHUNK).min(KV_CHUNK);
            for head in 0..self.heads {
                let keys = head_offset(head, self.dim);
                for start in [keys, keys + KV_CHUNK * self.dim] {
                    sink(bytemuck::cast_slice(&chunk[start..start + rows * self.dim]))?;
                }
            }
        }
        Ok(())
    }

    /// Rebuilds a store of `len` positions from [`write_to`](Self::write_to)
    /// output, pulling bytes from `source`.
    pub fn read_from<X>(
        dtype: KvDtype,
        (heads, dim, len): (usize, usize, usize),
        mut source: impl FnMut(&mut [u8]) -> Result<(), X>,
    ) -> Result<Self, X> {
        fn read<E: KvElement + bytemuck::Pod, X>(
            (heads, dim, len): (usize, usize, usize),
            source: &mut impl FnMut(&mut [u8]) -> Result<(), X>,
        ) -> Result<Chunks<E>, X> {
            let mut chunks = Vec::with_capacity(len.div_ceil(KV_CHUNK));
            for first in (0..len).step_by(KV_CHUNK) {
                let rows = (len - first).min(KV_CHUNK);
                let mut chunk = vec![E::default(); 2 * heads * KV_CHUNK * dim];
                for head in 0..heads {
                    let keys = head_offset(head, dim);
                    for start in [keys, keys + KV_CHUNK * dim] {
                        source(bytemuck::cast_slice_mut(
                            &mut chunk[start..start + rows * dim],
                        ))?;
                    }
                }
                chunks.push(Arc::new(chunk));
            }
            Ok(chunks)
        }
        let shape = (heads, dim, len);
        let storage = match dtype {
            KvDtype::F16 => Storage::F16(read(shape, &mut source)?),
            KvDtype::F32 => Storage::F32(read(shape, &mut source)?),
        };
        Ok(Self {
            storage,
            heads,
            dim,
            len,
        })
    }

    /// Causal attention of the last `count` stored positions over everything
    /// stored so far.
    ///
    /// `queries` is `[query_heads][count][dim]`; query heads are spread evenly
    /// over the stored heads (grouped-query attention). The result is
    /// `[count][query_heads * dim]`, ready for the output projection.
    pub fn attend(&self, queries: &[f32], query_heads: usize, count: usize) -> Vec<f32> {
        match &self.storage {
            Storage::F16(chunks) => self.attend_chunks(chunks, queries, query_heads, count),
            Storage::F32(chunks) => self.attend_chunks(chunks, queries, query_heads, count),
        }
    }

    fn attend_chunks<E: KvElement>(
        &self,
        chunks: &Chunks<E>,
        queries: &[f32],
        query_heads: usize,
        count: usize,
    ) -> Vec<f32> {
        let dim = self.dim;
        assert_eq!(queries.len(), query_heads * count * dim);
        assert!(count <= self.len && query_heads.is_multiple_of(self.heads));
        let group = query_heads / self.heads;
        let rows_per_task = (QUERY_ROWS / group).max(1);
        let blocks = count.div_ceil(rows_per_task);
        let first_query = self.len - count;

        let run = |task: usize| -> Vec<f32> {
            let (head, block) = (task / blocks, task % blocks);
            let start = block * rows_per_task;
            let rows = rows_per_task.min(count - start);
            // Gather the task's queries: `rows` positions for each query head.
            let mut block_queries = Vec::with_capacity(group * rows * dim);
            for query_head in head * group..(head + 1) * group {
                let at = (query_head * count + start) * dim;
                block_queries.extend_from_slice(&queries[at..at + rows * dim]);
            }
            attend_block(chunks, head, dim, &block_queries, rows, first_query + start)
        };

        let tasks = self.heads * blocks;
        let work = query_heads * count * self.len * dim;
        let results = run_tasks(tasks, work >= PARALLEL_MIN_WORK, run);

        let mut out = vec![0f32; count * query_heads * dim];
        for (task, result) in results.iter().enumerate() {
            let (head, block) = (task / blocks, task % blocks);
            let start = block * rows_per_task;
            let rows = rows_per_task.min(count - start);
            for (index, row) in result.chunks_exact(dim).enumerate() {
                let (query_head, position) = (head * group + index / rows, start + index % rows);
                let at = (position * query_heads + query_head) * dim;
                out[at..at + dim].copy_from_slice(row);
            }
        }
        out
    }
}

/// `dst (rows x cols) = keep * dst + factor * lhs (rows x inner) * rhs (inner x cols)`,
/// all row-major.
fn gemm_rows(
    (rows, inner, cols): (usize, usize, usize),
    dst: &mut [f32],
    accumulate: bool,
    lhs: &[f32],
    (rhs, rhs_transposed): (&[f32], bool),
    factor: f32,
) {
    assert!(dst.len() >= rows * cols && lhs.len() >= rows * inner && rhs.len() >= inner * cols);
    let (rhs_cs, rhs_rs) = if rhs_transposed {
        (inner as isize, 1)
    } else {
        (1, cols as isize)
    };
    // SAFETY: the assert covers every element the strides can reach, and
    // `dst` is exclusively borrowed.
    unsafe {
        gemm::gemm(
            rows,
            cols,
            inner,
            dst.as_mut_ptr(),
            1,
            cols as isize,
            accumulate,
            lhs.as_ptr(),
            1,
            inner as isize,
            rhs.as_ptr(),
            rhs_cs,
            rhs_rs,
            if accumulate { 1.0f32 } else { 0.0 },
            factor,
            false,
            false,
            false,
            gemm::Parallelism::None,
        );
    }
}

thread_local! {
    static SCRATCH: RefCell<(Vec<f32>, Vec<f32>)> = const { RefCell::new((Vec::new(), Vec::new())) };
}

/// Attention of one task: `queries` is `[group][rows][dim]`, and row `i` of
/// every group sits at sequence position `first + i`.
///
/// The softmax is exact and streamed chunk by chunk: each query keeps its
/// running maximum score, and what was accumulated under an older maximum is
/// rescaled when a chunk raises it. No score matrix over the whole history
/// is ever built.
fn attend_block<E: KvElement>(
    chunks: &Chunks<E>,
    head: usize,
    dim: usize,
    queries: &[f32],
    rows: usize,
    first: usize,
) -> Vec<f32> {
    let query_rows = queries.len() / dim;
    let visible = first + rows;
    let scale = 1.0 / (dim as f32).sqrt();
    let mut acc = vec![0f32; query_rows * dim];
    let mut peak = vec![f32::NEG_INFINITY; query_rows];
    let mut total = vec![0f32; query_rows];
    let mut scores = vec![0f32; query_rows * KV_CHUNK];
    let use_gemm = query_rows >= GEMM_MIN_ROWS;

    SCRATCH.with_borrow_mut(|(key_scratch, value_scratch)| {
        key_scratch.resize(KV_CHUNK * dim, 0.0);
        value_scratch.resize(KV_CHUNK * dim, 0.0);

        for (index, chunk) in chunks[..visible.div_ceil(KV_CHUNK)].iter().enumerate() {
            let base = index * KV_CHUNK;
            let n = (visible - base).min(KV_CHUNK);
            let key_at = head_offset(head, dim);
            let value_at = key_at + KV_CHUNK * dim;
            let keys = &chunk[key_at..key_at + n * dim];
            let scores = &mut scores[..query_rows * n];

            if use_gemm {
                let keys = E::load(keys, key_scratch);
                gemm_rows(
                    (query_rows, dim, n),
                    scores,
                    false,
                    queries,
                    (keys, true),
                    scale,
                );
            } else if E::dots(queries, keys, dim, scores) {
                scores.iter_mut().for_each(|score| *score *= scale);
            } else {
                let keys = E::load(keys, key_scratch);
                for (query, row) in queries.chunks_exact(dim).zip(scores.chunks_exact_mut(n)) {
                    for (key, score) in keys.chunks_exact(dim).zip(row) {
                        // SAFETY: both slices are exactly `dim` long.
                        unsafe { f32::vec_dot(query.as_ptr(), key.as_ptr(), score, dim) };
                        *score *= scale;
                    }
                }
            }

            // Scores become weights relative to each query's running peak.
            for (i, row) in scores.chunks_exact_mut(n).enumerate() {
                let last_visible = first + i % rows;
                let seen = (last_visible + 1).saturating_sub(base).min(n);
                row[seen..].fill(f32::NEG_INFINITY);
                let chunk_peak = row[..seen].iter().fold(f32::NEG_INFINITY, |max, &score| {
                    if score > max { score } else { max }
                });
                if chunk_peak > peak[i] {
                    let rescale = (peak[i] - chunk_peak).exp();
                    for value in &mut acc[i * dim..(i + 1) * dim] {
                        *value *= rescale;
                    }
                    total[i] *= rescale;
                    peak[i] = chunk_peak;
                }
                let peak = peak[i];
                for score in row.iter_mut() {
                    *score = exp_non_positive(*score - peak);
                }
                total[i] += row.iter().sum::<f32>();
            }

            let values = &chunk[value_at..value_at + n * dim];
            if use_gemm {
                let values = E::load(values, value_scratch);
                gemm_rows(
                    (query_rows, n, dim),
                    &mut acc,
                    true,
                    scores,
                    (values, false),
                    1.0,
                );
            } else if !E::accumulate(scores, values, dim, &mut acc) {
                let values = E::load(values, value_scratch);
                for (weights, acc) in scores.chunks_exact(n).zip(acc.chunks_exact_mut(dim)) {
                    for (value, &weight) in values.chunks_exact(dim).zip(weights) {
                        for (a, &v) in acc.iter_mut().zip(value) {
                            *a += weight * v;
                        }
                    }
                }
            }
        }
    });

    for (row, &total) in acc.chunks_exact_mut(dim).zip(&total) {
        let inverse = 1.0 / total;
        for value in row {
            *value *= inverse;
        }
    }
    acc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wave(n: usize, phase: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32) * 0.37 + phase).sin() * 1.5)
            .collect()
    }

    /// `[heads][len][dim]` rows `from..to`, as `append` and `attend` take them.
    fn rows(all: &[f32], heads: usize, len: usize, dim: usize, from: usize, to: usize) -> Vec<f32> {
        (0..heads)
            .flat_map(|h| all[(h * len + from) * dim..(h * len + to) * dim].to_vec())
            .collect()
    }

    fn reference(q: &[f32], k: &[f32], v: &[f32], shape: [usize; 4]) -> Vec<f32> {
        let [query_heads, heads, len, dim] = shape;
        let mut out = vec![0f32; len * query_heads * dim];
        for qh in 0..query_heads {
            let head = qh / (query_heads / heads);
            for i in 0..len {
                let query = &q[(qh * len + i) * dim..][..dim];
                let scores: Vec<f64> = (0..=i)
                    .map(|j| {
                        let key = &k[(head * len + j) * dim..][..dim];
                        let dot: f64 = query
                            .iter()
                            .zip(key)
                            .map(|(a, b)| *a as f64 * *b as f64)
                            .sum();
                        dot / (dim as f64).sqrt()
                    })
                    .collect();
                let peak = scores.iter().cloned().fold(f64::MIN, f64::max);
                let total: f64 = scores.iter().map(|s| (s - peak).exp()).sum();
                for (j, score) in scores.iter().enumerate() {
                    let weight = (score - peak).exp() / total;
                    for t in 0..dim {
                        out[(i * query_heads + qh) * dim + t] +=
                            (weight * v[(head * len + j) * dim + t] as f64) as f32;
                    }
                }
            }
        }
        out
    }

    fn assert_close(got: &[f32], want: &[f32], tolerance: f32) {
        assert_eq!(got.len(), want.len());
        for (index, (a, b)) in got.iter().zip(want).enumerate() {
            assert!((a - b).abs() < tolerance, "{index}: {a} vs {b}");
        }
    }

    /// Any split of a sequence into appended pieces must give the result of a
    /// naive softmax over the whole history, for both storage types.
    #[test]
    fn attention_matches_the_reference_for_every_split() {
        let len = 2 * KV_CHUNK + 37;
        for (query_heads, heads) in [(4usize, 2usize), (4, 1), (2, 2)] {
            let dim = 16;
            let q = wave(query_heads * len * dim, 0.0);
            let k = wave(heads * len * dim, 1.3);
            let v = wave(heads * len * dim, 2.6);
            let want = reference(&q, &k, &v, [query_heads, heads, len, dim]);
            for (dtype, tolerance) in [(KvDtype::F32, 1e-4), (KvDtype::F16, 3e-3)] {
                for splits in [
                    vec![len],
                    vec![100, 1, 1, 60, 64, len - 226],
                    vec![5, len - 5],
                ] {
                    let mut store = KvStore::new(dtype, heads, dim);
                    let mut got = Vec::new();
                    let mut at = 0;
                    for count in splits {
                        store.append(
                            &rows(&k, heads, len, dim, at, at + count),
                            &rows(&v, heads, len, dim, at, at + count),
                            count,
                        );
                        let queries = rows(&q, query_heads, len, dim, at, at + count);
                        got.extend(store.attend(&queries, query_heads, count));
                        at += count;
                    }
                    assert_eq!(store.len(), len);
                    assert_close(&got, &want, tolerance);
                }
            }
        }
    }

    /// Dimensions the fused kernels do not take must still be right.
    #[test]
    fn unusual_shapes_match_the_reference() {
        for (query_heads, heads, dim) in [(6usize, 2usize, 12usize), (5, 1, 24), (3, 1, 8)] {
            let len = KV_CHUNK + 3;
            let q = wave(query_heads * len * dim, 0.0);
            let k = wave(heads * len * dim, 1.3);
            let v = wave(heads * len * dim, 2.6);
            let want = reference(&q, &k, &v, [query_heads, heads, len, dim]);
            let mut store = KvStore::new(KvDtype::F16, heads, dim);
            let mut got = Vec::new();
            for at in 0..len {
                store.append(
                    &rows(&k, heads, len, dim, at, at + 1),
                    &rows(&v, heads, len, dim, at, at + 1),
                    1,
                );
                got.extend(store.attend(
                    &rows(&q, query_heads, len, dim, at, at + 1),
                    query_heads,
                    1,
                ));
            }
            assert_close(&got, &want, 3e-3);
        }
    }

    #[test]
    fn a_fork_does_not_see_later_writes_and_shares_memory() {
        let (heads, dim) = (2usize, 8usize);
        let piece = |count: usize, phase: f32| wave(heads * count * dim, phase);
        let mut original = KvStore::new(KvDtype::F16, heads, dim);
        original.append(&piece(300, 0.0), &piece(300, 1.0), 300);
        let query = wave(4 * dim, 0.5);
        let before = original.attend(&query, 4, 1);

        let mut fork = original.clone();
        fork.truncate(200);
        fork.append(&piece(50, 7.0), &piece(50, 8.0), 50);
        assert_eq!((original.len(), fork.len()), (300, 250));
        assert_eq!(original.attend(&query, 4, 1), before);

        // Chunk 0 is shared, chunk 1 was copied on write, chunk 2 dropped.
        let chunk_bytes = 2 * heads * KV_CHUNK * dim * 2;
        let mut seen = HashSet::new();
        assert_eq!(original.unique_bytes(&mut seen), 3 * chunk_bytes);
        assert_eq!(fork.unique_bytes(&mut seen), chunk_bytes);
    }

    #[test]
    fn stores_survive_a_byte_round_trip() {
        let (heads, dim, len) = (2usize, 8usize, KV_CHUNK + 9);
        for dtype in [KvDtype::F16, KvDtype::F32] {
            let mut store = KvStore::new(dtype, heads, dim);
            store.append(
                &wave(heads * len * dim, 0.0),
                &wave(heads * len * dim, 1.0),
                len,
            );
            let mut bytes = Vec::new();
            store
                .write_to(|part| {
                    bytes.extend_from_slice(part);
                    Ok::<_, ()>(())
                })
                .unwrap();
            assert_eq!(bytes.len(), 2 * heads * len * dim * dtype.size());
            let mut rest = bytes.as_slice();
            let back = KvStore::read_from(dtype, (heads, dim, len), |part| {
                let (head, tail) = rest.split_at(part.len());
                part.copy_from_slice(head);
                rest = tail;
                Ok::<_, ()>(())
            })
            .unwrap();
            let query = wave(2 * dim, 0.5);
            assert_eq!(back.attend(&query, 2, 1), store.attend(&query, 2, 1));
        }
    }

    /// Compares the kernel with candle's fused decode attention.
    /// `cargo test --release -- --ignored --nocapture bench_decode_attention`
    #[test]
    #[ignore = "benchmark"]
    fn bench_decode_attention() {
        use candle_nn::attention::cpu_flash::causal::causal_decode_f32_interleaved;
        use candle_nn::kv_cache::RawInterleavedKvCache;
        let median = |f: &mut dyn FnMut()| {
            let mut times: Vec<f64> = (0..200)
                .map(|_| {
                    let started = std::time::Instant::now();
                    f();
                    started.elapsed().as_secs_f64() * 1e6
                })
                .collect();
            times.sort_by(f64::total_cmp);
            times[100]
        };
        for (query_heads, heads) in [(16usize, 8usize), (32, 8)] {
            for len in [64usize, 512, 2048, 8192] {
                let dim = 128;
                let (k, v) = (wave(heads * len * dim, 1.0), wave(heads * len * dim, 2.0));
                let q = wave(query_heads * dim, 0.0);
                let mut raw = RawInterleavedKvCache::new(heads, dim, len);
                for i in 0..len {
                    raw.write_kv(
                        &rows(&k, heads, len, dim, i, i + 1),
                        &rows(&v, heads, len, dim, i, i + 1),
                    );
                }
                let candle = median(&mut || {
                    let scale = 1.0 / (dim as f32).sqrt();
                    causal_decode_f32_interleaved(
                        &q,
                        raw.data(),
                        query_heads,
                        heads,
                        dim,
                        len,
                        scale,
                    )
                    .unwrap();
                });
                let mut line = format!("{query_heads}/{heads} len {len:5}: candle {candle:8.1}us");
                for dtype in [KvDtype::F32, KvDtype::F16] {
                    let mut store = KvStore::new(dtype, heads, dim);
                    store.append(&k, &v, len);
                    let time = median(&mut || {
                        store.attend(&q, query_heads, 1);
                    });
                    line += &format!("  {dtype:?} {time:8.1}us");
                }
                println!("{line}");
            }
        }
    }
}
