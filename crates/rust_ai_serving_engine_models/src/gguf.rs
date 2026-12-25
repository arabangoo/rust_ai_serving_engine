//! GGUF file access: metadata plus tensors, memory-mapped on the CPU.
//!
//! Mapped weights cost no load-time copy and stay reclaimable by the OS. This
//! matters on x86, where candle keeps its own repacked copy of the matrices
//! it multiplies with: without mapping, both copies are pinned in memory.

use std::{
    borrow::Cow,
    fs::File,
    io::{BufReader, Cursor},
    marker::PhantomData,
    path::Path,
    sync::Arc,
};

use candle_core::quantized::{
    GgmlDType, QStorage, QTensor, QuantizedType, gguf_file,
    k_quants::{
        self, BlockQ2K, BlockQ3K, BlockQ4_0, BlockQ4_1, BlockQ4K, BlockQ5_0, BlockQ5_1, BlockQ5K,
        BlockQ6K, BlockQ8_0, BlockQ8_1, GgmlType,
    },
};
use candle_core::{CpuStorage, Device, Result, bail};
use half::f16;
use memmap2::Mmap;

/// Quantized blocks that live in a mapped file.
struct MappedBlocks<T> {
    map: Arc<Mmap>,
    offset: usize,
    len: usize,
    block: PhantomData<fn() -> T>,
}

impl<T: GgmlType> MappedBlocks<T> {
    /// None when the range is out of bounds or misaligned for `T`.
    fn new(map: Arc<Mmap>, offset: usize, bytes: usize) -> Option<Self> {
        let range = map.get(offset..offset.checked_add(bytes)?)?;
        if !(range.as_ptr() as usize).is_multiple_of(align_of::<T>())
            || !bytes.is_multiple_of(size_of::<T>())
        {
            return None;
        }
        Some(Self {
            map,
            offset,
            len: bytes / size_of::<T>(),
            block: PhantomData,
        })
    }

    fn blocks(&self) -> &[T] {
        // SAFETY: `new` checked bounds and alignment, the map is read-only and
        // kept alive by the Arc, and ggml blocks are plain integers and floats
        // valid for any bit pattern.
        unsafe { std::slice::from_raw_parts(self.map.as_ptr().add(self.offset).cast(), self.len) }
    }
}

impl<T: GgmlType> QuantizedType for MappedBlocks<T> {
    fn dtype(&self) -> GgmlDType {
        T::DTYPE
    }

    fn matmul_t(&self, mkn: (usize, usize, usize), lhs: &[f32], dst: &mut [f32]) -> Result<()> {
        k_quants::matmul(mkn, lhs, self.blocks(), dst)
    }

    fn matmul_t_f16(&self, mkn: (usize, usize, usize), lhs: &[f16], dst: &mut [f16]) -> Result<()> {
        k_quants::matmul_f16(mkn, lhs, self.blocks(), dst)
    }

    fn embedding(&self, ids: &[u32], rows: usize, hidden: usize) -> Result<CpuStorage> {
        let row_blocks = hidden / T::BLCK_SIZE;
        if !hidden.is_multiple_of(T::BLCK_SIZE) || self.len != rows * row_blocks {
            bail!("embedding shape {rows}x{hidden} does not match the mapped tensor")
        }
        let mut out = vec![0f32; ids.len() * hidden];
        for (&id, row) in ids.iter().zip(out.chunks_exact_mut(hidden)) {
            let id = id as usize;
            if id >= rows {
                bail!("embedding id {id} is out of range for {rows} rows")
            }
            T::to_float(&self.blocks()[id * row_blocks..(id + 1) * row_blocks], row);
        }
        Ok(CpuStorage::F32(out))
    }

    fn dequantize(&self, elem_count: usize) -> Result<CpuStorage> {
        let mut out = vec![0f32; elem_count];
        T::to_float(self.blocks(), &mut out);
        Ok(CpuStorage::F32(out))
    }

    fn storage_size_in_bytes(&self) -> usize {
        self.len * size_of::<T>()
    }

    fn as_ptr(&self) -> *const u8 {
        self.blocks().as_ptr().cast()
    }

    fn block_size(&self) -> usize {
        T::BLCK_SIZE
    }

    fn from_float(&mut self, _: &[f32]) {
        unreachable!("mapped weights are read-only")
    }

    fn from_float_imatrix(&mut self, _: &[f32], _: &[f32], _: usize) {
        unreachable!("mapped weights are read-only")
    }

    fn size(&self) -> usize {
        self.storage_size_in_bytes()
    }
}

fn mapped_storage(
    dtype: GgmlDType,
    map: &Arc<Mmap>,
    offset: usize,
    bytes: usize,
) -> Option<Box<dyn QuantizedType>> {
    fn boxed<T: GgmlType + 'static>(
        map: &Arc<Mmap>,
        offset: usize,
        bytes: usize,
    ) -> Option<Box<dyn QuantizedType>> {
        MappedBlocks::<T>::new(map.clone(), offset, bytes).map(|blocks| Box::new(blocks) as _)
    }
    match dtype {
        GgmlDType::Q2K => boxed::<BlockQ2K>(map, offset, bytes),
        GgmlDType::Q3K => boxed::<BlockQ3K>(map, offset, bytes),
        GgmlDType::Q4_0 => boxed::<BlockQ4_0>(map, offset, bytes),
        GgmlDType::Q4_1 => boxed::<BlockQ4_1>(map, offset, bytes),
        GgmlDType::Q4K => boxed::<BlockQ4K>(map, offset, bytes),
        GgmlDType::Q5_0 => boxed::<BlockQ5_0>(map, offset, bytes),
        GgmlDType::Q5_1 => boxed::<BlockQ5_1>(map, offset, bytes),
        GgmlDType::Q5K => boxed::<BlockQ5K>(map, offset, bytes),
        GgmlDType::Q6K => boxed::<BlockQ6K>(map, offset, bytes),
        GgmlDType::Q8_0 => boxed::<BlockQ8_0>(map, offset, bytes),
        GgmlDType::Q8_1 => boxed::<BlockQ8_1>(map, offset, bytes),
        // Unquantized tensors (norms) are small and converted on load anyway.
        _ => None,
    }
}

enum Source {
    Mapped(Arc<Mmap>),
    Streamed(BufReader<File>),
}

/// An open GGUF file.
pub struct GgufFile {
    pub content: gguf_file::Content,
    source: Source,
}

impl GgufFile {
    /// Opens a GGUF file, mapping it unless `RASE_MMAP=0`. When mapping is not
    /// possible (some network filesystems), it is read through a buffer.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let use_mmap = std::env::var("RASE_MMAP").map_or(true, |value| value != "0");
        Self::open_with(path, use_mmap)
    }

    pub fn open_with(path: impl AsRef<Path>, use_mmap: bool) -> Result<Self> {
        let file = File::open(path)?;
        if use_mmap {
            // SAFETY: the map is read-only. Registered weights are hashed right
            // before loading and must not be rewritten in place while loaded;
            // replacing the file (write new, rename) is fine.
            if let Ok(map) = unsafe { Mmap::map(&file) } {
                let content = gguf_file::Content::read(&mut Cursor::new(&map[..]))?;
                return Ok(Self {
                    content,
                    source: Source::Mapped(Arc::new(map)),
                });
            }
        }
        let mut reader = BufReader::new(file);
        let content = gguf_file::Content::read(&mut reader)?;
        Ok(Self {
            content,
            source: Source::Streamed(reader),
        })
    }

    /// Loads one tensor onto `device`. CPU block-quantized tensors borrow the
    /// mapped file; everything else is copied.
    pub fn tensor(&mut self, name: &str, device: &Device) -> Result<QTensor> {
        let Some(info) = self.content.tensor_infos.get(name) else {
            bail!("cannot find tensor {name} in the GGUF file")
        };
        let start = self.content.tensor_data_offset;
        let map = match &mut self.source {
            Source::Streamed(reader) => return info.read(reader, start, device),
            Source::Mapped(map) => map,
        };
        let (elements, dtype) = (info.shape.elem_count(), info.ggml_dtype);
        if !elements.is_multiple_of(dtype.block_size()) {
            bail!("tensor {name} is not divisible into {dtype:?} blocks")
        }
        let bytes = elements / dtype.block_size() * dtype.type_size();
        let offset = usize::try_from(start.saturating_add(info.offset)).unwrap_or(usize::MAX);
        let Some(data) = offset
            .checked_add(bytes)
            .and_then(|end| map.get(offset..end))
        else {
            bail!("tensor {name} reaches past the end of the GGUF file")
        };
        let mapped = device
            .is_cpu()
            .then(|| mapped_storage(dtype, map, offset, bytes))
            .flatten();
        let storage = match mapped {
            Some(blocks) => QStorage::Cpu(blocks),
            None => QStorage::from_data(Cow::Borrowed(data), device, dtype)?,
        };
        QTensor::new(storage, info.shape.clone())
    }

    /// Text form of a token named by a metadata key such as
    /// `tokenizer.ggml.bos_token_id`.
    fn token_text(&self, id_key: &str) -> Option<String> {
        let id = self.content.metadata.get(id_key)?.to_u32().ok()? as usize;
        let tokens = self.content.metadata.get("tokenizer.ggml.tokens")?;
        tokens.to_vec().ok()?.get(id)?.to_string().ok().cloned()
    }

    pub fn bos_text(&self) -> Option<String> {
        self.token_text("tokenizer.ggml.bos_token_id")
    }

    pub fn eos_text(&self) -> Option<String> {
        self.token_text("tokenizer.ggml.eos_token_id")
    }

    /// The Jinja chat template embedded by the model's converter.
    pub fn chat_template(&self) -> Option<&str> {
        let value = self.content.metadata.get("tokenizer.chat_template")?;
        value.to_string().ok().map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::Tensor;

    #[test]
    fn mapped_and_streamed_tensors_are_identical() {
        let device = Device::Cpu;
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("tensors.gguf");
        let dtypes = [
            GgmlDType::Q3K,
            GgmlDType::Q4_0,
            GgmlDType::Q4K,
            GgmlDType::Q5K,
            GgmlDType::Q6K,
            GgmlDType::Q8_0,
            GgmlDType::F16,
            GgmlDType::F32,
        ];
        let tensors: Vec<(String, QTensor)> = dtypes
            .iter()
            .map(|&dtype| {
                let source = Tensor::randn(0f32, 1.0, (32, 512), &device).unwrap();
                (
                    format!("{dtype:?}"),
                    QTensor::quantize(&source, dtype).unwrap(),
                )
            })
            .collect();
        let named: Vec<(&str, &QTensor)> = tensors.iter().map(|(n, t)| (n.as_str(), t)).collect();
        gguf_file::write(&mut File::create(&path).unwrap(), &[], &named).unwrap();

        let mut mapped = GgufFile::open_with(&path, true).unwrap();
        let mut streamed = GgufFile::open_with(&path, false).unwrap();
        assert!(matches!(mapped.source, Source::Mapped(_)));
        let x = Tensor::randn(0f32, 1.0, (1, 5, 512), &device).unwrap();
        let ids = Tensor::new(&[3u32, 0, 31], &device).unwrap();
        let flat = |t: Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        for (name, original) in &tensors {
            let a = mapped.tensor(name, &device).unwrap();
            let b = streamed.tensor(name, &device).unwrap();
            assert_eq!(a.dtype(), original.dtype());
            assert_eq!(a.data().unwrap(), original.data().unwrap(), "{name}");
            assert_eq!(
                flat(a.embedding(&ids).unwrap()),
                flat(b.embedding(&ids).unwrap())
            );
            assert_eq!(
                flat(x.apply_op1_no_bwd(&a).unwrap()),
                flat(x.apply_op1_no_bwd(&b).unwrap()),
                "{name}"
            );
        }
        assert!(mapped.tensor("missing", &device).is_err());
    }
}
