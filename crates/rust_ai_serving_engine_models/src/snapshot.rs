//! Prompt snapshots: the evaluated state of a prompt prefix on disk.
//!
//! A long shared prefix (a system prompt, a manual) is evaluated once and
//! written out; any later process that gets a prompt starting with it reads
//! the state back instead of evaluating those tokens again.
//!
//! File layout, little-endian: magic, format version, weights SHA-256,
//! shape, token ids, keys and values, and the SHA-256 of all of that.

use std::{
    collections::HashMap,
    fs::{self, File},
    io::{self, BufReader, BufWriter, Read, Write},
    path::{Path, PathBuf},
    sync::{Mutex, PoisonError},
    time::SystemTime,
};

use rust_ai_serving_engine_core::{EngineError, Result};
use sha2::{Digest, Sha256};

use crate::{
    kv::{KvDtype, KvStore},
    qwen3_model::{KvShape, SequenceState, common_prefix},
};

const MAGIC: &[u8; 8] = b"RASEKV\0\0";
/// Bump when the layout or the math that produces keys and values changes.
const VERSION: u32 = 1;
const EXTENSION: &str = "kv";
const IO_BUFFER: usize = 1 << 20;

/// A stored snapshot.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotInfo {
    pub path: PathBuf,
    pub tokens: usize,
    pub bytes: u64,
}

struct Hashing<T> {
    inner: T,
    hasher: Sha256,
}

impl<T> Hashing<T> {
    fn new(inner: T) -> Self {
        Self {
            inner,
            hasher: Sha256::new(),
        }
    }
}

impl<T: Write> Hashing<T> {
    fn put(&mut self, bytes: &[u8]) -> io::Result<()> {
        self.hasher.update(bytes);
        self.inner.write_all(bytes)
    }
}

impl<T: Read> Hashing<T> {
    fn take(&mut self, bytes: &mut [u8]) -> io::Result<()> {
        self.inner.read_exact(bytes)?;
        self.hasher.update(bytes);
        Ok(())
    }

    fn take_u32(&mut self) -> io::Result<u32> {
        let mut bytes = [0u8; 4];
        self.take(&mut bytes)?;
        Ok(u32::from_le_bytes(bytes))
    }
}

fn invalid(message: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message)
}

/// Snapshots of one model, kept in one folder.
pub struct SnapshotStore {
    folder: PathBuf,
    weights_sha256: String,
    shape: KvShape,
    /// Token ids by file, so matching a prompt does not reread headers.
    index: Mutex<HashMap<PathBuf, (SystemTime, Vec<u32>)>>,
}

impl SnapshotStore {
    pub fn new(folder: PathBuf, weights_sha256: String, shape: KvShape) -> Self {
        Self {
            folder,
            weights_sha256,
            shape,
            index: Mutex::new(HashMap::new()),
        }
    }

    fn header(&self) -> Vec<u8> {
        let mut header = Vec::new();
        header.extend_from_slice(MAGIC);
        header.extend_from_slice(&VERSION.to_le_bytes());
        header.extend_from_slice(&Sha256::digest(self.weights_sha256.as_bytes()));
        for value in [
            self.shape.layers,
            self.shape.query_heads,
            self.shape.kv_heads,
            self.shape.head_dim,
            self.shape.dtype.size(),
        ] {
            header.extend_from_slice(&(value as u32).to_le_bytes());
        }
        header
    }

    /// Writes `state` under `name`, replacing an older snapshot of that name.
    pub fn save(&self, name: &str, state: &SequenceState) -> Result<SnapshotInfo> {
        if name.is_empty()
            || !name
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        {
            return Err(EngineError::InvalidGenerationConfig(format!(
                "snapshot name must contain only ASCII letters, digits, hyphens, or underscores: {name}"
            )));
        }
        let layers = state.host_layers().ok_or_else(|| {
            EngineError::InvalidGenerationConfig(
                "prompt snapshots are only supported on the CPU device".to_owned(),
            )
        })?;
        fs::create_dir_all(&self.folder)?;
        let path = self.folder.join(format!("{name}.{EXTENSION}"));
        let temporary = self
            .folder
            .join(format!("{name}.{}.tmp", std::process::id()));
        let written = self.write(&temporary, state.tokens(), &layers);
        if let Err(error) = written.and_then(|()| fs::rename(&temporary, &path)) {
            let _ = fs::remove_file(&temporary);
            return Err(error.into());
        }
        Ok(SnapshotInfo {
            bytes: fs::metadata(&path)?.len(),
            tokens: state.tokens().len(),
            path,
        })
    }

    fn write(&self, path: &Path, tokens: &[u32], layers: &[&KvStore]) -> io::Result<()> {
        let mut out = Hashing::new(BufWriter::with_capacity(IO_BUFFER, File::create(path)?));
        out.put(&self.header())?;
        out.put(&(tokens.len() as u32).to_le_bytes())?;
        for token in tokens {
            out.put(&token.to_le_bytes())?;
        }
        for layer in layers {
            layer.write_to(|bytes| out.put(bytes))?;
        }
        let digest = out.hasher.finalize();
        out.inner.write_all(&digest)?;
        out.inner.into_inner()?.sync_all()
    }

    /// Reads header and token ids; an error means "not ours or damaged".
    fn read_tokens(&self, input: &mut Hashing<impl Read>, file_len: u64) -> io::Result<Vec<u32>> {
        let expected = self.header();
        let mut header = vec![0u8; expected.len()];
        input.take(&mut header)?;
        if header != expected {
            return Err(invalid("snapshot of another model, shape or version"));
        }
        let count = input.take_u32()? as usize;
        let per_token = 4 + 2
            * self.shape.layers
            * self.shape.kv_heads
            * self.shape.head_dim
            * self.shape.dtype.size();
        let expected_len = header.len() as u64 + 4 + count as u64 * per_token as u64 + 32;
        if file_len != expected_len {
            return Err(invalid("snapshot has the wrong length"));
        }
        (0..count).map(|_| input.take_u32()).collect()
    }

    fn open(path: &Path) -> io::Result<(Hashing<BufReader<File>>, u64)> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok((Hashing::new(BufReader::with_capacity(IO_BUFFER, file)), len))
    }

    fn load(&self, path: &Path) -> io::Result<SequenceState> {
        let (mut input, len) = Self::open(path)?;
        let tokens = self.read_tokens(&mut input, len)?;
        let shape = (self.shape.kv_heads, self.shape.head_dim, tokens.len());
        let dtype: KvDtype = self.shape.dtype;
        let layers = (0..self.shape.layers)
            .map(|_| KvStore::read_from(dtype, shape, |bytes| input.take(bytes)))
            .collect::<io::Result<Vec<_>>>()?;
        let mut digest = [0u8; 32];
        input.inner.read_exact(&mut digest)?;
        if input.hasher.finalize().as_slice() != digest {
            return Err(invalid("snapshot checksum mismatch"));
        }
        Ok(SequenceState::from_host_layers(tokens, layers))
    }

    /// Loads the snapshot sharing the longest prefix with `prompt`, provided
    /// that is more than `better_than` tokens. Unreadable files are skipped:
    /// a snapshot is only a shortcut, the prompt can always be evaluated.
    pub fn best_match(&self, prompt: &[u32], better_than: usize) -> Option<SequenceState> {
        let mut candidates: Vec<(usize, PathBuf)> = Vec::new();
        {
            let mut index = self.index.lock().unwrap_or_else(PoisonError::into_inner);
            for entry in fs::read_dir(&self.folder).ok()?.flatten() {
                let path = entry.path();
                if path
                    .extension()
                    .is_none_or(|extension| extension != EXTENSION)
                {
                    continue;
                }
                let Some(modified) = entry.metadata().and_then(|meta| meta.modified()).ok() else {
                    continue;
                };
                if index.get(&path).is_none_or(|(stamp, _)| *stamp != modified) {
                    let tokens = Self::open(&path)
                        .and_then(|(mut input, len)| self.read_tokens(&mut input, len))
                        .unwrap_or_default();
                    index.insert(path.clone(), (modified, tokens));
                }
                let shared = common_prefix(&index[&path].1, prompt);
                if shared > better_than {
                    candidates.push((shared, path));
                }
            }
        }
        candidates.sort_by_key(|(shared, _)| std::cmp::Reverse(*shared));
        candidates
            .into_iter()
            .find_map(|(_, path)| self.load(&path).ok())
    }
}
