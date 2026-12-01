//! Reading a GGUF file (version 2 or 3): the header, the metadata, and the table of tensors.
//!
//! The reader never trusts a length it reads: a string, an array, or a tensor that claims more bytes than the file
//! has is an error, not an allocation, so a damaged or hostile file cannot exhaust memory.

use std::collections::BTreeMap;
use std::fmt;

use crate::quant;

/// A metadata value. GGUF's type numbers are given beside each variant.
#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),          // 0
    I8(i8),          // 1
    U16(u16),        // 2
    I16(i16),        // 3
    U32(u32),        // 4
    I32(i32),        // 5
    F32(f32),        // 6
    Bool(bool),      // 7
    Str(String),     // 8
    Array(Vec<Value>), // 9
    U64(u64),        // 10
    I64(i64),        // 11
    F64(f64),        // 12
}

impl Value {
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::U16(v) => Some(v as u64),
            Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v),
            Value::I8(v) if v >= 0 => Some(v as u64),
            Value::I16(v) if v >= 0 => Some(v as u64),
            Value::I32(v) if v >= 0 => Some(v as u64),
            Value::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Value::I8(v) => Some(v as i64),
            Value::I16(v) => Some(v as i64),
            Value::I32(v) => Some(v as i64),
            Value::I64(v) => Some(v),
            _ => self.as_u64().and_then(|v| i64::try_from(v).ok()),
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => self.as_i64().map(|v| v as f64),
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// One tensor's entry in the table. `dims[0]` is the fastest-changing dimension (a row's length).
#[derive(Debug, Clone, PartialEq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub kind: u32,
    /// Bytes from the start of the data section.
    pub offset: u64,
}

impl TensorInfo {
    pub fn elements(&self) -> u64 {
        self.dims.iter().product()
    }
    pub fn byte_len(&self) -> Result<usize, GgufError> {
        let (block, bytes) = quant::block_info(self.kind).ok_or(GgufError::UnsupportedType(self.kind))?;
        let n = self.elements() as usize;
        if self.dims.first().is_none_or(|&d| d as usize % block != 0) {
            return Err(GgufError::Shape(self.name.clone()));
        }
        Ok(n / block * bytes)
    }
}

#[derive(Debug, Clone)]
pub struct Gguf {
    pub version: u32,
    pub metadata: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    /// Where the data section starts, in bytes from the start of the file.
    pub data_start: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub enum GgufError {
    NotGguf,
    Version(u32),
    Truncated(&'static str),
    BadValueType(u32),
    BadUtf8,
    UnsupportedType(u32),
    Shape(String),
    Missing(String),
    Unsupported(String),
}

impl fmt::Display for GgufError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GgufError::NotGguf => write!(f, "this is not a GGUF file"),
            GgufError::Version(v) => write!(f, "GGUF version {v} is not supported (2 and 3 are)"),
            GgufError::Truncated(what) => write!(f, "the file ends inside {what}"),
            GgufError::BadValueType(t) => write!(f, "unknown metadata type {t}"),
            GgufError::BadUtf8 => write!(f, "a string in the file is not UTF-8"),
            GgufError::UnsupportedType(t) => write!(f, "tensor type {t} ({}) is not supported", quant::kind_name(*t)),
            GgufError::Shape(name) => write!(f, "tensor {name} has a shape this reader cannot use"),
            GgufError::Missing(key) => write!(f, "the file has no {key}"),
            GgufError::Unsupported(what) => write!(f, "{what} is not supported"),
        }
    }
}

impl std::error::Error for GgufError {}

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize, what: &'static str) -> Result<&'a [u8], GgufError> {
        let end = self.at.checked_add(n).ok_or(GgufError::Truncated(what))?;
        let s = self.b.get(self.at..end).ok_or(GgufError::Truncated(what))?;
        self.at = end;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self, what: &'static str) -> Result<[u8; N], GgufError> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.take(N, what)?);
        Ok(a)
    }
    fn u32(&mut self, what: &'static str) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.arr(what)?))
    }
    fn u64(&mut self, what: &'static str) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.arr(what)?))
    }
    fn remaining(&self) -> usize {
        self.b.len() - self.at
    }
    fn len(&mut self, what: &'static str, min_item: usize) -> Result<usize, GgufError> {
        let n = self.u64(what)?;
        // Each item needs at least min_item bytes, so a count beyond what is left is a lie.
        if n > (self.remaining() / min_item.max(1)) as u64 {
            return Err(GgufError::Truncated(what));
        }
        Ok(n as usize)
    }
    fn string(&mut self, what: &'static str) -> Result<String, GgufError> {
        let n = self.len(what, 1)?;
        let s = self.take(n, what)?;
        String::from_utf8(s.to_vec()).map_err(|_| GgufError::BadUtf8)
    }
    fn value(&mut self, ty: u32, depth: u8) -> Result<Value, GgufError> {
        const W: &str = "a metadata value";
        Ok(match ty {
            0 => Value::U8(self.arr::<1>(W)?[0]),
            1 => Value::I8(self.arr::<1>(W)?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.arr(W)?)),
            3 => Value::I16(i16::from_le_bytes(self.arr(W)?)),
            4 => Value::U32(u32::from_le_bytes(self.arr(W)?)),
            5 => Value::I32(i32::from_le_bytes(self.arr(W)?)),
            6 => Value::F32(f32::from_le_bytes(self.arr(W)?)),
            7 => Value::Bool(self.arr::<1>(W)?[0] != 0),
            8 => Value::Str(self.string(W)?),
            9 => {
                if depth > 2 {
                    return Err(GgufError::Unsupported("arrays nested more than two deep".into()));
                }
                let inner = self.u32(W)?;
                let min = match inner {
                    0 | 1 | 7 => 1,
                    2 | 3 => 2,
                    4..=6 => 4,
                    8..=12 => 8,
                    t => return Err(GgufError::BadValueType(t)),
                };
                let n = self.len(W, min)?;
                let mut v = Vec::with_capacity(n);
                for _ in 0..n {
                    v.push(self.value(inner, depth + 1)?);
                }
                Value::Array(v)
            }
            10 => Value::U64(self.u64(W)?),
            11 => Value::I64(i64::from_le_bytes(self.arr(W)?)),
            12 => Value::F64(f64::from_le_bytes(self.arr(W)?)),
            t => return Err(GgufError::BadValueType(t)),
        })
    }
}

/// Reads the header, metadata, and tensor table. The tensors' bytes stay in `bytes`; see [`Gguf::tensor_bytes`].
pub fn parse(bytes: &[u8]) -> Result<Gguf, GgufError> {
    let mut r = Reader { b: bytes, at: 0 };
    if r.take(4, "the header").map_err(|_| GgufError::NotGguf)? != b"GGUF" {
        return Err(GgufError::NotGguf);
    }
    let version = r.u32("the header")?;
    if version != 2 && version != 3 {
        return Err(GgufError::Version(version));
    }
    let tensor_count = r.len("the tensor count", 24)?;
    let kv_count = r.len("the metadata count", 12)?;
    let mut metadata = BTreeMap::new();
    for _ in 0..kv_count {
        let key = r.string("a metadata key")?;
        let ty = r.u32("a metadata type")?;
        let v = r.value(ty, 0)?;
        metadata.insert(key, v);
    }
    let mut tensors = Vec::with_capacity(tensor_count);
    for _ in 0..tensor_count {
        let name = r.string("a tensor name")?;
        let nd = r.u32("a tensor's dimensions")? as usize;
        if nd == 0 || nd > 4 {
            return Err(GgufError::Shape(name));
        }
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(r.u64("a tensor's dimensions")?);
        }
        let kind = r.u32("a tensor's type")?;
        let offset = r.u64("a tensor's offset")?;
        tensors.push(TensorInfo { name, dims, kind, offset });
    }
    let alignment = metadata.get("general.alignment").and_then(Value::as_u64).unwrap_or(32);
    if alignment == 0 || !alignment.is_power_of_two() {
        return Err(GgufError::Unsupported(format!("alignment {alignment}")));
    }
    let a = alignment as usize;
    let data_start = r.at.div_ceil(a) * a;
    let g = Gguf { version, metadata, tensors, alignment, data_start };
    for t in &g.tensors {
        g.tensor_bytes(bytes, &t.name)?;
    }
    Ok(g)
}

impl Gguf {
    pub fn get(&self, key: &str) -> Option<&Value> {
        self.metadata.get(key)
    }
    pub fn architecture(&self) -> Option<&str> {
        self.get("general.architecture").and_then(Value::as_str)
    }
    /// A key under the architecture's prefix, such as `llama.block_count`.
    pub fn arch_key(&self, suffix: &str) -> Option<&Value> {
        self.architecture().and_then(|a| self.get(&format!("{a}.{suffix}")))
    }
    pub fn require_u64(&self, suffix: &str) -> Result<u64, GgufError> {
        self.arch_key(suffix).and_then(Value::as_u64).ok_or_else(|| GgufError::Missing(suffix.to_string()))
    }
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }
    /// The bytes of one tensor, checked to lie inside the file.
    pub fn tensor_bytes<'b>(&self, file: &'b [u8], name: &str) -> Result<&'b [u8], GgufError> {
        let t = self.tensor(name).ok_or_else(|| GgufError::Missing(format!("tensor {name}")))?;
        let start = (self.data_start as u64).checked_add(t.offset).ok_or(GgufError::Truncated("a tensor"))? as usize;
        let end = start.checked_add(t.byte_len()?).ok_or(GgufError::Truncated("a tensor"))?;
        file.get(start..end).ok_or(GgufError::Truncated("a tensor"))
    }
}
