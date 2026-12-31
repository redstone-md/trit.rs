//! GGUF metadata values and the little-endian header cursor.

use crate::storage::MappedFile;
use crate::{bail, Result, TritError};

/// Deepest nesting of metadata arrays accepted. Real files store arrays of
/// scalars or strings; without a limit, every 12 header bytes of a crafted
/// array of arrays cost one level of recursion until the stack overflows.
const MAX_ARRAY_DEPTH: usize = 4;

#[derive(Debug, Clone)]
pub(super) enum MetaValue {
    U64(u64),
    I64(i64),
    F64(f64),
    Bool(bool),
    Str(String),
    Array(Vec<MetaValue>),
}

impl MetaValue {
    pub(super) fn as_u64(&self) -> Option<u64> {
        match self {
            Self::U64(x) => Some(*x),
            Self::I64(x) if *x >= 0 => Some(*x as u64),
            Self::Array(a) => a.first().and_then(Self::as_u64),
            _ => None,
        }
    }

    /// A flag, stored as such or as a number.
    pub(super) fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            Self::U64(x) => Some(*x != 0),
            _ => None,
        }
    }

    pub(super) fn as_f64(&self) -> Option<f64> {
        match self {
            Self::U64(x) => Some(*x as f64),
            Self::I64(x) => Some(*x as f64),
            Self::F64(x) => Some(*x),
            Self::Array(a) => a.first().and_then(Self::as_f64),
            _ => None,
        }
    }

    pub(super) fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
}

/// Reads the header of a GGUF file; its errors name the file.
pub(super) struct Cursor<'a> {
    file: &'a MappedFile,
    pub(super) pos: usize,
}

impl<'a> Cursor<'a> {
    pub(super) fn new(file: &'a MappedFile) -> Self {
        Self { file, pos: 0 }
    }

    fn error(&self, msg: impl std::fmt::Display) -> TritError {
        self.file.error(msg)
    }

    pub(super) fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.pos.checked_add(n).ok_or_else(|| self.error("GGUF offset overflow"))?;
        let out = self.file.bytes().get(self.pos..end).ok_or_else(|| self.error("truncated GGUF file"))?;
        self.pos = end;
        Ok(out)
    }

    pub(super) fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub(super) fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.take(2)?.try_into().expect("2 bytes")))
    }

    pub(super) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().expect("4 bytes")))
    }

    pub(super) fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().expect("8 bytes")))
    }

    pub(super) fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    pub(super) fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    pub(super) fn string(&mut self) -> Result<String> {
        let len = self.u64()? as usize;
        let bytes = self.take(len)?;
        String::from_utf8(bytes.to_vec()).map_err(|e| self.error(format!("invalid UTF-8 string in GGUF: {e}")))
    }

    pub(super) fn value(&mut self, ty: u32) -> Result<MetaValue> {
        self.value_at(ty, 0)
    }

    /// A value of type `ty` inside `depth` enclosing arrays.
    fn value_at(&mut self, ty: u32, depth: usize) -> Result<MetaValue> {
        Ok(match ty {
            0 => MetaValue::U64(self.u8()? as u64),
            1 => MetaValue::I64(self.u8()? as i8 as i64),
            2 => MetaValue::U64(self.u16()? as u64),
            3 => MetaValue::I64(self.u16()? as i16 as i64),
            4 => MetaValue::U64(self.u32()? as u64),
            5 => MetaValue::I64(self.u32()? as i32 as i64),
            6 => MetaValue::F64(self.f32()? as f64),
            7 => MetaValue::Bool(self.u8()? != 0),
            8 => MetaValue::Str(self.string()?),
            9 => {
                if depth >= MAX_ARRAY_DEPTH {
                    bail!(Format, "GGUF metadata arrays nested deeper than {MAX_ARRAY_DEPTH} levels");
                }
                let item_ty = self.u32()?;
                let len = self.u64()? as usize;
                let mut items = Vec::with_capacity(len.min(1024));
                for _ in 0..len {
                    items.push(self.value_at(item_ty, depth + 1)?);
                }
                MetaValue::Array(items)
            }
            10 => MetaValue::U64(self.u64()?),
            11 => MetaValue::I64(self.u64()? as i64),
            12 => MetaValue::F64(self.f64()?),
            other => return Err(self.error(format!("unsupported GGUF metadata type {other}"))),
        })
    }
}
