//! Error type shared by the whole crate.

use std::fmt;
use std::path::Path;

use crate::memory::format_bytes;

/// Every fallible operation in the crate returns this error.
#[derive(Debug)]
pub enum TritError {
    /// A packed ternary byte holds an invalid code (bit rot or corruption).
    InvalidPackedWeight { byte_index: usize, byte_value: u8 },
    /// A file does not follow the expected binary/JSON layout.
    Format(String),
    /// Tensor shapes are incompatible for the requested operation.
    Shape(String),
    /// A named tensor was expected but not found.
    MissingTensor(String),
    /// Invalid user-facing configuration.
    Config(String),
    /// Whoever asked for the work no longer wants it (see
    /// [`Generator::set_prefill_hook`](crate::inference::Generator::set_prefill_hook)).
    Cancelled,
    /// A memory pre-flight check failed.
    OutOfMemory { requested: u64, available: u64, what: String },
    /// Underlying I/O failure.
    Io(std::io::Error),
    /// JSON (de)serialisation failure.
    Json(serde_json::Error),
}

impl TritError {
    pub fn format(msg: impl Into<String>) -> Self {
        Self::Format(msg.into())
    }

    /// Format error about a specific file.
    pub fn format_at(path: &Path, msg: impl fmt::Display) -> Self {
        Self::Format(format!("{}: {msg}", path.display()))
    }

    /// I/O error about a specific file, naming it (its kind is kept).
    pub fn io_at(path: &Path, e: std::io::Error) -> Self {
        Self::Io(std::io::Error::new(e.kind(), format!("{}: {e}", path.display())))
    }

    /// This error, raised while reading `path`, with the path in front of its
    /// message. Invalid JSON becomes a format error; the kind of the other
    /// errors is kept (those without a message are returned unchanged).
    pub fn at(self, path: &Path) -> Self {
        let p = path.display();
        match self {
            Self::Io(e) => Self::io_at(path, e),
            Self::Json(e) => Self::Format(format!("{p}: {e}")),
            Self::Format(m) => Self::Format(format!("{p}: {m}")),
            Self::Config(m) => Self::Config(format!("{p}: {m}")),
            Self::Shape(m) => Self::Shape(format!("{p}: {m}")),
            other => other,
        }
    }

    pub fn shape(msg: impl Into<String>) -> Self {
        Self::Shape(msg.into())
    }

    pub fn config(msg: impl Into<String>) -> Self {
        Self::Config(msg.into())
    }
}

impl fmt::Display for TritError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPackedWeight { byte_index, byte_value } => {
                write!(f, "invalid packed ternary weight at byte {byte_index}: 0x{byte_value:02X}")
            }
            Self::Format(m) => write!(f, "format error: {m}"),
            Self::Shape(m) => write!(f, "shape error: {m}"),
            Self::MissingTensor(n) => write!(f, "missing tensor '{n}'"),
            Self::Config(m) => write!(f, "configuration error: {m}"),
            Self::Cancelled => write!(f, "cancelled"),
            Self::OutOfMemory { requested, available, what } => {
                write!(f, "not enough memory for {what}: need {}, available {}", format_bytes(*requested), format_bytes(*available))
            }
            Self::Io(e) => write!(f, "io error: {e}"),
            Self::Json(e) => write!(f, "json error: {e}"),
        }
    }
}

impl std::error::Error for TritError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Json(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for TritError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

impl From<serde_json::Error> for TritError {
    fn from(e: serde_json::Error) -> Self {
        Self::Json(e)
    }
}

pub type Result<T> = std::result::Result<T, TritError>;

/// Early-return with a [`TritError`] built from a format string.
#[macro_export]
macro_rules! bail {
    ($kind:ident, $($arg:tt)*) => {
        return Err($crate::TritError::$kind(format!($($arg)*)))
    };
}
