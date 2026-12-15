//! Public, allocation-free error categories for the streaming codec.
use std::{fmt, io};

#[derive(Debug)]
pub enum GdeltaError {
    Io(io::Error),
    Format(&'static str),
    Integrity(&'static str),
    Limit(&'static str),
    Zstd(&'static str),
    Alias,
    InvalidArg(&'static str),
}

impl fmt::Display for GdeltaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "file I/O: {e}"),
            Self::Format(why) => write!(f, "invalid patch: {why}"),
            Self::Integrity(why) => write!(f, "integrity failure: {why}"),
            Self::Limit(why) => write!(f, "resource limit: {why}"),
            Self::Zstd(why) => write!(f, "Zstandard: {why}"),
            Self::Alias => f.write_str("output aliases an input file"),
            Self::InvalidArg(why) => write!(f, "invalid argument: {why}"),
        }
    }
}

impl std::error::Error for GdeltaError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<io::Error> for GdeltaError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

pub type Result<T> = std::result::Result<T, GdeltaError>;
