use std::fmt;
use std::path::PathBuf;

#[derive(Debug)]
pub enum Error {
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Json {
        path: PathBuf,
        source: serde_json::Error,
    },
    SafeTensors(String),
    Config(String),
    Tensor(String),
    Vocabulary(String),
    Lexicon(String),
    Model(String),
    InvalidInput(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io { path, source } => {
                write!(f, "failed to read '{}': {source}", path.display())
            }
            Error::Json { path, source } => {
                write!(f, "invalid JSON in '{}': {source}", path.display())
            }
            Error::SafeTensors(msg) => write!(f, "safetensors error: {msg}"),
            Error::Config(msg) => write!(f, "configuration error: {msg}"),
            Error::Tensor(msg) => write!(f, "tensor error: {msg}"),
            Error::Vocabulary(msg) => write!(f, "vocabulary error: {msg}"),
            Error::Lexicon(msg) => write!(f, "lexicon error: {msg}"),
            Error::Model(msg) => write!(f, "model error: {msg}"),
            Error::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io { source, .. } => Some(source),
            Error::Json { source, .. } => Some(source),
            _ => None,
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;
