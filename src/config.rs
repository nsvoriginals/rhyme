use serde::{Deserialize, Serialize};
use std::path::Path;

use crate::io_util::read_json;
use crate::{Error, Result};

/// Values read from `artifacts/config.json`.
///
/// `config.json` is treated as the authoritative source for architecture
/// dimensions.  It does not record `norm_first`, the LayerNorm epsilon, or the
/// classifier's hidden activation; those are runtime assumptions documented in
/// `RuntimeOptions` and `README.md`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Config {
    pub architecture: String,
    pub d_model: usize,
    pub n_heads: usize,
    pub num_layers: usize,
    pub d_ff: usize,
    pub num_classes: usize,
    pub dropout: f32,
    pub max_len: usize,
    pub vocab_size: usize,
    pub pad_id: usize,
    pub cls_id: usize,
    pub sep_id: usize,
    pub unk_id: usize,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub best_val_accuracy: f64,
}

impl Config {
    pub fn load(path: &Path) -> Result<Self> {
        let config: Config = read_json(path)?;
        config.validate()?;
        Ok(config)
    }

    pub fn validate(&self) -> Result<()> {
        if self.architecture != "RhymeTransformer" {
            return Err(Error::Config(format!(
                "expected architecture 'RhymeTransformer', found '{}'",
                self.architecture
            )));
        }
        if self.d_model == 0 {
            return Err(Error::Config("d_model must be > 0".into()));
        }
        if self.n_heads == 0 {
            return Err(Error::Config("n_heads must be > 0".into()));
        }
        if self.d_model % self.n_heads != 0 {
            return Err(Error::Config(format!(
                "d_model ({}) must be divisible by n_heads ({})",
                self.d_model, self.n_heads
            )));
        }
        if self.num_layers == 0 {
            return Err(Error::Config("num_layers must be > 0".into()));
        }
        if self.d_ff == 0 {
            return Err(Error::Config("d_ff must be > 0".into()));
        }
        if self.num_classes == 0 {
            return Err(Error::Config("num_classes must be > 0".into()));
        }
        if self.max_len < 5 {
            return Err(Error::Config(
                "max_len must be at least 5 for [CLS] q [SEP] c [SEP]".into(),
            ));
        }
        if self.vocab_size < 4 {
            return Err(Error::Config("vocab_size must be at least 4".into()));
        }
        if !(0.0..1.0).contains(&self.dropout) {
            return Err(Error::Config(format!(
                "dropout must be in [0, 1), found {}",
                self.dropout
            )));
        }
        if !self.best_val_accuracy.is_finite()
            || self.best_val_accuracy < 0.0
            || self.best_val_accuracy > 1.0
        {
            return Err(Error::Config(format!(
                "best_val_accuracy must be in [0, 1], found {}",
                self.best_val_accuracy
            )));
        }

        let specials = [self.pad_id, self.cls_id, self.sep_id, self.unk_id];
        for (i, a) in specials.iter().enumerate() {
            if *a >= self.vocab_size {
                return Err(Error::Config(format!(
                    "special token id {a} is outside vocab_size {}",
                    self.vocab_size
                )));
            }
            for b in specials.iter().skip(i + 1) {
                if a == b {
                    return Err(Error::Config(format!(
                        "special token ids must be distinct, found duplicate {a}"
                    )));
                }
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClassifierActivation {
    Gelu,
    Relu,
    Tanh,
    Identity,
}

/// Assumptions not encoded in the checkpoint metadata.
#[derive(Debug, Clone, Copy)]
pub struct RuntimeOptions {
    /// PyTorch `TransformerEncoderLayer(norm_first=True)`.
    pub norm_first: bool,
    /// PyTorch `nn.LayerNorm` default epsilon.
    pub layernorm_eps: f32,
    /// Activation between `classifier.0` and `classifier.3`.
    pub classifier_activation: ClassifierActivation,
}

impl Default for RuntimeOptions {
    fn default() -> Self {
        Self {
            norm_first: true,
            layernorm_eps: 1e-5,
            classifier_activation: ClassifierActivation::Gelu,
        }
    }
}
