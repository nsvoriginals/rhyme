use std::collections::HashMap;
use std::path::Path;

use crate::config::Config;
use crate::io_util::read_json;
use crate::{Error, Result};

/// Vocabulary loaded from `artifacts/vocab.json`.
#[derive(Debug, Clone)]
pub struct Vocabulary {
    tokens: Vec<String>,
    token_to_id: HashMap<String, usize>,
    pub pad_id: usize,
    pub cls_id: usize,
    pub sep_id: usize,
    pub unk_id: usize,
}

impl Vocabulary {
    pub fn load(path: &Path, config: &Config) -> Result<Self> {
        let tokens: Vec<String> = read_json(path)?;
        if tokens.len() != config.vocab_size {
            return Err(Error::Vocabulary(format!(
                "vocab.json has {} entries but config.json says vocab_size={}",
                tokens.len(),
                config.vocab_size
            )));
        }

        let mut token_to_id = HashMap::with_capacity(tokens.len());
        for (id, token) in tokens.iter().enumerate() {
            if token.is_empty() {
                return Err(Error::Vocabulary(format!(
                    "token at id {id} is empty"
                )));
            }
            if token_to_id.insert(token.clone(), id).is_some() {
                return Err(Error::Vocabulary(format!(
                    "duplicate token '{token}' in vocab.json"
                )));
            }
        }

        let expected = [
            (config.pad_id, "<PAD>"),
            (config.cls_id, "<CLS>"),
            (config.sep_id, "<SEP>"),
            (config.unk_id, "<UNK>"),
        ];
        for (id, name) in expected {
            match tokens.get(id) {
                Some(token) if token == name => {}
                Some(token) => {
                    return Err(Error::Vocabulary(format!(
                        "config says id {id} is '{name}', but vocab.json has '{token}'"
                    )));
                }
                None => {
                    return Err(Error::Vocabulary(format!(
                        "config special id {id} is outside vocab.json"
                    )));
                }
            }
        }

        Ok(Self {
            tokens,
            token_to_id,
            pad_id: config.pad_id,
            cls_id: config.cls_id,
            sep_id: config.sep_id,
            unk_id: config.unk_id,
        })
    }

    pub fn tokens(&self) -> &[String] {
        &self.tokens
    }

    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    pub fn id(&self, token: &str) -> usize {
        self.token_to_id
            .get(token)
            .copied()
            .unwrap_or(self.unk_id)
    }

    pub fn contains(&self, token: &str) -> bool {
        self.token_to_id.contains_key(token)
    }

    pub fn token(&self, id: usize) -> Option<&str> {
        self.tokens.get(id).map(String::as_str)
    }
}

/// How to shorten a query/candidate pair when it exceeds `max_len`.
///
/// The original training tokenizer source was not included with the artifacts.
/// `Suffix` is the default because rhyme evidence lives at the ends of the
/// phoneme strings; it keeps the last phones of both sides. `Prefix` is retained
/// for controlled comparisons.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TruncationStrategy {
    Suffix,
    Prefix,
}

impl Default for TruncationStrategy {
    fn default() -> Self {
        Self::Suffix
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct InputFeatures {
    pub input_ids: Vec<u32>,
    pub segment_ids: Vec<u8>,
    pub attention_mask: Vec<u8>,
    /// Number of non-padding tokens, including the three special tokens.
    pub length: usize,
    pub query_tokens_used: usize,
    pub candidate_tokens_used: usize,
    pub query_tokens_dropped: usize,
    pub candidate_tokens_dropped: usize,
}

#[derive(Debug, Clone)]
pub struct Tokenizer {
    vocab: Vocabulary,
    max_len: usize,
    truncation: TruncationStrategy,
}

impl Tokenizer {
    pub fn new(vocab: Vocabulary, max_len: usize, truncation: TruncationStrategy) -> Result<Self> {
        if max_len < 5 {
            return Err(Error::Vocabulary(
                "max_len must be at least 5 for [CLS] q [SEP] c [SEP]".into(),
            ));
        }
        Ok(Self {
            vocab,
            max_len,
            truncation,
        })
    }

    pub fn vocab(&self) -> &Vocabulary {
        &self.vocab
    }

    pub fn max_len(&self) -> usize {
        self.max_len
    }

    pub fn truncation(&self) -> TruncationStrategy {
        self.truncation
    }

    /// Build `[CLS] query [SEP] candidate [SEP]` plus padding.
    ///
    /// Segment ids follow the stated convention: query side (including CLS and
    /// the first SEP) is 0, candidate side (including the final SEP) is 1, and
    /// padding is 0.
    pub fn encode_pair(&self, query: &[String], candidate: &[String]) -> Result<InputFeatures> {
        let available = self.max_len - 3;
        let (q_used, c_used) = self.truncate_pair(query, candidate, available);

        let mut tokens: Vec<&str> = Vec::with_capacity(self.max_len);
        let mut segments: Vec<u8> = Vec::with_capacity(self.max_len);

        tokens.push(self.vocab.token(self.vocab.cls_id).unwrap_or("<CLS>"));
        segments.push(0);
        for token in &q_used {
            tokens.push(token);
            segments.push(0);
        }
        tokens.push(self.vocab.token(self.vocab.sep_id).unwrap_or("<SEP>"));
        segments.push(0);
        for token in &c_used {
            tokens.push(token);
            segments.push(1);
        }
        tokens.push(self.vocab.token(self.vocab.sep_id).unwrap_or("<SEP>"));
        segments.push(1);

        let length = tokens.len();
        if length > self.max_len {
            return Err(Error::Vocabulary(format!(
                "internal tokenizer error: encoded length {length} exceeds max_len {}",
                self.max_len
            )));
        }

        let mut input_ids = Vec::with_capacity(self.max_len);
        let mut segment_ids = Vec::with_capacity(self.max_len);
        let mut attention_mask = Vec::with_capacity(self.max_len);

        for (token, segment) in tokens.into_iter().zip(segments) {
            input_ids.push(self.vocab.id(token) as u32);
            segment_ids.push(segment);
            attention_mask.push(1);
        }

        while input_ids.len() < self.max_len {
            input_ids.push(self.vocab.pad_id as u32);
            segment_ids.push(0);
            attention_mask.push(0);
        }

        Ok(InputFeatures {
            input_ids,
            segment_ids,
            attention_mask,
            length,
            query_tokens_used: q_used.len(),
            candidate_tokens_used: c_used.len(),
            query_tokens_dropped: query.len() - q_used.len(),
            candidate_tokens_dropped: candidate.len() - c_used.len(),
        })
    }

    fn truncate_pair<'a>(
        &self,
        query: &'a [String],
        candidate: &'a [String],
        available: usize,
    ) -> (Vec<&'a str>, Vec<&'a str>) {
        if query.len() + candidate.len() <= available {
            return (
                query.iter().map(String::as_str).collect(),
                candidate.iter().map(String::as_str).collect(),
            );
        }

        // Allocate the budget evenly first, then give unused space to the side
        // that still has tokens. This avoids starving a short sequence.
        let mut q_keep = query.len().min(available / 2);
        let mut c_keep = candidate.len().min(available - q_keep);

        let mut remaining = available - q_keep - c_keep;
        if remaining > 0 {
            let add_q = (query.len() - q_keep).min(remaining);
            q_keep += add_q;
            remaining -= add_q;
            let add_c = (candidate.len() - c_keep).min(remaining);
            c_keep += add_c;
        }

        let q_used = match self.truncation {
            TruncationStrategy::Suffix => &query[query.len() - q_keep..],
            TruncationStrategy::Prefix => &query[..q_keep],
        };
        let c_used = match self.truncation {
            TruncationStrategy::Suffix => &candidate[candidate.len() - c_keep..],
            TruncationStrategy::Prefix => &candidate[..c_keep],
        };

        (
            q_used.iter().map(String::as_str).collect(),
            c_used.iter().map(String::as_str).collect(),
        )
    }

    /// Decode the non-padding ids back to tokens, for debugging and tests.
    pub fn decode(&self, features: &InputFeatures) -> Vec<String> {
        features
            .input_ids
            .iter()
            .zip(&features.attention_mask)
            .filter(|(_, mask)| **mask == 1)
            .map(|(id, _)| {
                self.vocab
                    .token(*id as usize)
                    .unwrap_or("<UNK>")
                    .to_string()
            })
            .collect()
    }
}
