use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::config::{Config, RuntimeOptions};
use crate::model::{Model, ModelOutput};
use crate::phonetics::Lexicon;
use crate::retrieval::{Candidate, RetrievalConfig, RhymeIndex};
use crate::tokenizer::{InputFeatures, Tokenizer, TruncationStrategy, Vocabulary};
use crate::weights::WeightsReport;
use crate::{Error, Result};

#[derive(Debug, Clone, Serialize)]
pub struct LoadReport {
    pub config_ms: f64,
    pub vocab_ms: f64,
    pub lexicon_ms: f64,
    pub weights_ms: f64,
    pub index_ms: f64,
    pub total_ms: f64,
    pub parameter_count: usize,
    pub weight_bytes: usize,
    pub vocab_size: usize,
    pub lexicon_words: usize,
    pub lexicon_pronunciations: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ClassProbabilities {
    pub non_rhyme: f32,
    pub near_rhyme: f32,
    pub perfect_rhyme: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct PredictionResult {
    pub word: String,
    pub category: String,
    pub score: f32,
    pub probabilities: ClassProbabilities,
    pub phonetic_score: f32,
    pub perfect: bool,
    pub query_pronunciation: String,
    pub candidate_pronunciation: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct DebugInfo {
    pub query_pronunciations: Vec<String>,
    pub candidate_count: usize,
    pub retrieval_ms: f64,
    pub model_forward_ms: f64,
    pub total_ms: f64,
    pub truncation: String,
    pub norm_first: bool,
    pub layernorm_eps: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct PredictionResponse {
    pub query: String,
    pub results: Vec<PredictionResult>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub debug: Option<DebugInfo>,
}

pub struct Engine {
    pub artifact_dir: PathBuf,
    pub config: Config,
    pub vocab: Vocabulary,
    pub lexicon: Lexicon,
    pub tokenizer: Tokenizer,
    pub index: RhymeIndex,
    pub model: Model,
    pub retrieval: RetrievalConfig,
    pub report: LoadReport,
}

impl Engine {
    pub fn load(
        artifact_dir: &Path,
        options: RuntimeOptions,
        truncation: TruncationStrategy,
        retrieval: RetrievalConfig,
    ) -> Result<Self> {
        let total_start = Instant::now();

        let t = Instant::now();
        let config_path = artifact_dir.join("config.json");
        let config = Config::load(&config_path)?;
        let config_ms = elapsed_ms(t);

        let t = Instant::now();
        let vocab_path = artifact_dir.join("vocab.json");
        let vocab = Vocabulary::load(&vocab_path, &config)?;
        let vocab_ms = elapsed_ms(t);

        let t = Instant::now();
        let lexicon_path = artifact_dir.join("cmudict.json");
        let lexicon = Lexicon::load(&lexicon_path)?;
        lexicon.validate_against_vocab(&vocab)?;
        let lexicon_ms = elapsed_ms(t);

        let tokenizer = Tokenizer::new(vocab.clone(), config.max_len, truncation)?;

        let t = Instant::now();
        let weights_path = artifact_dir.join("model.safetensors");
        let model = Model::load(&weights_path, config.clone(), options)?;
        let weights_ms = elapsed_ms(t);

        let t = Instant::now();
        let index = RhymeIndex::build(&lexicon);
        let index_ms = elapsed_ms(t);

        let total_ms = elapsed_ms(total_start);
        let report = LoadReport {
            config_ms,
            vocab_ms,
            lexicon_ms,
            weights_ms,
            index_ms,
            total_ms,
            parameter_count: model.weights.parameter_count(),
            weight_bytes: model.weights.weight_bytes(),
            vocab_size: vocab.len(),
            lexicon_words: lexicon.len(),
            lexicon_pronunciations: lexicon.pronunciation_count(),
        };

        Ok(Self {
            artifact_dir: artifact_dir.to_path_buf(),
            config,
            vocab,
            lexicon,
            tokenizer,
            index,
            model,
            retrieval,
            report,
        })
    }

    pub fn weights_report(&self) -> Result<WeightsReport> {
        crate::weights::inspect_safetensors(
            &self.artifact_dir.join("model.safetensors"),
            &self.config,
        )
    }

    /// Tokenize the first pronunciation of each word. Useful for CLI/debugging.
    pub fn tokenize_words(&self, query: &str, candidate: &str) -> Result<InputFeatures> {
        let q = self.lexicon.lookup(query)?;
        let c = self.lexicon.lookup(candidate)?;
        let q_phones = &q.pronunciations[0].phones;
        let c_phones = &c.pronunciations[0].phones;
        self.tokenizer.encode_pair(q_phones, c_phones)
    }

    pub fn predict_rhymes(
        &self,
        word: &str,
        top_k: usize,
        include_debug: bool,
    ) -> Result<PredictionResponse> {
        if top_k == 0 {
            return Err(Error::InvalidInput("top_k must be greater than zero".into()));
        }
        if top_k > 1_000 {
            return Err(Error::InvalidInput(
                "top_k is capped at 1000 to keep responses bounded".into(),
            ));
        }

        let total_start = Instant::now();
        let retrieval_start = Instant::now();
        let retrieval_config = RetrievalConfig {
            max_candidates: (top_k.saturating_mul(20)).clamp(100, 500),
            ..self.retrieval
        };
        let retrieved = self
            .index
            .retrieve(&self.lexicon, word, &retrieval_config)?;
        let retrieval_ms = elapsed_ms(retrieval_start);

        // Collect every (query, candidate) pair first and score them in one
        // batched forward pass. No per-pair forward calls happen here.
        let mut features: Vec<InputFeatures> = Vec::with_capacity(retrieved.candidates.len());
        let mut meta: Vec<(Candidate, String, String)> =
            Vec::with_capacity(retrieved.candidates.len());
        for candidate in &retrieved.candidates {
            let q = &retrieved.query_pronunciations[candidate.query_pron_idx];
            let c = &self
                .lexicon
                .pronunciations(candidate.word_id)[candidate.candidate_pron_idx];
            features.push(self.tokenizer.encode_pair(&q.phones, &c.phones)?);
            meta.push((
                candidate.clone(),
                q.phones_string(),
                c.phones_string(),
            ));
        }

        let forward_start = Instant::now();
        let outputs = self.model.forward_batch(&features)?;
        let model_forward_ms = elapsed_ms(forward_start);

        let mut by_word: HashMap<String, PredictionResult> = HashMap::new();
        for ((candidate, q_pron, c_pron), output) in meta.into_iter().zip(outputs) {
            let result = build_result(candidate, output, q_pron, c_pron)?;
            let replace = match by_word.get(&result.word) {
                None => true,
                Some(existing) => {
                    (result.perfect && !existing.perfect)
                        || (result.perfect == existing.perfect && result.score > existing.score)
                        || (result.perfect == existing.perfect
                            && result.score == existing.score
                            && result.phonetic_score > existing.phonetic_score)
                }
            };
            if replace {
                by_word.insert(result.word.clone(), result);
            }
        }

        let mut results: Vec<PredictionResult> = by_word.into_values().collect();
        results.sort_by(|a, b| {
            b.perfect
                .cmp(&a.perfect)
                .then_with(|| {
                    b.score
                        .partial_cmp(&a.score)
                        .unwrap_or(std::cmp::Ordering::Equal)
                })
                .then_with(|| a.word.cmp(&b.word))
        });
        results.truncate(top_k);

        let debug = if include_debug {
            Some(DebugInfo {
                query_pronunciations: retrieved
                    .query_pronunciations
                    .iter()
                    .map(|p| p.phones_string())
                    .collect(),
                candidate_count: retrieved.candidates.len(),
                retrieval_ms,
                model_forward_ms,
                total_ms: elapsed_ms(total_start),
                truncation: truncation_name(self.tokenizer.truncation()).into(),
                norm_first: self.model.options.norm_first,
                layernorm_eps: self.model.options.layernorm_eps,
            })
        } else {
            None
        };

        Ok(PredictionResponse {
            query: retrieved.normalized_query,
            results,
            debug,
        })
    }
}

fn build_result(
    candidate: Candidate,
    output: ModelOutput,
    query_pronunciation: String,
    candidate_pronunciation: String,
) -> Result<PredictionResult> {
    if output.probabilities.len() != 3 {
        return Err(Error::Model(format!(
            "expected 3 class probabilities, got {}",
            output.probabilities.len()
        )));
    }
    let probabilities = ClassProbabilities {
        non_rhyme: output.probabilities[0],
        near_rhyme: output.probabilities[1],
        perfect_rhyme: output.probabilities[2],
    };

    // Deterministic perfect rhymes are never downgraded by the classifier.
    // Their category is fixed by phonetics. `score` exposes the model's
    // perfect-rhyme probability so disagreements remain visible.
    //
    // Near rhymes are ranked by an explicit, documented blend of the phonetic
    // retrieval score and the model's near-rhyme probability.
    let (category, score) = if candidate.perfect {
        ("perfect".to_string(), probabilities.perfect_rhyme)
    } else {
        (
            "near".to_string(),
            0.5 * probabilities.near_rhyme + 0.5 * candidate.phonetic_score,
        )
    };

    Ok(PredictionResult {
        word: candidate.word,
        category,
        score,
        probabilities,
        phonetic_score: candidate.phonetic_score,
        perfect: candidate.perfect,
        query_pronunciation,
        candidate_pronunciation,
    })
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1_000.0
}

fn truncation_name(strategy: TruncationStrategy) -> &'static str {
    match strategy {
        TruncationStrategy::Suffix => "suffix",
        TruncationStrategy::Prefix => "prefix",
    }
}
