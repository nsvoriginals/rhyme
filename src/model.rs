use std::path::Path;

use crate::config::{ClassifierActivation, Config, RuntimeOptions};
use crate::embeddings;
use crate::tensor::{self, Tensor};
use crate::tokenizer::InputFeatures;
use crate::transformer;
use crate::weights::ModelWeights;
use crate::{Error, Result};

#[derive(Debug, Clone)]
pub struct ModelOutput {
    pub logits: Vec<f32>,
    pub probabilities: Vec<f32>,
    /// Final-normalized CLS vector.
    pub cls: Vec<f32>,
    /// Hidden vector after classifier.0 + GELU.
    pub classifier_hidden: Vec<f32>,
}

pub struct Model {
    pub config: Config,
    pub weights: ModelWeights,
    pub options: RuntimeOptions,
}

impl Model {
    pub fn load(weights_path: &Path, config: Config, options: RuntimeOptions) -> Result<Self> {
        let weights = ModelWeights::load(weights_path, &config)?;
        Ok(Self {
            config,
            weights,
            options,
        })
    }

    pub fn forward(&self, features: &InputFeatures) -> Result<ModelOutput> {
        if features.input_ids.len() != self.config.max_len
            || features.segment_ids.len() != self.config.max_len
            || features.attention_mask.len() != self.config.max_len
        {
            return Err(Error::Model(format!(
                "input feature lengths ({}, {}, {}) must all equal max_len {}",
                features.input_ids.len(),
                features.segment_ids.len(),
                features.attention_mask.len(),
                self.config.max_len
            )));
        }

        let embedded = embeddings::embed(
            &features.input_ids,
            &features.segment_ids,
            &self.weights.tok_emb,
            &self.weights.pos_emb,
            &self.weights.seg_emb,
        )?;
        let encoded = transformer::encode(
            &embedded,
            &features.attention_mask,
            &self.weights,
            self.config.n_heads,
            &self.options,
        )?;

        let cls = encoded.row(0)?.to_vec();
        let cls_tensor = Tensor::new(vec![1, cls.len()], cls.clone())?;
        let hidden = cls_tensor.linear(
            &self.weights.classifier0_weight,
            &self.weights.classifier0_bias,
        )?;
        let hidden = apply_classifier_activation(&hidden, self.options.classifier_activation);
        let logits_tensor = hidden.linear(
            &self.weights.classifier3_weight,
            &self.weights.classifier3_bias,
        )?;
        let logits = logits_tensor.row(0)?.to_vec();
        if logits.len() != self.config.num_classes {
            return Err(Error::Model(format!(
                "classifier produced {} logits, expected {}",
                logits.len(),
                self.config.num_classes
            )));
        }
        let probabilities_tensor = tensor::softmax_rows(&logits_tensor)?;
        let probabilities = probabilities_tensor.row(0)?.to_vec();
        let classifier_hidden = hidden.row(0)?.to_vec();

        Ok(ModelOutput {
            logits,
            probabilities,
            cls,
            classifier_hidden,
        })
    }

    /// True tensor-level batching over `[B, S]`.
    ///
    /// The single-sequence [`Model::forward`] is retained as the readable
    /// reference implementation; both produce the same outputs up to f32
    /// rounding.
    pub fn forward_batch(&self, batch: &[InputFeatures]) -> Result<Vec<ModelOutput>> {
        crate::batched::forward_batch(&self.weights, &self.config, &self.options, batch)
    }

    pub fn forward_raw(
        &self,
        input_ids: &[u32],
        segment_ids: &[u8],
        attention_mask: &[u8],
    ) -> Result<ModelOutput> {
        if input_ids.len() != self.config.max_len
            || segment_ids.len() != self.config.max_len
            || attention_mask.len() != self.config.max_len
        {
            return Err(Error::Model(format!(
                "raw input lengths must all equal max_len {}",
                self.config.max_len
            )));
        }
        let features = InputFeatures {
            input_ids: input_ids.to_vec(),
            segment_ids: segment_ids.to_vec(),
            attention_mask: attention_mask.to_vec(),
            length: attention_mask.iter().filter(|&&m| m == 1).count(),
            query_tokens_used: 0,
            candidate_tokens_used: 0,
            query_tokens_dropped: 0,
            candidate_tokens_dropped: 0,
        };
        self.forward(&features)
    }
}

fn apply_classifier_activation(x: &Tensor, activation: ClassifierActivation) -> Tensor {
    match activation {
        ClassifierActivation::Gelu => tensor::gelu(x),
        ClassifierActivation::Relu => x.map(|v| v.max(0.0)),
        ClassifierActivation::Tanh => x.map(|v| v.tanh()),
        ClassifierActivation::Identity => x.clone(),
    }
}
