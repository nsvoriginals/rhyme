use crate::tensor::Tensor;
use crate::{Error, Result};

/// X[t, :] = tok_emb[token_ids[t]] + pos_emb[t] + seg_emb[segment_ids[t]]
///
/// Dropout is intentionally absent: inference uses `model.eval()` semantics.
pub fn embed(
    input_ids: &[u32],
    segment_ids: &[u8],
    tok_emb: &Tensor,
    pos_emb: &Tensor,
    seg_emb: &Tensor,
) -> Result<Tensor> {
    if input_ids.len() != segment_ids.len() {
        return Err(Error::Tensor(format!(
            "input_ids length {} != segment_ids length {}",
            input_ids.len(),
            segment_ids.len()
        )));
    }
    let (vocab, d_model) = tok_emb.require_2d("token embedding")?;
    let (max_len, pos_dim) = pos_emb.require_2d("position embedding")?;
    let (segments, seg_dim) = seg_emb.require_2d("segment embedding")?;
    if pos_dim != d_model || seg_dim != d_model {
        return Err(Error::Tensor(format!(
            "embedding widths disagree: token {d_model}, position {pos_dim}, segment {seg_dim}"
        )));
    }
    if segments < 2 {
        return Err(Error::Tensor(format!(
            "segment embedding must have at least 2 rows, got {segments}"
        )));
    }
    if input_ids.len() > max_len {
        return Err(Error::Tensor(format!(
            "sequence length {} exceeds position embedding size {max_len}",
            input_ids.len()
        )));
    }

    let seq = input_ids.len();
    let mut out = vec![0.0f32; seq * d_model];
    for t in 0..seq {
        let token = input_ids[t] as usize;
        let segment = segment_ids[t] as usize;
        if token >= vocab {
            return Err(Error::Tensor(format!(
                "token id {token} is outside embedding vocabulary size {vocab}"
            )));
        }
        if segment >= segments {
            return Err(Error::Tensor(format!(
                "segment id {segment} is outside embedding table size {segments}"
            )));
        }
        for i in 0..d_model {
            out[t * d_model + i] = tok_emb.data()[token * d_model + i]
                + pos_emb.data()[t * d_model + i]
                + seg_emb.data()[segment * d_model + i];
        }
    }
    Tensor::new(vec![seq, d_model], out)
}
