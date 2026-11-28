use crate::tensor::{dot_slices, Tensor};
use crate::{Error, Result};

/// Scaled dot-product self-attention over a single sequence.
///
/// Q = X Wq + bq, K = X Wk + bk, V = X Wv + bv (stored together in
/// `in_proj_weight` / `in_proj_bias` in PyTorch order: Q rows, then K, then V).
///
/// For each head h:
///   scores = Q_h K_h^T / sqrt(d_head)
///   scores[:, j] = -inf where attention_mask[j] == 0
///   P = softmax(scores)
///   head_h = P V_h
///
/// Heads are concatenated in head order and projected with `out_proj`.
pub fn multi_head_attention(
    x: &Tensor,
    attention_mask: &[u8],
    in_proj_weight: &Tensor,
    in_proj_bias: &Tensor,
    out_proj_weight: &Tensor,
    out_proj_bias: &Tensor,
    n_heads: usize,
) -> Result<Tensor> {
    let (seq, d_model) = x.require_2d("attention input")?;
    if attention_mask.len() != seq {
        return Err(Error::Tensor(format!(
            "attention mask length {} != sequence length {seq}",
            attention_mask.len()
        )));
    }
    if attention_mask.iter().any(|&m| m > 1) {
        return Err(Error::Tensor(
            "attention mask values must be 0 or 1".into(),
        ));
    }
    if n_heads == 0 || d_model % n_heads != 0 {
        return Err(Error::Tensor(format!(
            "d_model {d_model} is not divisible by n_heads {n_heads}"
        )));
    }
    let (proj_out, proj_in) = in_proj_weight.require_2d("in_proj weight")?;
    if proj_in != d_model || proj_out != 3 * d_model {
        return Err(Error::Tensor(format!(
            "in_proj weight must be [{}, {d_model}], got {:?}",
            3 * d_model,
            in_proj_weight.shape()
        )));
    }
    let (out_out, out_in) = out_proj_weight.require_2d("out_proj weight")?;
    if out_in != d_model || out_out != d_model {
        return Err(Error::Tensor(format!(
            "out_proj weight must be [{d_model}, {d_model}], got {:?}",
            out_proj_weight.shape()
        )));
    }

    let qkv = x.linear(in_proj_weight, in_proj_bias)?;
    let (qkv_seq, qkv_dim) = qkv.require_2d("qkv projection")?;
    if qkv_seq != seq || qkv_dim != 3 * d_model {
        return Err(Error::Tensor(format!(
            "qkv projection has shape {:?}, expected [{seq}, {}]",
            qkv.shape(),
            3 * d_model
        )));
    }

    let d_head = d_model / n_heads;
    let scale = 1.0 / (d_head as f32).sqrt();
    let mut merged = vec![0.0f32; seq * d_model];

    for h in 0..n_heads {
        let q_off = h * d_head;
        let k_off = d_model + h * d_head;
        let v_off = 2 * d_model + h * d_head;

        // Attention scores for this head. Masked keys stay at -inf so softmax
        // assigns them exactly zero probability.
        let mut scores = vec![f32::NEG_INFINITY; seq * seq];
        for i in 0..seq {
            for j in 0..seq {
                if attention_mask[j] == 0 {
                    continue;
                }
                let q = &qkv.data()[i * qkv_dim + q_off..i * qkv_dim + q_off + d_head];
                let k = &qkv.data()[j * qkv_dim + k_off..j * qkv_dim + k_off + d_head];
                scores[i * seq + j] = dot_slices(q, k) * scale;
            }
        }

        for i in 0..seq {
            let row = &mut scores[i * seq..(i + 1) * seq];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            if max == f32::NEG_INFINITY {
                // No visible keys (should not occur for a real query token).
                continue;
            }
            let mut sum = 0.0f32;
            for value in row.iter_mut() {
                let e = (*value - max).exp();
                *value = e;
                sum += e;
            }
            if sum == 0.0 || !sum.is_finite() {
                return Err(Error::Tensor(format!(
                    "attention head {h}, query {i} has invalid softmax normalizer {sum}"
                )));
            }
            let inv = 1.0 / sum;
            for j in 0..seq {
                let p = row[j] * inv;
                if p == 0.0 {
                    continue;
                }
                for k in 0..d_head {
                    merged[i * d_model + h * d_head + k] +=
                        p * qkv.data()[j * qkv_dim + v_off + k];
                }
            }
        }
    }

    let merged = Tensor::new(vec![seq, d_model], merged)?;
    merged.linear(out_proj_weight, out_proj_bias)
}
