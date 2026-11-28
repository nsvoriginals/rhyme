//! True batched Transformer inference.
//!
//! The single-sequence path in [`crate::model`] is kept as a readable reference.
//! This module runs the whole `[B, S]` batch through the network with GEMM-based
//! projections and a dynamically shortened sequence length. It produces the same
//! architecture and the same `ModelOutput` values (within f32 rounding).

use gemm::{gemm, Parallelism};
use rayon::prelude::*;

use crate::config::{ClassifierActivation, Config, RuntimeOptions};
use crate::model::ModelOutput;
use crate::tensor::{self, Tensor};
use crate::tokenizer::InputFeatures;
use crate::weights::ModelWeights;
use crate::{Error, Result};

/// Below this many multiply-accumulates it is cheaper to stay single-threaded
/// than to wake the rayon pool.
const PARALLEL_WORK: usize = 96 * 1024;

/// Run the encoder stack and classifier for a batch of fixed-width feature rows.
///
/// Every input row is validated to have `config.max_len` entries (the tokenizer
/// always pads to that width). The actual compute is truncated to the longest
/// non-padding prefix in the batch: padded keys are masked, and every other op
/// is per-token, so positions past the longest row cannot influence a valid
/// position. This is exact, not an approximation.
pub fn forward_batch(
    weights: &ModelWeights,
    config: &Config,
    options: &RuntimeOptions,
    batch: &[InputFeatures],
) -> Result<Vec<ModelOutput>> {
    if batch.is_empty() {
        return Ok(Vec::new());
    }
    for features in batch {
        if features.input_ids.len() != config.max_len
            || features.segment_ids.len() != config.max_len
            || features.attention_mask.len() != config.max_len
        {
            return Err(Error::Model(format!(
                "input feature lengths ({}, {}, {}) must all equal max_len {}",
                features.input_ids.len(),
                features.segment_ids.len(),
                features.attention_mask.len(),
                config.max_len
            )));
        }
    }

    let b = batch.len();
    let d = config.d_model;
    let dff = config.d_ff;
    let heads = config.n_heads;
    if heads == 0 || d % heads != 0 {
        return Err(Error::Model(format!(
            "d_model {d} is not divisible by n_heads {heads}"
        )));
    }

    // Longest real (non-padding) prefix in this batch.
    let s = batch
        .iter()
        .map(|f| f.length.min(config.max_len))
        .max()
        .unwrap_or(0);
    if s == 0 {
        return Err(Error::Model("batch contains an empty sequence".into()));
    }
    let m = b * s;

    // ---- embeddings -----------------------------------------------------
    let mut x = vec![0.0f32; m * d];
    let tok = weights.tok_emb.data();
    let pos = weights.pos_emb.data();
    let seg = weights.seg_emb.data();
    let (vocab, tok_dim) = weights.tok_emb.require_2d("token embedding")?;
    if tok_dim != d || weights.pos_emb.numel() < s * d || weights.seg_emb.numel() < 2 * d {
        return Err(Error::Model("embedding tables have unexpected shapes".into()));
    }
    for (bi, features) in batch.iter().enumerate() {
        let row_base = bi * s * d;
        for t in 0..s {
            let token = features.input_ids[t] as usize;
            let segment = features.segment_ids[t] as usize;
            if token >= vocab || segment >= 2 {
                return Err(Error::Model(format!(
                    "token {token} or segment {segment} is out of range"
                )));
            }
            let dst = &mut x[row_base + t * d..row_base + (t + 1) * d];
            let tok_row = &tok[token * d..(token + 1) * d];
            let pos_row = &pos[t * d..(t + 1) * d];
            let seg_row = &seg[segment * d..(segment + 1) * d];
            for i in 0..d {
                dst[i] = tok_row[i] + pos_row[i] + seg_row[i];
            }
        }
    }

    // ---- reusable scratch ----------------------------------------------
    let mut normed = vec![0.0f32; m * d];
    let mut qkv = vec![0.0f32; m * 3 * d];
    let mut attn = vec![0.0f32; m * d];
    let mut proj = vec![0.0f32; m * d];
    let mut ff1 = vec![0.0f32; m * dff];
    let mut ff2 = vec![0.0f32; m * d];
    let eps = options.layernorm_eps;

    // ---- encoder --------------------------------------------------------
    for layer in &weights.layers {
        if options.norm_first {
            layer_norm_into(
                &x,
                m,
                d,
                layer.norm1_weight.data(),
                layer.norm1_bias.data(),
                eps,
                &mut normed,
            );
            linear_into(
                &normed,
                m,
                &layer.in_proj_weight,
                &layer.in_proj_bias,
                &mut qkv,
            )?;
            attention_into(&qkv, batch, b, s, d, heads, &mut attn)?;
            linear_into(
                &attn,
                m,
                &layer.out_proj_weight,
                &layer.out_proj_bias,
                &mut proj,
            )?;
            add_inplace(&mut x, &proj);

            layer_norm_into(
                &x,
                m,
                d,
                layer.norm2_weight.data(),
                layer.norm2_bias.data(),
                eps,
                &mut normed,
            );
            linear_into(
                &normed,
                m,
                &layer.linear1_weight,
                &layer.linear1_bias,
                &mut ff1,
            )?;
            gelu_inplace(&mut ff1);
            linear_into(
                &ff1,
                m,
                &layer.linear2_weight,
                &layer.linear2_bias,
                &mut ff2,
            )?;
            add_inplace(&mut x, &ff2);
        } else {
            // Post-LN experiment path: x = LN(x + Attn(x)); x = LN(x + FF(x)).
            linear_into(
                &x,
                m,
                &layer.in_proj_weight,
                &layer.in_proj_bias,
                &mut qkv,
            )?;
            attention_into(&qkv, batch, b, s, d, heads, &mut attn)?;
            linear_into(
                &attn,
                m,
                &layer.out_proj_weight,
                &layer.out_proj_bias,
                &mut proj,
            )?;
            add_inplace(&mut x, &proj);
            layer_norm_into(
                &x,
                m,
                d,
                layer.norm1_weight.data(),
                layer.norm1_bias.data(),
                eps,
                &mut normed,
            );
            std::mem::swap(&mut x, &mut normed);

            linear_into(
                &x,
                m,
                &layer.linear1_weight,
                &layer.linear1_bias,
                &mut ff1,
            )?;
            gelu_inplace(&mut ff1);
            linear_into(
                &ff1,
                m,
                &layer.linear2_weight,
                &layer.linear2_bias,
                &mut ff2,
            )?;
            add_inplace(&mut x, &ff2);
            layer_norm_into(
                &x,
                m,
                d,
                layer.norm2_weight.data(),
                layer.norm2_bias.data(),
                eps,
                &mut normed,
            );
            std::mem::swap(&mut x, &mut normed);
        }
    }

    layer_norm_into(
        &x,
        m,
        d,
        weights.norm_weight.data(),
        weights.norm_bias.data(),
        eps,
        &mut normed,
    );

    // ---- classifier on the CLS row of each sequence ---------------------
    let mut cls = vec![0.0f32; b * d];
    for bi in 0..b {
        let src = bi * s * d;
        cls[bi * d..(bi + 1) * d].copy_from_slice(&normed[src..src + d]);
    }
    let mut hidden = vec![0.0f32; b * d];
    linear_into(
        &cls,
        b,
        &weights.classifier0_weight,
        &weights.classifier0_bias,
        &mut hidden,
    )?;
    apply_activation(&mut hidden, options.classifier_activation);
    let nc = config.num_classes;
    let mut logits = vec![0.0f32; b * nc];
    linear_into(
        &hidden,
        b,
        &weights.classifier3_weight,
        &weights.classifier3_bias,
        &mut logits,
    )?;

    let mut out = Vec::with_capacity(b);
    for bi in 0..b {
        let mut logit_row = logits[bi * nc..(bi + 1) * nc].to_vec();
        softmax_inplace(&mut logit_row);
        out.push(ModelOutput {
            logits: logits[bi * nc..(bi + 1) * nc].to_vec(),
            probabilities: logit_row,
            cls: cls[bi * d..(bi + 1) * d].to_vec(),
            classifier_hidden: hidden[bi * d..(bi + 1) * d].to_vec(),
        });
    }
    Ok(out)
}

/// `out[m, n] = a[m, k] * weight[n, k]^T + bias[n]`.
///
/// PyTorch stores `nn.Linear` weights as `[out, in]`, so the right operand is the
/// weight matrix itself with its strides swapped; no transpose copy is needed.
fn linear_into(a: &[f32], m: usize, weight: &Tensor, bias: &Tensor, out: &mut [f32]) -> Result<()> {
    let (n, k) = weight.require_2d("linear weight")?;
    if a.len() != m * k {
        return Err(Error::Tensor(format!(
            "linear input has {} values, expected {m}x{k}",
            a.len()
        )));
    }
    if out.len() != m * n {
        return Err(Error::Tensor(format!(
            "linear output has {} values, expected {m}x{n}",
            out.len()
        )));
    }
    if bias.numel() != n {
        return Err(Error::Tensor(format!(
            "linear bias has {} values, expected {n}",
            bias.numel()
        )));
    }

    let par = if m.saturating_mul(n).saturating_mul(k) >= PARALLEL_WORK {
        Parallelism::Rayon(0)
    } else {
        Parallelism::None
    };
    // SAFETY: all slices are contiguous, lengths were checked above, and the
    // strides describe row-major A, row-major C, and `weight` read as W^T.
    unsafe {
        gemm(
            m,
            n,
            k,
            out.as_mut_ptr(),
            1,
            n as isize,
            false,
            a.as_ptr(),
            1,
            k as isize,
            weight.data().as_ptr(),
            k as isize,
            1,
            0.0f32,
            1.0f32,
            false,
            false,
            false,
            par,
        );
    }

    let bias = bias.data();
    if m >= 32 {
        out.par_chunks_mut(n)
            .for_each(|row| add_bias(row, bias));
    } else {
        for row in out.chunks_mut(n) {
            add_bias(row, bias);
        }
    }
    Ok(())
}

#[inline]
fn add_bias(row: &mut [f32], bias: &[f32]) {
    for (v, b) in row.iter_mut().zip(bias) {
        *v += *b;
    }
}

fn attention_into(
    qkv: &[f32],
    batch: &[InputFeatures],
    b: usize,
    s: usize,
    d: usize,
    heads: usize,
    out: &mut [f32],
) -> Result<()> {
    let dh = d / heads;
    let qkv_dim = 3 * d;
    if qkv.len() != b * s * qkv_dim || out.len() != b * s * d {
        return Err(Error::Tensor("attention buffer size mismatch".into()));
    }
    let scale = 1.0f32 / (dh as f32).sqrt();

    let run = |bi: usize, out_b: &mut [f32]| {
        let mut scores = vec![0.0f32; s * s];
        let mask = &batch[bi].attention_mask;
        for h in 0..heads {
            let q_off = h * dh;
            let k_off = d + h * dh;
            let v_off = 2 * d + h * dh;
            let base = bi * s * qkv_dim;

            // scores[i, j] = scale * Q[i] . K[j]
            // SAFETY: offsets stay inside `qkv`; the matrices are row-major with
            // the documented strides.
            unsafe {
                gemm(
                    s,
                    s,
                    dh,
                    scores.as_mut_ptr(),
                    1,
                    s as isize,
                    false,
                    qkv.as_ptr().add(base + q_off),
                    1,
                    qkv_dim as isize,
                    qkv.as_ptr().add(base + k_off),
                    qkv_dim as isize,
                    1,
                    0.0f32,
                    scale,
                    false,
                    false,
                    false,
                    Parallelism::None,
                );
            }

            // Mask padded keys, then softmax each query row in place.
            for i in 0..s {
                let row = &mut scores[i * s..(i + 1) * s];
                let mut max = f32::NEG_INFINITY;
                for (j, value) in row.iter_mut().enumerate() {
                    if mask[j] == 0 {
                        *value = f32::NEG_INFINITY;
                    } else if *value > max {
                        max = *value;
                    }
                }
                if max == f32::NEG_INFINITY {
                    row.fill(0.0);
                    continue;
                }
                let mut sum = 0.0f32;
                for value in row.iter_mut() {
                    let e = (*value - max).exp();
                    *value = e;
                    sum += e;
                }
                if sum == 0.0 || !sum.is_finite() {
                    // Match the reference path: leave the row as zeros rather
                    // than emitting NaNs for a degenerate mask.
                    row.fill(0.0);
                    continue;
                }
                let inv = 1.0 / sum;
                for value in row.iter_mut() {
                    *value *= inv;
                }
            }

            // out[i, k] = sum_j P[i, j] * V[j, k]
            // SAFETY: destination is the head slice of `out_b`; strides describe
            // row-major P and row-major V with the packed qkv row stride.
            unsafe {
                gemm(
                    s,
                    dh,
                    s,
                    out_b.as_mut_ptr().add(h * dh),
                    1,
                    d as isize,
                    false,
                    scores.as_ptr(),
                    1,
                    s as isize,
                    qkv.as_ptr().add(base + v_off),
                    1,
                    qkv_dim as isize,
                    0.0f32,
                    1.0f32,
                    false,
                    false,
                    false,
                    Parallelism::None,
                );
            }
        }
    };

    if b >= 2 {
        out.par_chunks_mut(s * d).enumerate().for_each(|(bi, out_b)| run(bi, out_b));
    } else {
        for (bi, out_b) in out.chunks_mut(s * d).enumerate() {
            run(bi, out_b);
        }
    }
    Ok(())
}

fn layer_norm_into(x: &[f32], rows: usize, dim: usize, w: &[f32], b: &[f32], eps: f32, out: &mut [f32]) {
    debug_assert_eq!(x.len(), rows * dim);
    debug_assert_eq!(out.len(), rows * dim);
    debug_assert_eq!(w.len(), dim);
    debug_assert_eq!(b.len(), dim);

    let run = |r: usize, out_row: &mut [f32]| {
        let row = &x[r * dim..(r + 1) * dim];
        let mean = row.iter().map(|&v| v as f64).sum::<f64>() / dim as f64;
        let var = row
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / dim as f64;
        let inv_std = 1.0 / (var + eps as f64).sqrt();
        for i in 0..dim {
            let normalized = ((row[i] as f64 - mean) * inv_std) as f32;
            out_row[i] = normalized * w[i] + b[i];
        }
    };

    if rows >= 64 {
        out.par_chunks_mut(dim)
            .enumerate()
            .for_each(|(r, out_row)| run(r, out_row));
    } else {
        for (r, out_row) in out.chunks_mut(dim).enumerate() {
            run(r, out_row);
        }
    }
}

fn add_inplace(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    if dst.len() >= 4096 {
        dst.par_iter_mut()
            .zip(src.par_iter())
            .for_each(|(a, b)| *a += *b);
    } else {
        for (a, b) in dst.iter_mut().zip(src) {
            *a += *b;
        }
    }
}

fn gelu_inplace(x: &mut [f32]) {
    if x.len() >= 4096 {
        x.par_iter_mut().for_each(|v| *v = tensor::gelu_scalar(*v));
    } else {
        for v in x {
            *v = tensor::gelu_scalar(*v);
        }
    }
}

fn apply_activation(x: &mut [f32], activation: ClassifierActivation) {
    match activation {
        ClassifierActivation::Gelu => {
            for v in x.iter_mut() {
                *v = tensor::gelu_scalar(*v);
            }
        }
        ClassifierActivation::Relu => {
            for v in x.iter_mut() {
                *v = v.max(0.0);
            }
        }
        ClassifierActivation::Tanh => {
            for v in x.iter_mut() {
                *v = v.tanh();
            }
        }
        ClassifierActivation::Identity => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn linear_matches_reference() {
        let (m, k, n) = (4usize, 3usize, 2usize);
        let a: Vec<f32> = (0..m * k).map(|i| i as f32 * 0.1 - 0.3).collect();
        let w = Tensor::new(vec![n, k], vec![0.5, -0.2, 0.1, 0.3, 0.4, -0.6]).unwrap();
        let bias = Tensor::new(vec![n], vec![0.1, -0.2]).unwrap();
        let mut out = vec![0.0; m * n];
        linear_into(&a, m, &w, &bias, &mut out).unwrap();
        let x = Tensor::new(vec![m, k], a.clone()).unwrap();
        let reference = x.linear(&w, &bias).unwrap();
        println!("out={out:?} ref={:?}", reference.data());
        for i in 0..m * n {
            assert!(
                (out[i] - reference.data()[i]).abs() < 1e-5,
                "index {i}: {} vs {}",
                out[i],
                reference.data()[i]
            );
        }
    }
}

fn softmax_inplace(row: &mut [f32]) {
    let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        row.fill(0.0);
        return;
    }
    let mut sum = 0.0f32;
    for v in row.iter_mut() {
        let e = (*v - max).exp();
        *v = e;
        sum += e;
    }
    if sum == 0.0 || !sum.is_finite() {
        row.fill(0.0);
        return;
    }
    let inv = 1.0 / sum;
    for v in row.iter_mut() {
        *v *= inv;
    }
}
