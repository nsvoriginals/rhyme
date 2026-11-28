use safetensors::{Dtype, SafeTensors};
use serde::Serialize;
use std::collections::{HashMap, HashSet};
use std::path::Path;

use crate::config::Config;
use crate::io_util::read_bytes;
use crate::tensor::Tensor;
use crate::{Error, Result};

#[derive(Debug, Clone)]
pub struct LayerWeights {
    pub in_proj_weight: Tensor,
    pub in_proj_bias: Tensor,
    pub out_proj_weight: Tensor,
    pub out_proj_bias: Tensor,
    pub linear1_weight: Tensor,
    pub linear1_bias: Tensor,
    pub linear2_weight: Tensor,
    pub linear2_bias: Tensor,
    pub norm1_weight: Tensor,
    pub norm1_bias: Tensor,
    pub norm2_weight: Tensor,
    pub norm2_bias: Tensor,
}

#[derive(Debug, Clone)]
pub struct ModelWeights {
    pub tok_emb: Tensor,
    pub pos_emb: Tensor,
    pub seg_emb: Tensor,
    pub layers: Vec<LayerWeights>,
    pub norm_weight: Tensor,
    pub norm_bias: Tensor,
    pub classifier0_weight: Tensor,
    pub classifier0_bias: Tensor,
    pub classifier3_weight: Tensor,
    pub classifier3_bias: Tensor,
}

#[derive(Debug, Clone, Serialize)]
pub struct TensorReport {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: String,
    pub numel: usize,
    pub bytes: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct WeightsReport {
    pub tensor_count: usize,
    pub parameter_count: usize,
    pub weight_bytes: usize,
    pub file_bytes: usize,
    pub tensors: Vec<TensorReport>,
}

pub fn expected_shapes(config: &Config) -> Vec<(String, Vec<usize>)> {
    let d = config.d_model;
    let mut out = Vec::new();
    out.push(("tok_emb.weight".into(), vec![config.vocab_size, d]));
    out.push(("pos_emb.weight".into(), vec![config.max_len, d]));
    out.push(("seg_emb.weight".into(), vec![2, d]));

    for i in 0..config.num_layers {
        let p = format!("encoder.layers.{i}");
        out.push((format!("{p}.self_attn.in_proj_weight"), vec![3 * d, d]));
        out.push((format!("{p}.self_attn.in_proj_bias"), vec![3 * d]));
        out.push((format!("{p}.self_attn.out_proj.weight"), vec![d, d]));
        out.push((format!("{p}.self_attn.out_proj.bias"), vec![d]));
        out.push((format!("{p}.linear1.weight"), vec![config.d_ff, d]));
        out.push((format!("{p}.linear1.bias"), vec![config.d_ff]));
        out.push((format!("{p}.linear2.weight"), vec![d, config.d_ff]));
        out.push((format!("{p}.linear2.bias"), vec![d]));
        out.push((format!("{p}.norm1.weight"), vec![d]));
        out.push((format!("{p}.norm1.bias"), vec![d]));
        out.push((format!("{p}.norm2.weight"), vec![d]));
        out.push((format!("{p}.norm2.bias"), vec![d]));
    }

    out.push(("norm.weight".into(), vec![d]));
    out.push(("norm.bias".into(), vec![d]));
    // The checkpoint uses Sequential(Linear(d,d), activation, dropout,
    // Linear(d,num_classes)); the hidden width equals d_model.
    out.push(("classifier.0.weight".into(), vec![d, d]));
    out.push(("classifier.0.bias".into(), vec![d]));
    out.push(("classifier.3.weight".into(), vec![config.num_classes, d]));
    out.push(("classifier.3.bias".into(), vec![config.num_classes]));
    out
}

pub fn inspect_safetensors(path: &Path, config: &Config) -> Result<WeightsReport> {
    let bytes = read_bytes(path)?;
    let tensors = SafeTensors::deserialize(&bytes)
        .map_err(|e| Error::SafeTensors(format!("{}: {e}", path.display())))?;
    let expected = expected_shapes(config);
    validate_names(&tensors, &expected)?;

    let mut reports = Vec::with_capacity(expected.len());
    let mut parameter_count = 0usize;
    let mut weight_bytes = 0usize;
    for (name, shape) in &expected {
        let view = tensors
            .tensor(name)
            .map_err(|e| Error::SafeTensors(format!("tensor '{name}': {e}")))?;
        validate_view(name, &view, shape)?;
        let numel = view.shape().iter().product::<usize>();
        let bytes = numel * 4;
        parameter_count += numel;
        weight_bytes += bytes;
        reports.push(TensorReport {
            name: name.clone(),
            shape: view.shape().to_vec(),
            dtype: format!("{:?}", view.dtype()),
            numel,
            bytes,
        });
    }

    Ok(WeightsReport {
        tensor_count: reports.len(),
        parameter_count,
        weight_bytes,
        file_bytes: bytes.len(),
        tensors: reports,
    })
}

impl ModelWeights {
    pub fn load(path: &Path, config: &Config) -> Result<Self> {
        let bytes = read_bytes(path)?;
        let tensors = SafeTensors::deserialize(&bytes)
            .map_err(|e| Error::SafeTensors(format!("{}: {e}", path.display())))?;
        let expected = expected_shapes(config);
        validate_names(&tensors, &expected)?;

        let mut map: HashMap<String, Tensor> = HashMap::with_capacity(expected.len());
        for (name, shape) in &expected {
            let view = tensors
                .tensor(name)
                .map_err(|e| Error::SafeTensors(format!("tensor '{name}': {e}")))?;
            validate_view(name, &view, shape)?;
            let values = f32_from_le_bytes(name, view.data())?;
            map.insert(name.clone(), Tensor::new(shape.clone(), values)?);
        }

        let mut layers = Vec::with_capacity(config.num_layers);
        for i in 0..config.num_layers {
            let p = format!("encoder.layers.{i}");
            layers.push(LayerWeights {
                in_proj_weight: take(&mut map, &format!("{p}.self_attn.in_proj_weight"))?,
                in_proj_bias: take(&mut map, &format!("{p}.self_attn.in_proj_bias"))?,
                out_proj_weight: take(&mut map, &format!("{p}.self_attn.out_proj.weight"))?,
                out_proj_bias: take(&mut map, &format!("{p}.self_attn.out_proj.bias"))?,
                linear1_weight: take(&mut map, &format!("{p}.linear1.weight"))?,
                linear1_bias: take(&mut map, &format!("{p}.linear1.bias"))?,
                linear2_weight: take(&mut map, &format!("{p}.linear2.weight"))?,
                linear2_bias: take(&mut map, &format!("{p}.linear2.bias"))?,
                norm1_weight: take(&mut map, &format!("{p}.norm1.weight"))?,
                norm1_bias: take(&mut map, &format!("{p}.norm1.bias"))?,
                norm2_weight: take(&mut map, &format!("{p}.norm2.weight"))?,
                norm2_bias: take(&mut map, &format!("{p}.norm2.bias"))?,
            });
        }

        Ok(Self {
            tok_emb: take(&mut map, "tok_emb.weight")?,
            pos_emb: take(&mut map, "pos_emb.weight")?,
            seg_emb: take(&mut map, "seg_emb.weight")?,
            layers,
            norm_weight: take(&mut map, "norm.weight")?,
            norm_bias: take(&mut map, "norm.bias")?,
            classifier0_weight: take(&mut map, "classifier.0.weight")?,
            classifier0_bias: take(&mut map, "classifier.0.bias")?,
            classifier3_weight: take(&mut map, "classifier.3.weight")?,
            classifier3_bias: take(&mut map, "classifier.3.bias")?,
        })
    }

    pub fn parameter_count(&self) -> usize {
        let mut n = self.tok_emb.numel() + self.pos_emb.numel() + self.seg_emb.numel();
        for layer in &self.layers {
            n += layer.in_proj_weight.numel()
                + layer.in_proj_bias.numel()
                + layer.out_proj_weight.numel()
                + layer.out_proj_bias.numel()
                + layer.linear1_weight.numel()
                + layer.linear1_bias.numel()
                + layer.linear2_weight.numel()
                + layer.linear2_bias.numel()
                + layer.norm1_weight.numel()
                + layer.norm1_bias.numel()
                + layer.norm2_weight.numel()
                + layer.norm2_bias.numel();
        }
        n += self.norm_weight.numel()
            + self.norm_bias.numel()
            + self.classifier0_weight.numel()
            + self.classifier0_bias.numel()
            + self.classifier3_weight.numel()
            + self.classifier3_bias.numel();
        n
    }

    pub fn weight_bytes(&self) -> usize {
        self.parameter_count() * std::mem::size_of::<f32>()
    }
}

fn take(map: &mut HashMap<String, Tensor>, name: &str) -> Result<Tensor> {
    map.remove(name)
        .ok_or_else(|| Error::SafeTensors(format!("missing tensor '{name}'")))
}

fn validate_names(
    tensors: &SafeTensors<'_>,
    expected: &[(String, Vec<usize>)],
) -> Result<()> {
    let expected_names: HashSet<&str> = expected.iter().map(|(n, _)| n.as_str()).collect();
    let actual_names: HashSet<String> = tensors.names().into_iter().cloned().collect();

    let missing: Vec<&str> = expected_names
        .iter()
        .copied()
        .filter(|n| !actual_names.contains(*n))
        .collect();
    if !missing.is_empty() {
        let mut missing = missing;
        missing.sort_unstable();
        return Err(Error::SafeTensors(format!(
            "checkpoint is missing {} tensor(s): {}",
            missing.len(),
            missing.join(", ")
        )));
    }

    let unexpected: Vec<&str> = actual_names
        .iter()
        .map(String::as_str)
        .filter(|n| !expected_names.contains(n))
        .collect();
    if !unexpected.is_empty() {
        let mut unexpected = unexpected;
        unexpected.sort_unstable();
        return Err(Error::SafeTensors(format!(
            "checkpoint has {} unexpected tensor(s): {}",
            unexpected.len(),
            unexpected.join(", ")
        )));
    }
    Ok(())
}

fn validate_view(
    name: &str,
    view: &safetensors::tensor::TensorView<'_>,
    expected_shape: &[usize],
) -> Result<()> {
    if view.dtype() != Dtype::F32 {
        return Err(Error::SafeTensors(format!(
            "tensor '{name}' has dtype {:?}; only F32 is supported",
            view.dtype()
        )));
    }
    if view.shape() != expected_shape {
        return Err(Error::SafeTensors(format!(
            "tensor '{name}' has shape {:?}, expected {:?}",
            view.shape(),
            expected_shape
        )));
    }
    let expected_bytes = view.shape().iter().product::<usize>() * 4;
    if view.data().len() != expected_bytes {
        return Err(Error::SafeTensors(format!(
            "tensor '{name}' has {} data bytes, expected {expected_bytes}",
            view.data().len()
        )));
    }
    Ok(())
}

fn f32_from_le_bytes(name: &str, bytes: &[u8]) -> Result<Vec<f32>> {
    if bytes.len() % 4 != 0 {
        return Err(Error::SafeTensors(format!(
            "tensor '{name}' byte length {} is not a multiple of 4",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}
