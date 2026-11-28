use crate::tensor::{self, Tensor};
use crate::Result;

pub const PYTORCH_DEFAULT_EPS: f32 = 1e-5;

/// Layer normalization over the last dimension.
///
/// See `tensor::layer_norm` for the exact definition.
pub fn layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f32) -> Result<Tensor> {
    tensor::layer_norm(x, weight, bias, eps)
}
