use crate::tensor::{self, Tensor};
use crate::Result;

/// Transformer feed-forward block: Linear -> GELU -> Linear.
pub fn forward(
    x: &Tensor,
    linear1_weight: &Tensor,
    linear1_bias: &Tensor,
    linear2_weight: &Tensor,
    linear2_bias: &Tensor,
) -> Result<Tensor> {
    let hidden = x.linear(linear1_weight, linear1_bias)?;
    let hidden = tensor::gelu(&hidden);
    hidden.linear(linear2_weight, linear2_bias)
}
