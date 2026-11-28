use crate::attention::multi_head_attention;
use crate::config::RuntimeOptions;
use crate::feed_forward;
use crate::normalization;
use crate::tensor::Tensor;
use crate::weights::{LayerWeights, ModelWeights};
use crate::{Error, Result};

/// Run the stack of encoder layers followed by the final LayerNorm.
///
/// With `norm_first=true` each sublayer is:
///   x = x + Attention(LayerNorm(x))
///   x = x + FeedForward(LayerNorm(x))
/// which is PyTorch `TransformerEncoderLayer(norm_first=True)`.
pub fn encode(
    x: &Tensor,
    attention_mask: &[u8],
    weights: &ModelWeights,
    n_heads: usize,
    options: &RuntimeOptions,
) -> Result<Tensor> {
    if weights.layers.is_empty() {
        return Err(Error::Model("model has no encoder layers".into()));
    }
    let mut x = x.clone();
    for layer in &weights.layers {
        x = encoder_layer(&x, attention_mask, layer, n_heads, options)?;
    }
    normalization::layer_norm(
        &x,
        &weights.norm_weight,
        &weights.norm_bias,
        options.layernorm_eps,
    )
}

fn encoder_layer(
    x: &Tensor,
    attention_mask: &[u8],
    layer: &LayerWeights,
    n_heads: usize,
    options: &RuntimeOptions,
) -> Result<Tensor> {
    if options.norm_first {
        let normed = normalization::layer_norm(
            x,
            &layer.norm1_weight,
            &layer.norm1_bias,
            options.layernorm_eps,
        )?;
        let attn = multi_head_attention(
            &normed,
            attention_mask,
            &layer.in_proj_weight,
            &layer.in_proj_bias,
            &layer.out_proj_weight,
            &layer.out_proj_bias,
            n_heads,
        )?;
        let x1 = x.add(&attn)?;

        let normed2 = normalization::layer_norm(
            &x1,
            &layer.norm2_weight,
            &layer.norm2_bias,
            options.layernorm_eps,
        )?;
        let ff = feed_forward::forward(
            &normed2,
            &layer.linear1_weight,
            &layer.linear1_bias,
            &layer.linear2_weight,
            &layer.linear2_bias,
        )?;
        x1.add(&ff)
    } else {
        // Post-norm variant, retained only for controlled experiments. The
        // shipped checkpoint is documented as norm_first=True.
        let attn = multi_head_attention(
            x,
            attention_mask,
            &layer.in_proj_weight,
            &layer.in_proj_bias,
            &layer.out_proj_weight,
            &layer.out_proj_bias,
            n_heads,
        )?;
        let x1 = normalization::layer_norm(
            &x.add(&attn)?,
            &layer.norm1_weight,
            &layer.norm1_bias,
            options.layernorm_eps,
        )?;
        let ff = feed_forward::forward(
            &x1,
            &layer.linear1_weight,
            &layer.linear1_bias,
            &layer.linear2_weight,
            &layer.linear2_bias,
        )?;
        normalization::layer_norm(
            &x1.add(&ff)?,
            &layer.norm2_weight,
            &layer.norm2_bias,
            options.layernorm_eps,
        )
    }
}
