use crate::{Error, Result};

/// A minimal contiguous, row-major f32 tensor.
///
/// Only the operations needed by this Transformer are implemented. Keeping the
/// representation explicit makes the numerical definitions visible and leaves
/// room for replacing kernels later.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    data: Vec<f32>,
    shape: Vec<usize>,
}

impl Tensor {
    pub fn new(shape: Vec<usize>, data: Vec<f32>) -> Result<Self> {
        let expected = numel(&shape)?;
        if data.len() != expected {
            return Err(Error::Tensor(format!(
                "shape {:?} needs {expected} values, got {}",
                shape,
                data.len()
            )));
        }
        Ok(Self { data, shape })
    }

    pub fn zeros(shape: Vec<usize>) -> Result<Self> {
        let n = numel(&shape)?;
        Ok(Self {
            data: vec![0.0; n],
            shape,
        })
    }

    pub fn from_vec(data: Vec<f32>) -> Self {
        let shape = vec![data.len()];
        Self { data, shape }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn data(&self) -> &[f32] {
        &self.data
    }

    pub fn data_mut(&mut self) -> &mut [f32] {
        &mut self.data
    }

    pub fn ndim(&self) -> usize {
        self.shape.len()
    }

    pub fn numel(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn require_2d(&self, context: &str) -> Result<(usize, usize)> {
        if self.shape.len() != 2 {
            return Err(Error::Tensor(format!(
                "{context}: expected a 2-D tensor, got shape {:?}",
                self.shape
            )));
        }
        Ok((self.shape[0], self.shape[1]))
    }

    pub fn offset(&self, index: &[usize]) -> Result<usize> {
        if index.len() != self.shape.len() {
            return Err(Error::Tensor(format!(
                "index rank {} does not match tensor rank {}",
                index.len(),
                self.shape.len()
            )));
        }
        let mut offset = 0usize;
        for (axis, &i) in index.iter().enumerate() {
            let dim = self.shape[axis];
            if i >= dim {
                return Err(Error::Tensor(format!(
                    "index {i} out of bounds for axis {axis} with size {dim}"
                )));
            }
            offset = offset * dim + i;
        }
        Ok(offset)
    }

    pub fn get(&self, index: &[usize]) -> Result<f32> {
        Ok(self.data[self.offset(index)?])
    }

    pub fn set(&mut self, index: &[usize], value: f32) -> Result<()> {
        let offset = self.offset(index)?;
        self.data[offset] = value;
        Ok(())
    }

    pub fn row(&self, row: usize) -> Result<&[f32]> {
        let (rows, cols) = self.require_2d("row")?;
        if row >= rows {
            return Err(Error::Tensor(format!(
                "row {row} out of bounds for {rows} rows"
            )));
        }
        Ok(&self.data[row * cols..(row + 1) * cols])
    }

    pub fn row_mut(&mut self, row: usize) -> Result<&mut [f32]> {
        let (rows, cols) = self.require_2d("row_mut")?;
        if row >= rows {
            return Err(Error::Tensor(format!(
                "row {row} out of bounds for {rows} rows"
            )));
        }
        Ok(&mut self.data[row * cols..(row + 1) * cols])
    }

    /// Matrix multiplication: C[i,j] = sum_k A[i,k] * B[k,j].
    pub fn matmul(&self, rhs: &Tensor) -> Result<Tensor> {
        let (m, k) = self.require_2d("matmul lhs")?;
        let (k2, n) = rhs.require_2d("matmul rhs")?;
        if k != k2 {
            return Err(Error::Tensor(format!(
                "matmul inner dimensions differ: {:?} x {:?}",
                self.shape, rhs.shape
            )));
        }

        let mut out = vec![0.0f32; m * n];
        for i in 0..m {
            let a_row = &self.data[i * k..(i + 1) * k];
            let out_row = &mut out[i * n..(i + 1) * n];
            for p in 0..k {
                let a = a_row[p];
                if a == 0.0 {
                    continue;
                }
                let b_row = &rhs.data[p * n..(p + 1) * n];
                for j in 0..n {
                    out_row[j] += a * b_row[j];
                }
            }
        }
        Tensor::new(vec![m, n], out)
    }

    /// PyTorch-style linear layer: Y[b,o] = sum_i X[b,i] * W[o,i] + bias[o].
    ///
    /// PyTorch stores `nn.Linear` weights as `[out_features, in_features]`, so
    /// this is a dot product against each weight row, not a transposed matmul.
    pub fn linear(&self, weight: &Tensor, bias: &Tensor) -> Result<Tensor> {
        let (batch, in_dim) = self.require_2d("linear input")?;
        let (out_dim, w_in) = weight.require_2d("linear weight")?;
        if in_dim != w_in {
            return Err(Error::Tensor(format!(
                "linear input width {in_dim} does not match weight width {w_in}"
            )));
        }
        if bias.shape.len() != 1 || bias.shape[0] != out_dim {
            return Err(Error::Tensor(format!(
                "linear bias must have shape [{out_dim}], got {:?}",
                bias.shape
            )));
        }

        let mut out = vec![0.0f32; batch * out_dim];
        for b in 0..batch {
            let x_row = &self.data[b * in_dim..(b + 1) * in_dim];
            let out_row = &mut out[b * out_dim..(b + 1) * out_dim];
            for o in 0..out_dim {
                let w_row = &weight.data[o * in_dim..(o + 1) * in_dim];
                out_row[o] = dot_slices(x_row, w_row) + bias.data[o];
            }
        }
        Tensor::new(vec![batch, out_dim], out)
    }

    /// Transpose a 2-D tensor.
    pub fn transpose2d(&self) -> Result<Tensor> {
        let (rows, cols) = self.require_2d("transpose2d")?;
        let mut out = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = self.data[r * cols + c];
            }
        }
        Tensor::new(vec![cols, rows], out)
    }

    pub fn add(&self, rhs: &Tensor) -> Result<Tensor> {
        if self.shape != rhs.shape {
            return Err(Error::Tensor(format!(
                "add shape mismatch: {:?} vs {:?}",
                self.shape, rhs.shape
            )));
        }
        let data = self
            .data
            .iter()
            .zip(&rhs.data)
            .map(|(a, b)| a + b)
            .collect();
        Tensor::new(self.shape.clone(), data)
    }

    pub fn add_inplace(&mut self, rhs: &Tensor) -> Result<()> {
        if self.shape != rhs.shape {
            return Err(Error::Tensor(format!(
                "add_inplace shape mismatch: {:?} vs {:?}",
                self.shape, rhs.shape
            )));
        }
        for (a, b) in self.data.iter_mut().zip(&rhs.data) {
            *a += b;
        }
        Ok(())
    }

    pub fn scale(&self, factor: f32) -> Tensor {
        self.map(|x| x * factor)
    }

    pub fn map<F: Fn(f32) -> f32>(&self, f: F) -> Tensor {
        Tensor {
            data: self.data.iter().map(|&x| f(x)).collect(),
            shape: self.shape.clone(),
        }
    }

    pub fn argmax(&self) -> Result<usize> {
        if self.data.is_empty() {
            return Err(Error::Tensor("argmax on an empty tensor".into()));
        }
        let mut best = 0usize;
        let mut best_value = self.data[0];
        for (i, &v) in self.data.iter().enumerate().skip(1) {
            if v > best_value {
                best = i;
                best_value = v;
            }
        }
        Ok(best)
    }

    pub fn max_abs_diff(&self, other: &Tensor) -> Result<f32> {
        if self.shape != other.shape {
            return Err(Error::Tensor(format!(
                "max_abs_diff shape mismatch: {:?} vs {:?}",
                self.shape, other.shape
            )));
        }
        let mut max_diff = 0.0f32;
        for (a, b) in self.data.iter().zip(&other.data) {
            let diff = (a - b).abs();
            if diff > max_diff {
                max_diff = diff;
            }
        }
        Ok(max_diff)
    }
}

pub fn numel(shape: &[usize]) -> Result<usize> {
    let mut n = 1usize;
    for &dim in shape {
        n = n
            .checked_mul(dim)
            .ok_or_else(|| Error::Tensor(format!("shape {shape:?} overflows usize")))?;
    }
    Ok(n)
}

pub fn dot(a: &[f32], b: &[f32]) -> Result<f32> {
    if a.len() != b.len() {
        return Err(Error::Tensor(format!(
            "dot product length mismatch: {} vs {}",
            a.len(),
            b.len()
        )));
    }
    Ok(dot_slices(a, b))
}

/// Dot product with eight independent accumulators.
///
/// A single accumulator creates a 128-deep floating-point dependency chain in
/// the Transformer projections and prevents the compiler from exploiting
/// instruction-level parallelism. Eight accumulators keep the FP pipelines busy
/// while preserving deterministic f32 accumulation order for a fixed length.
#[inline(always)]
pub fn dot_slices(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let len = a.len();
    let chunks = len / 8;
    let mut a0 = 0.0f32;
    let mut a1 = 0.0f32;
    let mut a2 = 0.0f32;
    let mut a3 = 0.0f32;
    let mut a4 = 0.0f32;
    let mut a5 = 0.0f32;
    let mut a6 = 0.0f32;
    let mut a7 = 0.0f32;
    for c in 0..chunks {
        let i = c * 8;
        a0 += a[i] * b[i];
        a1 += a[i + 1] * b[i + 1];
        a2 += a[i + 2] * b[i + 2];
        a3 += a[i + 3] * b[i + 3];
        a4 += a[i + 4] * b[i + 4];
        a5 += a[i + 5] * b[i + 5];
        a6 += a[i + 6] * b[i + 6];
        a7 += a[i + 7] * b[i + 7];
    }
    let mut sum = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    for i in chunks * 8..len {
        sum += a[i] * b[i];
    }
    sum
}

/// Row-wise softmax with max subtraction for numerical stability.
///
/// p[i,j] = exp(x[i,j] - max_j x[i,j]) / sum_j exp(x[i,j] - max_j x[i,j])
///
/// Masked attention entries are represented as -inf. If an entire row is -inf
/// (which should not happen for a real query token), the row becomes zeros
/// rather than NaN.
pub fn softmax_rows(x: &Tensor) -> Result<Tensor> {
    let (rows, cols) = x.require_2d("softmax_rows")?;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        let row = &x.data[r * cols..(r + 1) * cols];
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if max == f32::NEG_INFINITY {
            continue;
        }
        if !max.is_finite() {
            return Err(Error::Tensor(format!(
                "softmax row {r} contains a non-finite maximum"
            )));
        }
        let mut sum = 0.0f32;
        for (j, &v) in row.iter().enumerate() {
            let e = (v - max).exp();
            out[r * cols + j] = e;
            sum += e;
        }
        if sum == 0.0 || !sum.is_finite() {
            return Err(Error::Tensor(format!(
                "softmax row {r} has invalid normalizer {sum}"
            )));
        }
        let inv = 1.0 / sum;
        for j in 0..cols {
            out[r * cols + j] *= inv;
        }
    }
    Tensor::new(vec![rows, cols], out)
}

/// Layer normalization over the last dimension (one row per token).
///
/// PyTorch uses biased variance: var = (1/D) * sum((x - mean)^2), and the
/// default epsilon is 1e-5. Mean/variance are accumulated in f64 to reduce
/// cancellation error, then the normalized values are computed in f32.
pub fn layer_norm(x: &Tensor, weight: &Tensor, bias: &Tensor, eps: f32) -> Result<Tensor> {
    let (rows, dim) = x.require_2d("layer_norm input")?;
    if weight.shape != vec![dim] {
        return Err(Error::Tensor(format!(
            "layer_norm weight must have shape [{dim}], got {:?}",
            weight.shape
        )));
    }
    if bias.shape != vec![dim] {
        return Err(Error::Tensor(format!(
            "layer_norm bias must have shape [{dim}], got {:?}",
            bias.shape
        )));
    }

    let mut out = vec![0.0f32; rows * dim];
    for r in 0..rows {
        let row = &x.data[r * dim..(r + 1) * dim];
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
            out[r * dim + i] = normalized * weight.data[i] + bias.data[i];
        }
    }
    Tensor::new(vec![rows, dim], out)
}

/// Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2))).
pub fn gelu_scalar(x: f32) -> f32 {
    0.5 * x * (1.0 + libm::erff(x / std::f32::consts::SQRT_2))
}

pub fn gelu(x: &Tensor) -> Tensor {
    Tensor {
        data: x.data.iter().map(|&v| gelu_scalar(v)).collect(),
        shape: x.shape.clone(),
    }
}
