use rhyme::tensor::{
    dot, gelu, gelu_scalar, layer_norm, softmax_rows, Tensor,
};

fn approx(a: f32, b: f32, tol: f32) {
    assert!((a - b).abs() <= tol, "expected {b}, got {a} (tol {tol})");
}

#[test]
fn matmul_hand_calculated() {
    let a = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let b = Tensor::new(vec![2, 2], vec![5.0, 6.0, 7.0, 8.0]).unwrap();
    let c = a.matmul(&b).unwrap();
    assert_eq!(c.shape(), &[2, 2]);
    assert_eq!(c.data(), &[19.0, 22.0, 43.0, 50.0]);
}

#[test]
fn linear_uses_pytorch_weight_layout() {
    // W is [out, in]. With x=[1,1], bias=[0.5,-0.5]:
    // y0 = 1*1 + 1*2 + 0.5 = 3.5
    // y1 = 1*3 + 1*4 - 0.5 = 6.5
    let x = Tensor::new(vec![1, 2], vec![1.0, 1.0]).unwrap();
    let w = Tensor::new(vec![2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let b = Tensor::new(vec![2], vec![0.5, -0.5]).unwrap();
    let y = x.linear(&w, &b).unwrap();
    assert_eq!(y.data(), &[3.5, 6.5]);
}

#[test]
fn dot_product_hand_calculated() {
    approx(dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]).unwrap(), 32.0, 1e-6);
}

#[test]
fn softmax_hand_calculated() {
    let x = Tensor::new(vec![1, 3], vec![1.0, 2.0, 3.0]).unwrap();
    let p = softmax_rows(&x).unwrap();
    approx(p.data()[0], 0.090_030_57, 1e-6);
    approx(p.data()[1], 0.244_728_47, 1e-6);
    approx(p.data()[2], 0.665_240_96, 1e-6);
    approx(p.data().iter().sum::<f32>(), 1.0, 1e-6);
}

#[test]
fn softmax_masks_negative_infinity() {
    let x = Tensor::new(
        vec![1, 3],
        vec![1.0, f32::NEG_INFINITY, 3.0],
    )
    .unwrap();
    let p = softmax_rows(&x).unwrap();
    assert_eq!(p.data()[1], 0.0);
    approx(p.data()[0] + p.data()[2], 1.0, 1e-6);
}

#[test]
fn layer_norm_hand_calculated() {
    let x = Tensor::new(vec![1, 3], vec![1.0, 2.0, 3.0]).unwrap();
    let w = Tensor::new(vec![3], vec![1.0, 1.0, 1.0]).unwrap();
    let b = Tensor::new(vec![3], vec![0.0, 0.0, 0.0]).unwrap();
    let y = layer_norm(&x, &w, &b, 0.0).unwrap();
    // mean=2, biased variance=2/3, std=sqrt(2/3)
    let expected = 1.0 / (2.0f32 / 3.0).sqrt();
    approx(y.data()[0], -expected, 1e-5);
    approx(y.data()[1], 0.0, 1e-6);
    approx(y.data()[2], expected, 1e-5);
}

#[test]
fn gelu_hand_calculated() {
    approx(gelu_scalar(0.0), 0.0, 1e-6);
    approx(gelu_scalar(1.0), 0.841_344_75, 1e-5);
    approx(gelu_scalar(-1.0), -0.158_655_25, 1e-5);
    let x = Tensor::new(vec![1, 2], vec![1.0, -1.0]).unwrap();
    let y = gelu(&x);
    approx(y.data()[0], 0.841_344_75, 1e-5);
    approx(y.data()[1], -0.158_655_25, 1e-5);
}

#[test]
fn indexing_and_transpose() {
    let mut t = Tensor::new(vec![2, 3], vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
    approx(t.get(&[0, 2]).unwrap(), 3.0, 1e-6);
    approx(t.get(&[1, 0]).unwrap(), 4.0, 1e-6);
    t.set(&[1, 2], 9.0).unwrap();
    approx(t.get(&[1, 2]).unwrap(), 9.0, 1e-6);

    let tr = t.transpose2d().unwrap();
    assert_eq!(tr.shape(), &[3, 2]);
    approx(tr.get(&[2, 1]).unwrap(), 9.0, 1e-6);
    assert!(t.get(&[2, 0]).is_err());
}

#[test]
fn add_and_max_abs_diff() {
    let a = Tensor::new(vec![2], vec![1.0, 2.0]).unwrap();
    let b = Tensor::new(vec![2], vec![0.5, 0.25]).unwrap();
    let c = a.add(&b).unwrap();
    approx(c.data()[0], 1.5, 1e-6);
    approx(c.data()[1], 2.25, 1e-6);
    approx(a.max_abs_diff(&c).unwrap(), 0.5, 1e-6);
}
