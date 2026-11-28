use std::time::Instant;

use rhyme::tensor::{dot_slices, gelu, layer_norm, softmax_rows, Tensor};

fn bench<F: FnMut()>(name: &str, iterations: usize, mut f: F) {
    // Warm-up.
    for _ in 0..(iterations / 10).max(1) {
        f();
    }
    let start = Instant::now();
    for _ in 0..iterations {
        f();
    }
    let ms = start.elapsed().as_secs_f64() * 1000.0 / iterations as f64;
    println!("{name:40} {ms:9.4} ms/iter");
}

fn main() {
    let x = Tensor::new(vec![32, 128], vec![0.1; 32 * 128]).unwrap();
    let w = Tensor::new(vec![384, 128], vec![0.01; 384 * 128]).unwrap();
    let b = Tensor::new(vec![384], vec![0.0; 384]).unwrap();
    let g = Tensor::new(vec![32, 256], vec![0.5; 32 * 256]).unwrap();
    let s = Tensor::new(vec![32, 32], vec![0.1; 32 * 32]).unwrap();
    let ln_w = Tensor::new(vec![128], vec![1.0; 128]).unwrap();
    let ln_b = Tensor::new(vec![128], vec![0.0; 128]).unwrap();
    let a = vec![0.1f32; 128];
    let c = vec![0.2f32; 128];

    bench("linear 32x384x128", 2_000, || {
        let _ = x.linear(&w, &b).unwrap();
    });
    bench("gelu 32x256", 2_000, || {
        let _ = gelu(&g);
    });
    bench("softmax 32x32", 2_000, || {
        let _ = softmax_rows(&s).unwrap();
    });
    bench("layer_norm 32x128", 2_000, || {
        let _ = layer_norm(&x, &ln_w, &ln_b, 1e-5).unwrap();
    });
    bench("dot 128", 200_000, || {
        let _ = dot_slices(&a, &c);
    });
}
