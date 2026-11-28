use std::path::Path;

use rhyme::config::RuntimeOptions;
use rhyme::inference::Engine;
use rhyme::retrieval::RetrievalConfig;
use rhyme::tokenizer::TruncationStrategy;

fn main() {
    let engine = Engine::load(
        Path::new("./artifacts"),
        RuntimeOptions::default(),
        TruncationStrategy::Suffix,
        RetrievalConfig::default(),
    )
    .unwrap();

    for (q, c) in [
        ("moon", "soon"),
        ("moon", "contrabassoon"),
        ("cat", "hat"),
        ("cat", "dog"),
        ("day", "way"),
    ] {
        let f = engine.tokenize_words(q, c).unwrap();
        let a = engine.model.forward(&f).unwrap();
        let b = engine.model.forward_batch(&[f.clone()]).unwrap().remove(0);
        let diff = a
            .probabilities
            .iter()
            .zip(&b.probabilities)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let cls_diff = a
            .cls
            .iter()
            .zip(&b.cls)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        println!(
            "{q:>5} {c:<15} len={:<2} ref={:?} batch={:?} prob_diff={diff:.6} cls_diff={cls_diff:.6}",
            f.length, a.probabilities, b.probabilities
        );
    }
}
