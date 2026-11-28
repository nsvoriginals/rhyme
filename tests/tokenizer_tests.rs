use std::path::PathBuf;

use rhyme::config::Config;
use rhyme::tokenizer::{Tokenizer, TruncationStrategy, Vocabulary};

fn artifacts() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("artifacts")
}

fn tokenizer() -> Tokenizer {
    let config = Config::load(&artifacts().join("config.json")).unwrap();
    let vocab = Vocabulary::load(&artifacts().join("vocab.json"), &config).unwrap();
    Tokenizer::new(vocab, config.max_len, TruncationStrategy::Suffix).unwrap()
}

#[test]
fn special_ids_match_config() {
    let config = Config::load(&artifacts().join("config.json")).unwrap();
    let vocab = Vocabulary::load(&artifacts().join("vocab.json"), &config).unwrap();
    assert_eq!(vocab.id("<PAD>"), config.pad_id);
    assert_eq!(vocab.id("<CLS>"), config.cls_id);
    assert_eq!(vocab.id("<SEP>"), config.sep_id);
    assert_eq!(vocab.id("<UNK>"), config.unk_id);
    assert_eq!(vocab.id("UW1"), 68);
    assert_eq!(vocab.len(), 74);
}

#[test]
fn encodes_expected_pair_layout() {
    let tok = tokenizer();
    let q = vec!["M".to_string(), "UW1".to_string(), "N".to_string()];
    let c = vec!["S".to_string(), "UW1".to_string(), "N".to_string()];
    let f = tok.encode_pair(&q, &c).unwrap();

    assert_eq!(f.length, 9);
    assert_eq!(f.input_ids.len(), 32);
    assert_eq!(f.segment_ids.len(), 32);
    assert_eq!(f.attention_mask.len(), 32);
    assert_eq!(f.input_ids[0], 1); // CLS
    assert_eq!(f.input_ids[4], 2); // SEP
    assert_eq!(f.input_ids[8], 2); // SEP
    assert_eq!(&f.segment_ids[..9], &[0, 0, 0, 0, 0, 1, 1, 1, 1]);
    assert_eq!(&f.attention_mask[..9], &[1; 9]);
    assert!(f.attention_mask[9..].iter().all(|&m| m == 0));
    assert!(f.input_ids[9..].iter().all(|&id| id == 0));
    assert_eq!(f.query_tokens_used, 3);
    assert_eq!(f.candidate_tokens_used, 3);
}

#[test]
fn unknown_phone_maps_to_unk() {
    let tok = tokenizer();
    let f = tok
        .encode_pair(&["NOT_A_PHONE".to_string()], &["N".to_string()])
        .unwrap();
    assert_eq!(f.input_ids[1], 3); // UNK
}

#[test]
fn long_pairs_are_truncated_to_max_len() {
    let tok = tokenizer();
    let q: Vec<String> = (0..40).map(|i| if i == 39 { "N" } else { "M" }.to_string()).collect();
    let c: Vec<String> = (0..40).map(|i| if i == 39 { "N" } else { "S" }.to_string()).collect();
    let f = tok.encode_pair(&q, &c).unwrap();
    assert_eq!(f.input_ids.len(), 32);
    assert_eq!(f.length, 32);
    assert!(f.query_tokens_dropped > 0);
    assert!(f.candidate_tokens_dropped > 0);
    assert_eq!(
        f.query_tokens_used + f.candidate_tokens_used + 3,
        tok.max_len()
    );
    // Suffix strategy keeps the final phone on both sides.
    let decoded = tok.decode(&f);
    assert_eq!(decoded[decoded.len() - 2], "N");
}

#[test]
fn prefix_strategy_is_available_for_comparison() {
    let config = Config::load(&artifacts().join("config.json")).unwrap();
    let vocab = Vocabulary::load(&artifacts().join("vocab.json"), &config).unwrap();
    let tok = Tokenizer::new(vocab, 8, TruncationStrategy::Prefix).unwrap();
    let q = vec!["M".to_string(), "UW1".to_string(), "N".to_string()];
    let c = vec!["S".to_string(), "UW1".to_string(), "N".to_string()];
    let f = tok.encode_pair(&q, &c).unwrap();
    assert_eq!(f.length, 8);
    assert_eq!(f.query_tokens_used, 2);
    assert_eq!(f.candidate_tokens_used, 3);
}
