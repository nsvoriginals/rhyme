use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::Arc;

use rhyme::benchmark::{self, BenchConfig};
use rhyme::config::{ClassifierActivation, RuntimeOptions};
use rhyme::inference::Engine;
use rhyme::retrieval::RetrievalConfig;
use rhyme::tokenizer::TruncationStrategy;
use rhyme::{Error, Result};

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        std::process::exit(1);
    }
}

fn run() -> Result<()> {
    let mut raw = std::env::args().skip(1);
    let command = raw.next().ok_or_else(usage)?;
    let rest: Vec<String> = raw.collect();
    let args = Args::parse(&rest)?;

    match command.as_str() {
        "predict" => cmd_predict(&args),
        "score" => cmd_score(&args),
        "tokenize" => cmd_tokenize(&args),
        "inspect" => cmd_inspect(&args),
        "bench" => cmd_bench(&args),
        "serve" => cmd_serve(&args),
        "help" | "--help" | "-h" => {
            print_usage();
            Ok(())
        }
        other => Err(Error::InvalidInput(format!(
            "unknown command '{other}'\n\n{}",
            usage_text()
        ))),
    }
}

fn cmd_predict(args: &Args) -> Result<()> {
    let word = args
        .positional(0)
        .ok_or_else(|| Error::InvalidInput("predict requires a word".into()))?;
    let top_k = parse_usize(args.value("top-k"), 10, "top-k")?;
    let engine = load_engine(args)?;
    let response = engine.predict_rhymes(word, top_k, args.flag("debug"))?;
    println!(
        "{}",
        serde_json::to_string_pretty(&response)
            .map_err(|e| Error::Model(format!("failed to serialize prediction: {e}")))?
    );
    Ok(())
}

fn cmd_score(args: &Args) -> Result<()> {
    let query = args
        .positional(0)
        .ok_or_else(|| Error::InvalidInput("score requires a query word".into()))?;
    let candidate = args
        .positional(1)
        .ok_or_else(|| Error::InvalidInput("score requires a candidate word".into()))?;
    let engine = load_engine(args)?;
    let features = engine.tokenize_words(query, candidate)?;
    let output = engine.model.forward(&features)?;
    let value = serde_json::json!({
        "query": query,
        "candidate": candidate,
        "logits": output.logits,
        "probabilities": {
            "non_rhyme": output.probabilities[0],
            "near_rhyme": output.probabilities[1],
            "perfect_rhyme": output.probabilities[2],
        },
        "argmax": output.logits.iter().enumerate().max_by(|a, b| a.1.partial_cmp(b.1).unwrap()).map(|(i, _)| i),
        "decoded_tokens": engine.tokenizer.decode(&features),
        "truncation": {
            "query_used": features.query_tokens_used,
            "candidate_used": features.candidate_tokens_used,
            "query_dropped": features.query_tokens_dropped,
            "candidate_dropped": features.candidate_tokens_dropped,
        },
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&value)
            .map_err(|e| Error::Model(format!("failed to serialize score: {e}")))?
    );
    Ok(())
}

fn cmd_tokenize(args: &Args) -> Result<()> {
    let query = args
        .positional(0)
        .ok_or_else(|| Error::InvalidInput("tokenize requires a query word".into()))?;
    let candidate = args
        .positional(1)
        .ok_or_else(|| Error::InvalidInput("tokenize requires a candidate word".into()))?;
    let engine = load_engine(args)?;
    let features = engine.tokenize_words(query, candidate)?;
    let decoded = engine.tokenizer.decode(&features);
    let value = serde_json::json!({
        "query": query,
        "candidate": candidate,
        "input_ids": features.input_ids,
        "segment_ids": features.segment_ids,
        "attention_mask": features.attention_mask,
        "decoded_tokens": decoded,
        "length": features.length,
        "query_tokens_used": features.query_tokens_used,
        "candidate_tokens_used": features.candidate_tokens_used,
        "query_tokens_dropped": features.query_tokens_dropped,
        "candidate_tokens_dropped": features.candidate_tokens_dropped,
        "truncation": format!("{:?}", engine.tokenizer.truncation()).to_lowercase(),
    });
    println!(
        "{}",
        serde_json::to_string_pretty(&value)
            .map_err(|e| Error::Model(format!("failed to serialize tokenization: {e}")))?
    );
    Ok(())
}

fn cmd_inspect(args: &Args) -> Result<()> {
    let engine = load_engine(args)?;
    let weights = engine.weights_report()?;
    if args.flag("json") {
        let value = serde_json::json!({
            "config": engine.config,
            "load": engine.report,
            "weights": weights,
        });
        println!(
            "{}",
            serde_json::to_string_pretty(&value)
                .map_err(|e| Error::Model(format!("failed to serialize inspection: {e}")))?
        );
        return Ok(());
    }

    println!("RhymeLM architecture reconstruction");
    println!("-----------------------------------");
    println!("architecture      : {}", engine.config.architecture);
    println!("d_model           : {}", engine.config.d_model);
    println!("n_heads           : {}", engine.config.n_heads);
    println!("num_layers        : {}", engine.config.num_layers);
    println!("d_ff              : {}", engine.config.d_ff);
    println!("num_classes       : {}", engine.config.num_classes);
    println!("max_len           : {}", engine.config.max_len);
    println!("vocab_size        : {}", engine.config.vocab_size);
    println!("dropout (train)   : {}", engine.config.dropout);
    println!(
        "best_val_accuracy : {:.6}",
        engine.config.best_val_accuracy
    );
    println!();
    println!("Load timings (ms)");
    println!("  config   : {:.3}", engine.report.config_ms);
    println!("  vocab    : {:.3}", engine.report.vocab_ms);
    println!("  lexicon  : {:.3}", engine.report.lexicon_ms);
    println!("  weights  : {:.3}", engine.report.weights_ms);
    println!("  indexes  : {:.3}", engine.report.index_ms);
    println!("  total    : {:.3}", engine.report.total_ms);
    println!();
    println!(
        "Parameters: {} ({:.3} MiB at f32)",
        weights.parameter_count,
        weights.weight_bytes as f64 / (1024.0 * 1024.0)
    );
    println!(
        "Safetensors file: {} bytes; tensor payload: {} bytes",
        weights.file_bytes, weights.weight_bytes
    );
    println!();
    println!("{:<55} {:<18} {:>10} {:>10}", "tensor", "shape", "numel", "bytes");
    for t in &weights.tensors {
        println!(
            "{:<55} {:<18} {:>10} {:>10}",
            t.name,
            format!("{:?}", t.shape),
            t.numel,
            t.bytes
        );
    }
    Ok(())
}

fn cmd_bench(args: &Args) -> Result<()> {
    let iterations = parse_usize(args.value("iterations"), 50, "iterations")?;
    let warmup = parse_usize(args.value("warmup"), 5, "warmup")?;
    let top_k = parse_usize(args.value("top-k"), 10, "top-k")?;
    let word = args.value("word").unwrap_or("moon").to_string();
    let output = PathBuf::from(
        args.value("output")
            .unwrap_or("benchmarks/results.json"),
    );

    let engine = load_engine(args)?;
    let config = BenchConfig {
        iterations,
        warmup,
        word,
        top_k,
        output: output.clone(),
    };
    let report = benchmark::run(&engine, &config)?;

    println!("Benchmark complete: {}", output.display());
    println!(
        "Cold reload: {:.3} ms; peak working set: {}",
        report.reload_ms,
        report
            .peak_working_set_bytes
            .map(|b| format!("{:.1} MiB", b as f64 / (1024.0 * 1024.0)))
            .unwrap_or_else(|| "unavailable".to_string())
    );
    println!();
    println!(
        "{:<28} {:>10} {:>10} {:>10} {:>10} {:>12}",
        "scenario", "mean ms", "p50 ms", "p95 ms", "p99 ms", "units/sec"
    );
    for s in &report.scenarios {
        println!(
            "{:<28} {:>10.3} {:>10.3} {:>10.3} {:>10.3} {:>12.1}",
            s.name,
            s.latency.mean_ms,
            s.latency.p50_ms,
            s.latency.p95_ms,
            s.latency.p99_ms,
            s.units_per_sec
        );
    }
    Ok(())
}

fn cmd_serve(args: &Args) -> Result<()> {
    let bind = args.value("bind").unwrap_or("127.0.0.1:8080").to_string();
    let engine = Arc::new(load_engine(args)?);
    if args.flag("open") {
        let url = format!("http://{bind}");
        #[cfg(windows)]
        {
            let _ = std::process::Command::new("cmd")
                .args(["/C", "start", "", &url])
                .spawn();
        }
        #[cfg(not(windows))]
        {
            let _ = std::process::Command::new("xdg-open").arg(&url).spawn();
        }
    }
    rhyme::server::serve(engine, &bind)
}

fn load_engine(args: &Args) -> Result<Engine> {
    let artifact_dir = PathBuf::from(args.value("artifacts").unwrap_or("./artifacts"));
    let classifier_activation = match args.value("classifier").unwrap_or("gelu") {
        "gelu" => ClassifierActivation::Gelu,
        "relu" => ClassifierActivation::Relu,
        "tanh" => ClassifierActivation::Tanh,
        "none" | "identity" => ClassifierActivation::Identity,
        other => {
            return Err(Error::InvalidInput(format!(
                "unknown classifier activation '{other}' (expected gelu, relu, tanh, none)"
            )))
        }
    };
    let options = RuntimeOptions {
        norm_first: !args.flag("post-norm"),
        layernorm_eps: parse_f32(args.value("eps"), 1e-5, "eps")?,
        classifier_activation,
    };
    let truncation = match args.value("truncation").unwrap_or("suffix") {
        "suffix" => TruncationStrategy::Suffix,
        "prefix" => TruncationStrategy::Prefix,
        other => {
            return Err(Error::InvalidInput(format!(
                "unknown truncation strategy '{other}' (expected suffix or prefix)"
            )))
        }
    };
    Engine::load(
        &artifact_dir,
        options,
        truncation,
        RetrievalConfig::default(),
    )
}

fn parse_usize(value: Option<&str>, default: usize, name: &str) -> Result<usize> {
    match value {
        None => Ok(default),
        Some(v) => v
            .parse::<usize>()
            .map_err(|_| Error::InvalidInput(format!("invalid --{name} value '{v}'"))),
    }
}

fn parse_f32(value: Option<&str>, default: f32, name: &str) -> Result<f32> {
    match value {
        None => Ok(default),
        Some(v) => v
            .parse::<f32>()
            .map_err(|_| Error::InvalidInput(format!("invalid --{name} value '{v}'"))),
    }
}

fn usage() -> Error {
    Error::InvalidInput(usage_text())
}

fn usage_text() -> String {
    r#"usage:
  rhyme predict <word> [--top-k N] [--debug] [--artifacts DIR]
  rhyme score <query> <candidate> [--artifacts DIR]
  rhyme tokenize <query> <candidate> [--artifacts DIR]
  rhyme inspect [--json] [--artifacts DIR]
  rhyme bench [--iterations N] [--warmup N] [--word WORD] [--top-k N]
              [--output FILE] [--artifacts DIR]
  rhyme serve [--bind 127.0.0.1:8080] [--open] [--artifacts DIR]

runtime assumptions / experiment flags:
  --truncation suffix|prefix   pair truncation strategy (default: suffix)
  --post-norm                  use post-LN instead of the documented pre-LN
  --eps FLOAT                  LayerNorm epsilon (default: 1e-5)
  --classifier gelu|relu|tanh|none   classifier hidden activation (default: gelu)

defaults:
  --artifacts ./artifacts
  --top-k 10
  --iterations 50
  --warmup 5
  --output benchmarks/results.json"#
        .to_string()
}

fn print_usage() {
    println!("{}", usage_text());
}

struct Args {
    positionals: Vec<String>,
    flags: HashSet<String>,
    values: HashMap<String, String>,
}

impl Args {
    fn parse(args: &[String]) -> Result<Self> {
        let mut positionals = Vec::new();
        let mut flags = HashSet::new();
        let mut values = HashMap::new();
        let mut i = 0usize;
        while i < args.len() {
            let arg = &args[i];
            if let Some(key) = arg.strip_prefix("--") {
                if let Some((k, v)) = key.split_once('=') {
                    values.insert(k.to_string(), v.to_string());
                } else if i + 1 < args.len() && !args[i + 1].starts_with("--") {
                    values.insert(key.to_string(), args[i + 1].clone());
                    i += 1;
                } else {
                    flags.insert(key.to_string());
                }
            } else {
                positionals.push(arg.clone());
            }
            i += 1;
        }
        Ok(Self {
            positionals,
            flags,
            values,
        })
    }

    fn positional(&self, index: usize) -> Option<&str> {
        self.positionals.get(index).map(String::as_str)
    }

    fn flag(&self, name: &str) -> bool {
        self.flags.contains(name)
    }

    fn value(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(String::as_str)
    }
}
