use serde::Serialize;
use std::path::PathBuf;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::config::RuntimeOptions;
use crate::inference::{Engine, LoadReport};
use crate::retrieval::RetrievalConfig;
use crate::tokenizer::InputFeatures;
use crate::{Error, Result};

#[derive(Debug, Clone)]
pub struct BenchConfig {
    pub iterations: usize,
    pub warmup: usize,
    pub word: String,
    pub top_k: usize,
    pub output: PathBuf,
}

impl Default for BenchConfig {
    fn default() -> Self {
        Self {
            iterations: 50,
            warmup: 5,
            word: "moon".to_string(),
            top_k: 10,
            output: PathBuf::from("benchmarks/results.json"),
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct LatencyStats {
    pub count: usize,
    pub mean_ms: f64,
    pub p50_ms: f64,
    pub p95_ms: f64,
    pub p99_ms: f64,
    pub min_ms: f64,
    pub max_ms: f64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ScenarioReport {
    pub name: String,
    pub batch_size: Option<usize>,
    pub units_per_iteration: usize,
    pub latency: LatencyStats,
    pub iterations_per_sec: f64,
    pub units_per_sec: f64,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct MachineInfo {
    pub os: String,
    pub arch: String,
    pub cpu: String,
    pub available_parallelism: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct RuntimeInfo {
    pub artifact_dir: String,
    pub norm_first: bool,
    pub layernorm_eps: f32,
    pub classifier_activation: String,
    pub truncation: String,
    pub benchmark_word: String,
    pub top_k: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct BenchmarkReport {
    pub generated_at_unix_s: u64,
    pub machine: MachineInfo,
    pub runtime: RuntimeInfo,
    pub load: LoadReport,
    pub reload_ms: f64,
    pub peak_working_set_bytes: Option<u64>,
    pub scenarios: Vec<ScenarioReport>,
    pub notes: Vec<String>,
}

pub fn run(engine: &Engine, config: &BenchConfig) -> Result<BenchmarkReport> {
    if config.iterations == 0 {
        return Err(Error::InvalidInput(
            "benchmark iterations must be greater than zero".into(),
        ));
    }
    if config.top_k == 0 {
        return Err(Error::InvalidInput(
            "benchmark top_k must be greater than zero".into(),
        ));
    }

    // Cold-ish load measurement: a fresh Engine, separate from the one already
    // held by the caller. The initial load duration is in engine.report.
    let reload_start = Instant::now();
    let reloaded = Engine::load(
        &engine.artifact_dir,
        RuntimeOptions {
            norm_first: engine.model.options.norm_first,
            layernorm_eps: engine.model.options.layernorm_eps,
            classifier_activation: engine.model.options.classifier_activation,
        },
        engine.tokenizer.truncation(),
        engine.retrieval,
    )?;
    let reload_ms = elapsed_ms(reload_start);
    drop(reloaded);

    let retrieval_config = RetrievalConfig {
        max_candidates: (config.top_k.saturating_mul(20)).clamp(100, 500),
        ..engine.retrieval
    };
    let retrieved = engine
        .index
        .retrieve(&engine.lexicon, &config.word, &retrieval_config)?;
    if retrieved.candidates.is_empty() {
        return Err(Error::Model(format!(
            "benchmark word '{}' produced no candidates",
            config.word
        )));
    }

    let mut pairs: Vec<(Vec<String>, Vec<String>)> = Vec::new();
    for candidate in &retrieved.candidates {
        let q = &retrieved.query_pronunciations[candidate.query_pron_idx];
        let c = &engine.lexicon.pronunciations(candidate.word_id)[candidate.candidate_pron_idx];
        pairs.push((q.phones.clone(), c.phones.clone()));
    }

    let mut scenarios = Vec::new();

    // 1. Tokenization of one pair.
    let (q0, c0) = &pairs[0];
    let tokenize_samples = measure(config.iterations, config.warmup, || {
        let _ = engine.tokenizer.encode_pair(q0, c0)?;
        Ok(())
    })?;
    scenarios.push(scenario(
        "tokenize_pair",
        None,
        1,
        tokenize_samples,
        "One [CLS] q [SEP] c [SEP] tokenization + padding.",
    ));

    // 2. Candidate retrieval.
    let retrieval_samples = measure(config.iterations, config.warmup, || {
        let _ = engine
            .index
            .retrieve(&engine.lexicon, &config.word, &retrieval_config)?;
        Ok(())
    })?;
    scenarios.push(scenario(
        "candidate_retrieval",
        None,
        1,
        retrieval_samples,
        "Phonetic index lookup and near-rhyme scoring for one query word.",
    ));

    // 3. Full-ish retrieval: scan every sampled bucket without truncating the
    // candidate pool. This is intentionally more expensive than serving.
    let full_config = RetrievalConfig {
        max_candidates: 1_000,
        max_scan_per_index: usize::MAX,
        min_phonetic_score: 0.0,
    };
    // The unsampled scan is intentionally expensive; cap its sample count so
    // the benchmark stays practical on a 3rd-gen i5 while still reporting a
    // distribution. The report notes the reduced sample count.
    let full_iterations = config.iterations.min(10);
    let full_warmup = config.warmup.min(2);
    let full_retrieval_samples = measure(full_iterations, full_warmup, || {
        let _ = engine
            .index
            .retrieve(&engine.lexicon, &config.word, &full_config)?;
        Ok(())
    })?;
    scenarios.push(scenario(
        "full_candidate_retrieval",
        None,
        1,
        full_retrieval_samples,
        "Unsampled bucket scan with max_candidates=1000 and min score 0; sample count capped at 10.",
    ));

    // 4. Forward pass for several batch sizes.
    for batch_size in [1usize, 10, 50, 100] {
        let features = build_batch_features(engine, &pairs, batch_size)?;
        let samples = measure(config.iterations, config.warmup, || {
            let _ = engine.model.forward_batch(&features)?;
            Ok(())
        })?;
        scenarios.push(scenario(
            &format!("forward_batch_{batch_size}"),
            Some(batch_size),
            batch_size,
            samples,
            "Model forward pass; baseline forward_batch loops over sequences.",
        ));
    }

    // 5. End-to-end prediction.
    let e2e_samples = measure(config.iterations, config.warmup, || {
        let _ = engine.predict_rhymes(&config.word, config.top_k, false)?;
        Ok(())
    })?;
    scenarios.push(scenario(
        "end_to_end_predict",
        None,
        1,
        e2e_samples,
        "Retrieval + tokenization + forward + ranking for one query.",
    ));

    let report = BenchmarkReport {
        generated_at_unix_s: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        machine: machine_info(),
        runtime: RuntimeInfo {
            artifact_dir: engine.artifact_dir.display().to_string(),
            norm_first: engine.model.options.norm_first,
            layernorm_eps: engine.model.options.layernorm_eps,
            classifier_activation: format!("{:?}", engine.model.options.classifier_activation),
            truncation: format!("{:?}", engine.tokenizer.truncation()),
            benchmark_word: config.word.clone(),
            top_k: config.top_k,
        },
        load: engine.report.clone(),
        reload_ms,
        peak_working_set_bytes: peak_working_set_bytes(),
        scenarios,
        notes: vec![
            "All timings are wall-clock measurements from std::time::Instant.".into(),
            "Warm-up iterations are excluded from the reported samples.".into(),
            "forward_batch is a loop over single-sequence forwards in this baseline.".into(),
            "Percentiles use nearest-rank on sorted samples.".into(),
            "Peak working set is process-wide, not model-only.".into(),
        ],
    };

    if let Some(parent) = config.output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|source| Error::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
    }
    let json = serde_json::to_string_pretty(&report)
        .map_err(|e| Error::Model(format!("failed to serialize benchmark report: {e}")))?;
    std::fs::write(&config.output, json).map_err(|source| Error::Io {
        path: config.output.clone(),
        source,
    })?;

    Ok(report)
}

fn build_batch_features(
    engine: &Engine,
    pairs: &[(Vec<String>, Vec<String>)],
    batch_size: usize,
) -> Result<Vec<InputFeatures>> {
    if pairs.is_empty() {
        return Err(Error::Model("cannot build a batch from zero pairs".into()));
    }
    let mut out = Vec::with_capacity(batch_size);
    for i in 0..batch_size {
        let (q, c) = &pairs[i % pairs.len()];
        out.push(engine.tokenizer.encode_pair(q, c)?);
    }
    Ok(out)
}

fn measure<F>(iterations: usize, warmup: usize, mut f: F) -> Result<Vec<f64>>
where
    F: FnMut() -> Result<()>,
{
    for _ in 0..warmup {
        f()?;
    }
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        f()?;
        samples.push(elapsed_ms(start));
    }
    Ok(samples)
}

fn scenario(
    name: &str,
    batch_size: Option<usize>,
    units_per_iteration: usize,
    mut samples: Vec<f64>,
    notes: &str,
) -> ScenarioReport {
    let latency = latency_stats(&mut samples);
    let iterations_per_sec = if latency.mean_ms > 0.0 {
        1_000.0 / latency.mean_ms
    } else {
        0.0
    };
    ScenarioReport {
        name: name.to_string(),
        batch_size,
        units_per_iteration,
        latency,
        iterations_per_sec,
        units_per_sec: iterations_per_sec * units_per_iteration as f64,
        notes: notes.to_string(),
    }
}

fn latency_stats(samples: &mut [f64]) -> LatencyStats {
    if samples.is_empty() {
        return LatencyStats {
            count: 0,
            mean_ms: 0.0,
            p50_ms: 0.0,
            p95_ms: 0.0,
            p99_ms: 0.0,
            min_ms: 0.0,
            max_ms: 0.0,
        };
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mean = samples.iter().sum::<f64>() / samples.len() as f64;
    LatencyStats {
        count: samples.len(),
        mean_ms: mean,
        p50_ms: percentile(samples, 50.0),
        p95_ms: percentile(samples, 95.0),
        p99_ms: percentile(samples, 99.0),
        min_ms: samples[0],
        max_ms: samples[samples.len() - 1],
    }
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1_000.0
}

fn machine_info() -> MachineInfo {
    MachineInfo {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu: std::env::var("PROCESSOR_IDENTIFIER").unwrap_or_else(|_| "unknown".to_string()),
        available_parallelism: std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1),
    }
}

#[cfg(windows)]
fn peak_working_set_bytes() -> Option<u64> {
    use std::ffi::c_void;

    #[repr(C)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
    }
    #[link(name = "psapi")]
    extern "system" {
        fn GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
    }

    let mut counters = ProcessMemoryCounters {
        cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
        page_fault_count: 0,
        peak_working_set_size: 0,
        working_set_size: 0,
        quota_peak_paged_pool_usage: 0,
        quota_paged_pool_usage: 0,
        quota_peak_non_paged_pool_usage: 0,
        quota_non_paged_pool_usage: 0,
        pagefile_usage: 0,
        peak_pagefile_usage: 0,
    };
    // SAFETY: the handle is the current process pseudo-handle, and the counters
    // struct is a valid, correctly sized PROCESS_MEMORY_COUNTERS layout.
    let ok = unsafe {
        GetProcessMemoryInfo(
            GetCurrentProcess(),
            &mut counters,
            std::mem::size_of::<ProcessMemoryCounters>() as u32,
        )
    };
    if ok != 0 {
        Some(counters.peak_working_set_size as u64)
    } else {
        None
    }
}

#[cfg(not(windows))]
fn peak_working_set_bytes() -> Option<u64> {
    None
}
