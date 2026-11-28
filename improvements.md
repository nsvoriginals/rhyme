# RhymeLM Improvements

A short record of how the RhymeLM Rust inference engine was reconstructed and
made fast, with before/after numbers from the benchmark files in `benchmarks/`.

**Headline:** end-to-end rhyme prediction went from **~1,985 ms to ~127 ms**
(**15.6x**) and batched forward throughput from **~113 to ~2,308 seq/s**
(**20.4x**) on the same 4-core Windows machine.

---

## 1. How the model was taken

The source checkpoint is `artifacts/rhymelm_v1.pt` (PyTorch, 1.19 MB). It is a
pickle containing a `model_state_dict`; `pt_dis.txt` is the pickle disassembly
used to recover the exact tensor names, dtypes and shapes without needing
PyTorch at runtime.

The weights were converted to `artifacts/model.safetensors` (F32,
1,183,756 bytes of tensor payload). `src/weights.rs` then declares every
expected tensor in `expected_shapes()` and validates the checkpoint strictly on
load: no missing tensors, no unexpected tensors, F32 only, exact shape, exact
byte length.

Recovered architecture (`artifacts/config.json`):

| Part | Shape / value |
|---|---|
| Token embedding | `[74, 128]` |
| Position embedding | `[32, 128]` |
| Segment embedding | `[2, 128]` |
| Encoder layers | 2 x pre-LN Transformer layer |
| Attention | 4 heads, `d_model = 128` |
| Feed-forward | `128 -> 256 -> 128`, GELU |
| Classifier | `128 -> 128` GELU `-> 3` |
| Classes | non-rhyme / near-rhyme / perfect-rhyme |
| Parameters | 295,939 (~1.13 MiB at f32) |

The runtime options are documented and validated too: pre-LN, LayerNorm eps
`1e-5`, exact GELU, suffix truncation.

## 2. How inference is constructed

1. **Lookup** the query word in the CMUdict lexicon
   (115,533 words, 124,996 pronunciations).
2. **Retrieve** phonetically plausible candidates from a rhyme index built at
   startup (~0.6 s). Candidate count is
   `clamp(top_k * 20, 100, 500)`.
3. **Tokenize** every `(query pronunciation, candidate pronunciation)` pair as
   `[CLS] q [SEP] c [SEP]`, padded to `max_len = 32`.
4. **Run one batched Transformer forward pass** over all pairs.
5. **Rank** by phonetic score and classifier probabilities, then truncate to
   `top_k`.

The old version did steps 1–3 the same way, but step 4 called the
single-sequence forward once per candidate. For `top_k = 10` that meant 200
separate forwards per request.

## 3. What changed

### 3.1 Faster dot product (`src/tensor.rs`)

The reference `dot_slices` now uses **eight independent f32 accumulators**
instead of one. A single accumulator creates a 128-deep floating-point
dependency chain in every projection; eight let the CPU keep several FP
pipelines busy.

Intermediate benchmark (`benchmarks/results_fastdot.json`):

| Scenario | Before | After dot fix |
|---|---:|---:|
| `forward_batch_1` | 8.698 ms | 6.084 ms |
| `forward_batch_10` | 88.324 ms | 61.781 ms |
| `end_to_end_predict` | 1,984.7 ms | 1,289.2 ms |

### 3.2 True batched forward (`src/batched.rs`)

The big win. `Model::forward_batch` no longer loops over sequences; it runs the
whole `[B, S]` batch through the network:

- `gemm` crate for the QKV, output, feed-forward and classifier projections.
- PyTorch `[out, in]` weight layout is consumed directly as `W^T` with swapped
  strides, so there is **no transpose copy**.
- Sequence length is shortened to the longest non-padding prefix in the batch
  (`s`), instead of always computing all 32 positions.
- Scratch buffers (`normed`, `qkv`, `attn`, `proj`, `ff1`, `ff2`) are allocated
  once per call and reused.
- Rayon parallelises GEMM above a work threshold, attention across the batch,
  and LayerNorm / bias / GELU / residual rows above size thresholds. Small work
  stays single-threaded to avoid waking the pool.
- The readable single-sequence path (`Model::forward`) is kept as the reference.

### 3.3 Correctness bug found and fixed

While validating the fast path, `src/bin/check.rs` showed that the batched
attention computed `softmax(QK^T / sqrt(d)) V` but **never applied the output
projection** (`out_proj.weight` / `out_proj.bias`). Probabilities differed from
the reference by up to **0.75**, and `moon` returned near-uniform scores.

`src/batched.rs` now applies `out_proj` after attention in both the pre-LN and
post-LN branches. The check binary reports `prob_diff` and `cls_diff` of about
**1e-6** across all test pairs. The fix costs roughly 20–25% of the batched
forward time, which is included in the "after" numbers below.

## 4. Before / after numbers

Machine: Windows, Intel Family 6 Model 58 (3rd-gen Core i5 class),
4 logical cores. Same artifacts and runtime options for every run.

| Scenario | Before | After | Speedup |
|---|---:|---:|---:|
| `forward_batch_1` | 8.698 ms | 1.247 ms | 7.0x |
| `forward_batch_10` | 88.324 ms | 4.332 ms | 20.4x |
| `forward_batch_50` | 437.920 ms | 31.503 ms | 13.9x |
| `forward_batch_100` | 910.332 ms | 51.311 ms | 17.7x |
| `end_to_end_predict` | 1,984.710 ms | 127.160 ms | 15.6x |
| Forward throughput (batch 10) | 113.2 seq/s | 2,308.2 seq/s | 20.4x |
| Candidate retrieval | 5.402 ms | 6.016 ms | ~unchanged |

Per-pair forward cost dropped from **~8.7 ms** to **~0.43 ms** at batch size 10.
Retrieval was never the bottleneck (~6 ms); the classifier forward pass was.

`top_k` still scales linearly because it changes the candidate count:

| top_k | candidates | retrieval | model forward | total |
|---:|---:|---:|---:|---:|
| 5 | 100 | ~6 ms | ~56 ms | ~66 ms |
| 10 | 200 | ~6 ms | ~114 ms | ~124 ms |
| 20 | 400 | ~6 ms | ~208 ms | ~220 ms |
| 50 | 500 | ~6 ms | ~274 ms | ~285 ms |

## 5. Reproduce

```bash
cargo build --release --bin rhyme

# correctness: batched vs reference single-sequence path
cargo run --release --bin check

# engine benchmark
./target/release/rhyme bench --iterations 20 --warmup 5 \
  --word moon --top-k 10 --output benchmarks/results_web_run.json

# web UI
./target/release/rhyme serve --bind 127.0.0.1:8099
```

Raw evidence lives in `benchmarks/results.json` (before),
`benchmarks/results_fastdot.json` (dot fix only), and
`benchmarks/results_web_run.json` (final batched path).
