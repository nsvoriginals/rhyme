# rhyme

RhymeLM is a from-scratch Rust CPU inference engine for a small Transformer
rhyme classifier. It loads a PyTorch checkpoint converted to `safetensors`,
builds a phonetic index from CMUdict, and serves a web UI and JSON API with no
Python or PyTorch at inference time.

- 295,939 parameters, 2-layer pre-LN Transformer (`d_model=128`, 4 heads)
- 115,533 words / 124,996 pronunciations from CMUdict
- ~127 ms end-to-end for `top_k=10` on a 4-core desktop
- See [`improvements.md`](improvements.md) for the before/after breakdown

## Quick start

```bash
cargo build --release --bin rhyme

# web UI + API on http://127.0.0.1:8080
./target/release/rhyme serve --open

# or a different port
./target/release/rhyme serve --bind 127.0.0.1:8099
```

## CLI

```bash
rhyme predict moon --top-k 10 --debug
rhyme score moon soon
rhyme tokenize moon soon
rhyme inspect
rhyme bench --iterations 20 --warmup 5 --word moon --top-k 10
rhyme serve --bind 0.0.0.0:8080
```

## API

```bash
curl -s http://127.0.0.1:8080/api/health
curl -s -X POST http://127.0.0.1:8080/api/predict \
  -H 'Content-Type: application/json' \
  -d '{"word":"moon","top_k":10,"debug":true}'
```

## Docker

```bash
docker build -t rhyme-web .
docker run --rm -p 8080:8080 -e PORT=8080 rhyme-web
```

The container listens on `0.0.0.0:$PORT` and embeds `web/index.html` in the
binary. See [`DEPLOY.md`](DEPLOY.md) for free-tier hosting options and measured
memory/CPU requirements.

## Tests and validation

```bash
cargo test
cargo run --release --bin check   # batched vs reference forward, ~1e-6 diff
```

## License

MIT
