# Deploying RhymeLM

The app is a single Rust binary plus the `artifacts/` directory (model,
vocab, CMUdict). It listens on `0.0.0.0:$PORT` in the container.

## Measured requirements

Measured with the Docker image (`rhyme-web:latest`, 149 MB) on a 4-core machine:

| Resource | Measured |
|---|---|
| Memory after load | **~299 MiB** (RSS, 512 MiB cap, no OOM) |
| Peak working set (native Windows) | ~501 MiB |
| Startup / model load, 1 vCPU | ~1.9 s |
| Startup / model load, 0.1 vCPU | ~16 s |
| `top_k=10` inference, 1 vCPU | ~0.35 s |
| `top_k=10` inference, 0.1 vCPU | **~3.4 s** |
| Disk | ~150 MB image |

**Minimum:** 512 MB RAM, 1 vCPU, ~200 MB disk.
**Recommended:** 1 GB RAM, 2+ vCPU for sub-second responses.

## Free-tier options

| Platform | Free shape | Verdict |
|---|---|---|
| **Hugging Face Spaces** (Docker) | 2 vCPU, 16 GB RAM | **Best free option** for this workload |
| **Google Cloud Run** | 180k vCPU-s + 360k GiB-s/month | Good; needs a billing account, set 1 GiB / 1 vCPU |
| **Render** free web service | 0.1 CPU, 512 MB | Fits memory, but **~3.4 s/request**; spins down after 15 min |
| **Koyeb** free | 0.1 vCPU, 512 MB | Same 0.1-CPU limitation as Render |
| **Fly.io / Railway** | trial credit only | No recurring free tier |
| **Oracle Cloud Always Free** | 4 ARM cores, 24 GB | Powerful but signup/capacity is a hassle |

### Render

`render.yaml` is included:

```yaml
services:
  - type: web
    name: rhyme
    runtime: docker
    plan: free
    healthCheckPath: /api/health
    autoDeploy: true
```

Push the repo, then in Render choose **New → Blueprint** and point it at the
repo. Render sets `PORT`; the image already binds `0.0.0.0:$PORT`.

Caveats for Render free:

- 0.1 CPU makes a `top_k=10` request take roughly **3.4 seconds**.
- The service spins down after 15 minutes of inactivity; the next request pays
  the ~16 s cold start.
- 512 MB is enough (measured ~299 MiB), but there is little headroom.

### Hugging Face Spaces (recommended free option)

Create a **Docker** Space, push this repo, and set the Space port to `7860`
(Spaces requires the app to listen on `7860`). Override the container command:

```dockerfile
CMD ["sh", "-c", "./rhyme serve --bind 0.0.0.0:7860"]
```

or run the included image with `-e PORT=7860`. Free CPU Spaces give 2 vCPU and
16 GB RAM, which is far better than 0.1 CPU and still costs nothing.

### Google Cloud Run

Deploy the image, set memory to `1Gi`, CPU to `1`, and allow unauthenticated
invocations. Cloud Run injects `PORT`, which the container already honours.
Scale-to-zero keeps it inside the free monthly allowance for light use.

## Notes

- `artifacts/cmudict.json` is ~26 MB, so the repo/image is larger than a typical
  toy service. It is required at startup.
- The server is single-process and handles one request per thread; each request
  already uses Rayon across available cores, so throughput plateaus around
  ~11 req/s on 4 cores. For more concurrency, run multiple instances.
- Health check: `GET /api/health`.
