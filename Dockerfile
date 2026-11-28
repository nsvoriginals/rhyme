# syntax=docker/dockerfile:1

FROM rust:1-slim-bookworm AS build
WORKDIR /app
COPY Cargo.toml Cargo.lock ./
COPY src ./src
COPY web ./web
RUN cargo build --release --bin rhyme

FROM debian:bookworm-slim
WORKDIR /app
COPY --from=build /app/target/release/rhyme /app/rhyme
COPY artifacts ./artifacts
ENV PORT=8080
EXPOSE 8080
CMD ["sh", "-c", "./rhyme serve --bind 0.0.0.0:${PORT:-8080}"]
