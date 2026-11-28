use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use crate::inference::Engine;
use crate::{Error, Result};

const INDEX_HTML: &str = include_str!("../web/index.html");
const MAX_BODY_BYTES: usize = 64 * 1024;

#[derive(Debug, Deserialize)]
pub struct PredictRequest {
    pub word: String,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub debug: bool,
}

fn default_top_k() -> usize {
    10
}

#[derive(Debug, Serialize)]
struct ErrorBody {
    error: String,
}

pub fn serve(engine: Arc<Engine>, bind: &str) -> Result<()> {
    let listener = TcpListener::bind(bind).map_err(|source| Error::Io {
        path: PathBuf::from(bind),
        source,
    })?;

    println!("RhymeLM web UI: http://{bind}");
    println!("API: POST http://{bind}/api/predict  {{\"word\":\"moon\",\"top_k\":10}}");
    println!("Press Ctrl+C to stop.");

    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                let engine = Arc::clone(&engine);
                std::thread::spawn(move || {
                    if let Err(err) = handle_connection(stream, &engine) {
                        eprintln!("http request error: {err}");
                    }
                });
            }
            Err(err) => eprintln!("http accept error: {err}"),
        }
    }
    Ok(())
}

fn handle_connection(mut stream: TcpStream, engine: &Engine) -> Result<()> {
    stream
        .set_read_timeout(Some(Duration::from_secs(15)))
        .map_err(io_err)?;
    let mut reader = BufReader::new(stream.try_clone().map_err(io_err)?);

    let mut request_line = String::new();
    if reader.read_line(&mut request_line).map_err(io_err)? == 0 {
        return Ok(());
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_path = parts.next().unwrap_or("/").to_string();
    let path = raw_path.split('?').next().unwrap_or("/").to_string();

    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).map_err(io_err)? == 0 {
            break;
        }
        if line == "\r\n" || line == "\n" {
            break;
        }
        if let Some((name, value)) = line.split_once(':') {
            if name.eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse::<usize>().unwrap_or(0);
            }
        }
    }

    if content_length > MAX_BODY_BYTES {
        let body = json(&ErrorBody {
            error: format!("request body exceeds {MAX_BODY_BYTES} bytes"),
        });
        return write_response(&mut stream, 413, "Payload Too Large", "application/json", &body);
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body).map_err(io_err)?;
    }

    let (status, reason, content_type, response_body) = match (method.as_str(), path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => {
            (200, "OK", "text/html; charset=utf-8", INDEX_HTML.to_string())
        }
        ("GET", "/api/health") => {
            let body = json(&serde_json::json!({
                "status": "ok",
                "model": engine.config.architecture,
                "parameter_count": engine.report.parameter_count,
                "weight_bytes": engine.report.weight_bytes,
                "vocab_size": engine.report.vocab_size,
                "lexicon_words": engine.report.lexicon_words,
                "lexicon_pronunciations": engine.report.lexicon_pronunciations,
                "load_ms": engine.report.total_ms,
                "norm_first": engine.model.options.norm_first,
                "classifier_activation": format!("{:?}", engine.model.options.classifier_activation),
            }));
            (200, "OK", "application/json", body)
        }
        ("GET", "/api/info") => {
            let body = json(&serde_json::json!({
                "config": engine.config,
                "load": engine.report,
                "runtime": {
                    "norm_first": engine.model.options.norm_first,
                    "layernorm_eps": engine.model.options.layernorm_eps,
                    "classifier_activation": format!("{:?}", engine.model.options.classifier_activation),
                    "truncation": format!("{:?}", engine.tokenizer.truncation()),
                }
            }));
            (200, "OK", "application/json", body)
        }
        ("POST", "/api/predict") => match serde_json::from_slice::<PredictRequest>(&body) {
            Ok(request) => {
                if request.word.trim().is_empty() {
                    let body = json(&ErrorBody {
                        error: "word must not be empty".into(),
                    });
                    (400, "Bad Request", "application/json", body)
                } else {
                    match engine.predict_rhymes(&request.word, request.top_k, request.debug) {
                        Ok(response) => (200, "OK", "application/json", json(&response)),
                        Err(err) => {
                            let status = match err {
                                Error::InvalidInput(_) | Error::Lexicon(_) => 400,
                                _ => 500,
                            };
                            let reason = if status == 400 {
                                "Bad Request"
                            } else {
                                "Internal Server Error"
                            };
                            (
                                status,
                                reason,
                                "application/json",
                                json(&ErrorBody {
                                    error: err.to_string(),
                                }),
                            )
                        }
                    }
                }
            }
            Err(err) => {
                let body = json(&ErrorBody {
                    error: format!("invalid JSON body: {err}"),
                });
                (400, "Bad Request", "application/json", body)
            }
        },
        ("OPTIONS", _) => (204, "No Content", "text/plain; charset=utf-8", String::new()),
        ("GET", "/favicon.ico") => (204, "No Content", "image/x-icon", String::new()),
        _ => {
            let body = json(&ErrorBody {
                error: format!("route not found: {method} {path}"),
            });
            (404, "Not Found", "application/json", body)
        }
    };

    println!("{method} {raw_path} -> {status}");
    write_response(&mut stream, status, reason, content_type, &response_body)
}

fn write_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &str,
) -> Result<()> {
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: {content_type}\r\n\
         Content-Length: {}\r\n\
         Cache-Control: no-store\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type\r\n\
         Connection: close\r\n\
         \r\n",
        body.len()
    );
    stream.write_all(header.as_bytes()).map_err(io_err)?;
    if !body.is_empty() {
        stream.write_all(body.as_bytes()).map_err(io_err)?;
    }
    stream.flush().map_err(io_err)?;
    Ok(())
}

fn json<T: Serialize>(value: &T) -> String {
    serde_json::to_string(value).unwrap_or_else(|e| {
        format!(
            "{{\"error\":\"failed to serialize response: {}\"}}",
            e.to_string().replace('"', "'")
        )
    })
}

fn io_err(source: std::io::Error) -> Error {
    Error::Io {
        path: PathBuf::from("<http>"),
        source,
    }
}
