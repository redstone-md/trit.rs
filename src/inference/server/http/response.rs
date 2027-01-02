//! Writing responses: whole ones, and ones whose body is sent as it is
//! produced (chunked, Server-Sent Events).

use std::io::{self, Write};

use super::Request;

/// Standard reason phrase of the status codes the server uses.
fn reason(status: u16) -> &'static str {
    match status {
        100 => "Continue",
        200 => "OK",
        204 => "No Content",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        408 => "Request Timeout",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        503 => "Service Unavailable",
        _ => "Unknown",
    }
}

/// Status line and headers, including the ones every response carries.
fn head(status: u16, headers: &[(&str, &str)]) -> String {
    let mut out =
        format!("HTTP/1.1 {status} {}\r\nAccess-Control-Allow-Origin: {}\r\nConnection: close\r\n", reason(status), cors_origin());
    for (k, v) in headers {
        out.push_str(&format!("{k}: {v}\r\n"));
    }
    if status == 503 {
        out.push_str("Retry-After: 1\r\n");
    }
    out.push_str("\r\n");
    out
}

/// Write a complete response with a `Content-Length` body.
pub fn write_response(out: &mut impl Write, status: u16, content_type: &str, body: &[u8]) -> io::Result<()> {
    let length = body.len().to_string();
    let mut bytes = head(status, &[("Content-Type", content_type), ("Content-Length", &length)]).into_bytes();
    bytes.extend_from_slice(body);
    out.write_all(&bytes)?;
    out.flush()
}

/// The `Access-Control-Allow-Origin` value: `*` (the local inference default,
/// same as ollama) unless `TRIT_CORS_ORIGIN` overrides it — set it when serving
/// beyond localhost.
fn cors_origin() -> String {
    std::env::var("TRIT_CORS_ORIGIN").unwrap_or_else(|_| "*".to_string())
}

/// Answer a CORS preflight (`OPTIONS`) request.
pub fn write_preflight(out: &mut impl Write, req: &Request) -> io::Result<()> {
    // `*` does not cover `Authorization`, so echo what the browser asks for.
    let allow = req.header("access-control-request-headers").unwrap_or("Authorization, Content-Type");
    let headers = [
        ("Access-Control-Allow-Methods", "GET, POST, OPTIONS"),
        ("Access-Control-Allow-Headers", allow),
        ("Access-Control-Max-Age", "86400"),
        ("Content-Length", "0"),
    ];
    out.write_all(head(204, &headers).as_bytes())?;
    out.flush()
}

/// A `200` response whose body is sent in chunks (chunked transfer
/// encoding) as it is produced, or for an HTTP/1.0 client as it is: the end
/// of the connection ends it.
///
/// Write errors (the client went away) are remembered: later sends are
/// skipped and report `false`, so generation can stop.
pub struct ChunkedResponse<W: Write> {
    out: W,
    chunked: bool,
    open: bool,
}

impl<W: Write> ChunkedResponse<W> {
    /// Send the response head; `chunked`: the client understands chunks
    /// (see [`Request::http10`]).
    pub fn start(mut out: W, content_type: &str, chunked: bool) -> io::Result<Self> {
        let headers = [("Content-Type", content_type), ("Cache-Control", "no-cache"), ("Transfer-Encoding", "chunked")];
        out.write_all(head(200, &headers[..2 + usize::from(chunked)]).as_bytes())?;
        out.flush()?;
        Ok(Self { out, chunked, open: true })
    }

    /// Send `bytes` as one chunk; returns whether the client is still there.
    pub fn send(&mut self, bytes: &[u8]) -> bool {
        // An empty chunk would end the body.
        if bytes.is_empty() {
            return self.open;
        }
        if !self.chunked {
            return self.write(bytes);
        }
        let mut chunk = format!("{:X}\r\n", bytes.len()).into_bytes();
        chunk.extend_from_slice(bytes);
        chunk.extend_from_slice(b"\r\n");
        self.write(&chunk)
    }

    /// Whether every write so far succeeded.
    pub fn is_open(&self) -> bool {
        self.open
    }

    /// End the response (the terminating zero-length chunk).
    pub fn finish(mut self) -> bool {
        self.write(if self.chunked { b"0\r\n\r\n" } else { b"" })
    }

    fn write(&mut self, bytes: &[u8]) -> bool {
        self.open = self.open && self.out.write_all(bytes).and_then(|_| self.out.flush()).is_ok();
        self.open
    }
}

/// A `text/event-stream` response (Server-Sent Events).
pub struct EventStream<W: Write>(ChunkedResponse<W>);

impl<W: Write> EventStream<W> {
    /// Send the response head (see [`ChunkedResponse::start`]).
    pub fn start(out: W, chunked: bool) -> io::Result<Self> {
        ChunkedResponse::start(out, "text/event-stream", chunked).map(Self)
    }

    /// Send one `data:` event; returns whether the client is still there.
    pub fn send(&mut self, data: &str) -> bool {
        self.0.send(format!("data: {data}\n\n").as_bytes())
    }

    /// Send an event called `name`; returns whether the client is still there.
    pub fn send_named(&mut self, name: &str, data: &str) -> bool {
        self.0.send(format!("event: {name}\ndata: {data}\n\n").as_bytes())
    }

    /// Send a comment, which clients skip; returns whether the client is still there.
    pub fn comment(&mut self, text: &str) -> bool {
        self.0.send(format!(": {text}\n\n").as_bytes())
    }

    /// Whether every write so far succeeded.
    pub fn is_open(&self) -> bool {
        self.0.is_open()
    }

    /// End the response (the terminating zero-length chunk).
    pub fn finish(self) -> bool {
        self.0.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::super::read_head;
    use super::*;

    #[test]
    fn a_busy_server_says_when_to_retry() {
        for (status, retry) in [(503, true), (413, false)] {
            let mut out = Vec::new();
            write_response(&mut out, status, "application/json", b"{}").unwrap();
            assert_eq!(String::from_utf8(out).unwrap().contains("\r\nRetry-After: 1\r\n"), retry);
        }
    }

    #[test]
    fn event_stream_framing() {
        let mut out = Vec::new();
        let mut events = EventStream::start(&mut out, true).unwrap();
        assert!(events.send(r#"{"a":1}"#));
        assert!(events.send("[DONE]"));
        assert!(events.finish());
        let text = String::from_utf8(out).unwrap();
        let (head, body) = text.split_once("\r\n\r\n").unwrap();
        assert!(head.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(head.contains("Content-Type: text/event-stream") && head.contains("Transfer-Encoding: chunked"));
        assert_eq!(body, "F\r\ndata: {\"a\":1}\n\n\r\nE\r\ndata: [DONE]\n\n\r\n0\r\n\r\n");
    }

    #[test]
    fn event_stream_reports_disconnects() {
        struct Broken;
        impl Write for Broken {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        assert!(EventStream::start(Broken, true).is_err());
        let mut events = EventStream(ChunkedResponse { out: Broken, chunked: true, open: true });
        assert!(!events.send("x"));
        assert!(!events.is_open());
    }

    #[test]
    fn preflight_echoes_requested_headers() {
        let raw = "OPTIONS /v1/chat/completions HTTP/1.1\r\nAccess-Control-Request-Headers: authorization, x-stainless-os\r\n\r\n";
        let request = read_head(&mut raw.as_bytes()).unwrap().unwrap();
        let mut out = Vec::new();
        write_preflight(&mut out, &request).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("HTTP/1.1 204 No Content\r\n"));
        assert!(text.contains("Access-Control-Allow-Headers: authorization, x-stainless-os\r\n"));
        assert!(text.contains("Access-Control-Allow-Origin: *\r\n"));
    }
}
