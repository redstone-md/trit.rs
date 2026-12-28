//! Just enough blocking HTTP/1.1 for the completion server: one request per
//! connection (`Connection: close`), `Content-Length` or chunked request
//! bodies, `Expect: 100-continue`, CORS, and Server-Sent Events responses.

use std::fmt;
use std::io::{self, BufRead, Read, Write};

/// Largest accepted request body.
pub const MAX_BODY: usize = 32 << 20;
/// Largest accepted request line plus headers.
const MAX_HEAD: usize = 64 << 10;

/// A parsed request.
#[derive(Debug, Clone)]
pub struct Request {
    pub method: String,
    /// Path without the query string.
    pub path: String,
    /// Header names in lower case, in arrival order.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Request {
    /// Value of the first header called `name` (case-insensitive).
    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
}

/// A request that cannot be served, with the status to answer it with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HttpError {
    pub status: u16,
    pub message: String,
}

impl HttpError {
    fn new(status: u16, message: impl Into<String>) -> Self {
        Self { status, message: message.into() }
    }

    fn bad(message: impl Into<String>) -> Self {
        Self::new(400, message)
    }
}

impl fmt::Display for HttpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} {}", self.status, self.message)
    }
}

impl From<io::Error> for HttpError {
    fn from(e: io::Error) -> Self {
        match e.kind() {
            // A read timeout shows as EAGAIN, whose own message means nothing to a client.
            io::ErrorKind::WouldBlock | io::ErrorKind::TimedOut => Self::new(408, "the request did not arrive in time"),
            _ => Self::bad(e.to_string()),
        }
    }
}

/// A read half that fails once `deadline` has passed, so a client trickling
/// bytes cannot hold the (single-threaded) server beyond one timeout.
pub struct DeadlineReader<'a> {
    stream: &'a std::net::TcpStream,
    deadline: std::time::Instant,
}

impl<'a> DeadlineReader<'a> {
    pub fn new(stream: &'a std::net::TcpStream, timeout: std::time::Duration) -> Self {
        Self { stream, deadline: std::time::Instant::now() + timeout }
    }
}

impl Read for DeadlineReader<'_> {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        let left = self.deadline.saturating_duration_since(std::time::Instant::now());
        if left.is_zero() {
            return Err(std::io::Error::new(std::io::ErrorKind::TimedOut, "request not received in time"));
        }
        self.stream.set_read_timeout(Some(left))?;
        (&mut &*self.stream).read(buf)
    }
}

/// Read one request. `interim` receives the `100 Continue` answer to
/// `Expect: 100-continue`. Returns `None` when the peer closed the
/// connection without sending anything.
pub fn read_request(reader: &mut impl BufRead, interim: &mut impl Write) -> Result<Option<Request>, HttpError> {
    let Some(mut req) = read_head(reader)? else { return Ok(None) };
    read_body(reader, interim, &mut req, &mut |_| true)?;
    Ok(Some(req))
}

/// Read the request line and headers of one request, leaving its body
/// unread. Returns `None` when the peer closed the connection without
/// sending anything.
pub fn read_head(reader: &mut impl BufRead) -> Result<Option<Request>, HttpError> {
    let mut budget = MAX_HEAD;
    let Some(line) = head_line(reader, &mut budget)? else { return Ok(None) };
    let mut parts = line.split_whitespace();
    let (Some(method), Some(target)) = (parts.next(), parts.next()) else {
        return Err(HttpError::bad(format!("malformed request line '{line}'")));
    };
    let path = target.split(['?', '#']).next().unwrap_or("/").to_string();
    let method = method.to_ascii_uppercase();
    let mut headers = Vec::new();
    loop {
        let line = head_line(reader, &mut budget)?.ok_or_else(|| HttpError::bad("connection closed inside the headers"))?;
        if line.is_empty() {
            break;
        }
        let (name, value) = line.split_once(':').ok_or_else(|| HttpError::bad(format!("malformed header '{line}'")))?;
        headers.push((name.trim().to_ascii_lowercase(), value.trim().to_string()));
    }
    Ok(Some(Request { method, path, headers, body: Vec::new() }))
}

/// Read the body of `req`, whose head was read with [`read_head`]. `interim`
/// receives the `100 Continue` answer to `Expect: 100-continue`. Every
/// block of the body is first taken from `budget`, the bytes that may still
/// be held; once it refuses, the request fails with 503.
pub fn read_body(
    reader: &mut impl BufRead,
    interim: &mut impl Write,
    req: &mut Request,
    budget: &mut dyn FnMut(usize) -> bool,
) -> Result<(), HttpError> {
    let chunked = req.header("transfer-encoding").is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let length = match req.header("content-length") {
        Some(v) => v.parse::<usize>().map_err(|_| HttpError::bad(format!("invalid Content-Length '{v}'")))?,
        None => 0,
    };
    if length > MAX_BODY {
        return Err(HttpError::new(413, format!("request body of {length} bytes exceeds the limit of {MAX_BODY}")));
    }
    if (chunked || length > 0) && req.header("expect").is_some_and(|v| v.eq_ignore_ascii_case("100-continue")) {
        interim.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
        interim.flush()?;
    }
    req.body = if chunked { read_chunked(reader, MAX_BODY, budget)? } else { read_exact(reader, length, budget)? };
    Ok(())
}

/// One CRLF- (or LF-) terminated line without its terminator, charged to
/// `budget`; `overflow` is the error once the budget is spent.
fn read_line(reader: &mut impl BufRead, budget: &mut usize, overflow: impl Fn() -> HttpError) -> Result<Option<String>, HttpError> {
    let mut buf = Vec::new();
    let n = reader.by_ref().take(*budget as u64).read_until(b'\n', &mut buf)?;
    if n == 0 {
        return if *budget == 0 { Err(overflow()) } else { Ok(None) };
    }
    *budget -= n;
    if buf.last() != Some(&b'\n') {
        return Err(if *budget == 0 { overflow() } else { HttpError::bad("truncated request") });
    }
    let line = String::from_utf8(buf).map_err(|_| HttpError::bad("request head is not UTF-8"))?;
    Ok(Some(line.trim_end_matches(['\r', '\n']).to_string()))
}

/// A line of the request head, charged to `budget`.
fn head_line(reader: &mut impl BufRead, budget: &mut usize) -> Result<Option<String>, HttpError> {
    read_line(reader, budget, || HttpError::new(431, "request headers too large"))
}

/// Bytes of a body taken from the budget and read at a time.
const BODY_BLOCK: usize = 64 << 10;

/// `length` bytes, each block taken from `budget` before it is read (so a
/// client holds only the memory of what it sent).
fn read_exact(reader: &mut impl Read, length: usize, budget: &mut dyn FnMut(usize) -> bool) -> Result<Vec<u8>, HttpError> {
    let mut body = Vec::new();
    while body.len() < length {
        let (start, block) = (body.len(), (length - body.len()).min(BODY_BLOCK));
        if !budget(block) {
            return Err(HttpError::new(503, "the bodies of other requests fill the memory set aside for them; retry later"));
        }
        body.resize(start + block, 0);
        reader.read_exact(&mut body[start..])?;
    }
    Ok(body)
}

/// Longest line (chunk size and extensions) of a chunked body's framing.
const MAX_CHUNK_LINE: usize = 1024;

/// Body sent with `Transfer-Encoding: chunked`, of at most `limit` bytes.
/// Its framing (chunk-size lines, line ends, trailers) may take as many
/// bytes again, so that a body sent in tiny chunks still arrives.
fn read_chunked(reader: &mut impl BufRead, limit: usize, budget: &mut dyn FnMut(usize) -> bool) -> Result<Vec<u8>, HttpError> {
    let too_large = || HttpError::new(413, format!("request body exceeds the limit of {limit} bytes"));
    let mut body = Vec::new();
    let mut framing = limit;
    loop {
        let line = framing_line(reader, &mut framing, limit)?.ok_or_else(|| HttpError::bad("connection closed inside the body"))?;
        let size = line.split(';').next().unwrap_or("").trim();
        // Longer sizes cannot fit the body limit (and could overflow).
        if size.len() > 8 {
            return Err(too_large());
        }
        let size = usize::from_str_radix(size, 16).map_err(|_| HttpError::bad(format!("invalid chunk size '{size}'")))?;
        if size == 0 {
            // Skip trailers up to the blank line.
            while framing_line(reader, &mut framing, limit)?.is_some_and(|l| !l.is_empty()) {}
            return Ok(body);
        }
        if size > limit - body.len() {
            return Err(too_large());
        }
        body.extend(read_exact(reader, size, budget)?);
        framing_line(reader, &mut framing, limit)?;
    }
}

/// A line of a chunked body's framing, charged to `framing` (bytes left of `limit`).
fn framing_line(reader: &mut impl BufRead, framing: &mut usize, limit: usize) -> Result<Option<String>, HttpError> {
    let allowed = MAX_CHUNK_LINE.min(*framing);
    let mut budget = allowed;
    let line = read_line(reader, &mut budget, || match allowed < MAX_CHUNK_LINE {
        true => HttpError::new(413, format!("the chunk framing of the request body exceeds {limit} bytes")),
        false => HttpError::bad(format!("a chunk line of the request body is longer than {MAX_CHUNK_LINE} bytes")),
    });
    *framing -= allowed - budget;
    line
}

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
/// encoding) as it is produced.
///
/// Write errors (the client went away) are remembered: later sends are
/// skipped and report `false`, so generation can stop.
pub struct ChunkedResponse<W: Write> {
    out: W,
    open: bool,
}

impl<W: Write> ChunkedResponse<W> {
    /// Send the response head.
    pub fn start(mut out: W, content_type: &str) -> io::Result<Self> {
        let headers = [("Content-Type", content_type), ("Cache-Control", "no-cache"), ("Transfer-Encoding", "chunked")];
        out.write_all(head(200, &headers).as_bytes())?;
        out.flush()?;
        Ok(Self { out, open: true })
    }

    /// Send `bytes` as one chunk; returns whether the client is still there.
    pub fn send(&mut self, bytes: &[u8]) -> bool {
        // An empty chunk would end the body.
        if bytes.is_empty() {
            return self.open;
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
        self.write(b"0\r\n\r\n")
    }

    fn write(&mut self, bytes: &[u8]) -> bool {
        self.open = self.open && self.out.write_all(bytes).and_then(|_| self.out.flush()).is_ok();
        self.open
    }
}

/// A `text/event-stream` response (Server-Sent Events).
pub struct EventStream<W: Write>(ChunkedResponse<W>);

impl<W: Write> EventStream<W> {
    /// Send the response head.
    pub fn start(out: W) -> io::Result<Self> {
        ChunkedResponse::start(out, "text/event-stream").map(Self)
    }

    /// Send one `data:` event; returns whether the client is still there.
    pub fn send(&mut self, data: &str) -> bool {
        self.0.send(format!("data: {data}\n\n").as_bytes())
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
    use super::*;
    use std::io::Cursor;

    fn parse(raw: &str) -> (Result<Option<Request>, HttpError>, String) {
        let mut interim = Vec::new();
        let r = read_request(&mut Cursor::new(raw.as_bytes().to_vec()), &mut interim);
        (r, String::from_utf8(interim).unwrap())
    }

    #[test]
    fn parses_headers_case_insensitively() {
        let (r, interim) = parse("post /v1/models?x=1 HTTP/1.1\r\nHOST: a\r\ncontent-LENGTH: 2\r\nAuthorization:Bearer k\r\n\r\n{}");
        let r = r.unwrap().unwrap();
        assert_eq!((r.method.as_str(), r.path.as_str(), r.body.as_slice()), ("POST", "/v1/models", b"{}".as_slice()));
        assert_eq!(r.header("authorization"), Some("Bearer k"));
        assert_eq!(r.header("Content-Length"), Some("2"));
        assert!(interim.is_empty());
    }

    #[test]
    fn expect_continue_and_chunked_bodies() {
        let (r, interim) =
            parse("POST / HTTP/1.1\nExpect: 100-continue\nTransfer-Encoding: chunked\n\n3;x=y\r\nabc\r\n2\r\nde\r\n0\r\n\r\n");
        assert_eq!(r.unwrap().unwrap().body, b"abcde");
        assert_eq!(interim, "HTTP/1.1 100 Continue\r\n\r\n");
    }

    #[test]
    fn tiny_chunks_are_body_not_headers() {
        // 20 000 one-byte chunks: far more framing than a request head may have.
        let body = format!("{{\"prompt\":\"Hi\"{}}}", " ".repeat(20_000));
        let chunks: String = body.chars().map(|c| format!("1\r\n{c}\r\n")).collect();
        let (r, _) = parse(&format!("POST / HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n{chunks}0\r\n\r\n"));
        assert_eq!(r.unwrap().unwrap().body, body.as_bytes());
        // The framing has its own limit, reported as a body error.
        let framed = |limit, raw: &str| read_chunked(&mut Cursor::new(raw.as_bytes().to_vec()), limit, &mut |_| true).unwrap_err();
        let e = framed(64, &"1\r\na\r\n".repeat(20));
        assert_eq!(e.status, 413, "{e}");
        assert!(e.message.contains("framing"), "{e}");
        let e = framed(MAX_BODY, &format!("1;{}\r\na\r\n0\r\n\r\n", "x".repeat(MAX_CHUNK_LINE)));
        assert_eq!(e.status, 400, "{e}");
        assert!(e.message.contains("chunk line"), "{e}");
    }

    #[test]
    fn huge_chunk_sizes_are_rejected_without_overflow() {
        for size in ["ffffffffffffffff", "7fffffff", "2000001"] {
            let (r, _) = parse(&format!("POST / HTTP/1.1\nTransfer-Encoding: chunked\n\n1\r\na\r\n{size}\r\nb\r\n0\r\n\r\n"));
            assert_eq!(r.err().map(|e| e.status), Some(413), "{size}");
        }
    }

    #[test]
    fn timeouts_have_a_message_for_clients() {
        for kind in [io::ErrorKind::WouldBlock, io::ErrorKind::TimedOut] {
            let e = HttpError::from(io::Error::from(kind));
            assert_eq!((e.status, e.message.as_str()), (408, "the request did not arrive in time"));
        }
    }

    #[test]
    fn rejects_bad_requests() {
        assert!(parse("").0.unwrap().is_none());
        assert_eq!(parse("GARBAGE\r\n\r\n").0.unwrap_err().status, 400);
        assert_eq!(parse("POST / HTTP/1.1\r\nContent-Length: nope\r\n\r\n").0.unwrap_err().status, 400);
        assert_eq!(parse(&format!("POST / HTTP/1.1\r\nContent-Length: {}\r\n\r\n", MAX_BODY + 1)).0.unwrap_err().status, 413);
        assert_eq!(parse("POST / HTTP/1.1\r\nContent-Length: 10\r\n\r\nshort").0.unwrap_err().status, 400);
        assert_eq!(parse(&format!("GET / HTTP/1.1\r\nX: {}\r\n\r\n", "a".repeat(MAX_HEAD))).0.unwrap_err().status, 431);
        assert_eq!(parse("GET / HTTP/1.1\r\nno colon\r\n\r\n").0.unwrap_err().status, 400);
    }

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
        let mut events = EventStream::start(&mut out).unwrap();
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
        assert!(EventStream::start(Broken).is_err());
        let mut events = EventStream(ChunkedResponse { out: Broken, open: true });
        assert!(!events.send("x"));
        assert!(!events.is_open());
    }

    #[test]
    fn preflight_echoes_requested_headers() {
        let (r, _) =
            parse("OPTIONS /v1/chat/completions HTTP/1.1\r\nAccess-Control-Request-Headers: authorization, x-stainless-os\r\n\r\n");
        let mut out = Vec::new();
        write_preflight(&mut out, &r.unwrap().unwrap()).unwrap();
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("HTTP/1.1 204 No Content\r\n"));
        assert!(text.contains("Access-Control-Allow-Headers: authorization, x-stainless-os\r\n"));
        assert!(text.contains("Access-Control-Allow-Origin: *\r\n"));
    }
}
