//! The connection front end: every connection is read on its own thread,
//! so an idle or slow client (a browser's speculative preconnect, a port
//! scan, a dropped client) delays nobody else. What needs no model —
//! `/health`, `/models`, CORS preflights, authentication and routing
//! errors — is answered right there; generation requests are handed to the
//! server's thread one at a time.

use std::io::{self, BufReader};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::SyncSender;
use std::sync::Arc;
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::http::{self, Request};
use super::{api, Failure, Status};

/// Connections served at once (being read, or waiting for the generator);
/// more are answered with 503 right away.
const MAX_CONNECTIONS: usize = 64;

/// Bytes of request bodies held at once by all connections (being read, or
/// waiting for the generator), where each may have [`http::MAX_BODY`]:
/// what does not fit waits for the client to retry (503).
const MAX_BODIES: usize = 2 * http::MAX_BODY;

/// A share of a resource counted by all connections, given back when dropped.
pub(super) struct Share {
    used: Arc<AtomicUsize>,
    mine: usize,
}

impl Share {
    fn new(used: &Arc<AtomicUsize>) -> Self {
        Self { used: Arc::clone(used), mine: 0 }
    }

    /// Take `n` more, unless that would use more than `limit` in all.
    fn take(&mut self, n: usize, limit: usize) -> bool {
        if self.used.fetch_add(n, Ordering::SeqCst) + n > limit {
            self.used.fetch_sub(n, Ordering::SeqCst);
            return false;
        }
        self.mine += n;
        true
    }
}

impl Drop for Share {
    fn drop(&mut self) {
        self.used.fetch_sub(self.mine, Ordering::SeqCst);
    }
}

/// An endpoint that generates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Endpoint {
    /// `/v1/chat/completions`
    Chat,
    /// `/v1/completions`
    Text,
    /// llama.cpp's `/completion`
    Llama,
}

/// A generation request, with the connection to answer on.
pub(super) struct Incoming {
    pub stream: TcpStream,
    pub request: Request,
    pub endpoint: Endpoint,
    /// When the connection was accepted.
    pub since: Instant,
    /// The memory of the request's body.
    pub body_bytes: Share,
}

/// What the front answers by itself.
pub(super) struct Front {
    pub api_key: Option<String>,
    pub io_timeout: Duration,
    pub log: bool,
    /// The `/v1/models` entry of the model.
    pub model_card: Value,
}

impl Front {
    /// Accept connections forever, passing generation requests to `generator`.
    pub fn accept(self, listener: &TcpListener, generator: SyncSender<Incoming>) {
        let front = Arc::new(self);
        let (open, bodies) = (Arc::new(AtomicUsize::new(0)), Arc::new(AtomicUsize::new(0)));
        for conn in listener.incoming() {
            let stream = match conn {
                Ok(stream) => stream,
                Err(e) => {
                    eprintln!("connection failed: {e}");
                    continue;
                }
            };
            let mut slot = Share::new(&open);
            if !slot.take(1, MAX_CONNECTIONS) {
                front.log(format_args!("refused a connection: {MAX_CONNECTIONS} are open"));
                send_failure(&stream, &Failure(503, "server_error", "too many open connections; retry later".into()));
                continue;
            }
            let (front, bodies, generator) = (Arc::clone(&front), Arc::clone(&bodies), generator.clone());
            // The slot is given back when the thread ends, even by a panic.
            let spawned = std::thread::Builder::new().name("trit-connection".into()).spawn(move || {
                let _slot = slot;
                front.serve(stream, Share::new(&bodies), &generator);
            });
            if let Err(e) = spawned {
                eprintln!("connection dropped: cannot start a thread: {e}");
            }
        }
    }

    /// Read the request of `stream`, its body into `body_bytes`, and answer
    /// it, or pass it to `generator` (and wait until the generator takes it).
    fn serve(&self, stream: TcpStream, mut body_bytes: Share, generator: &SyncSender<Incoming>) {
        let since = Instant::now();
        // Best effort: a socket without timeouts or Nagle tweaks still works.
        let _ = stream.set_write_timeout(Some(self.io_timeout));
        let _ = stream.set_nodelay(true);
        // The whole request must arrive within one timeout.
        let mut reader = BufReader::new(http::DeadlineReader::new(&stream, self.io_timeout));
        let mut request = match http::read_head(&mut reader) {
            Ok(Some(request)) => request,
            Ok(None) => return,
            Err(e) => return self.refuse(&stream, None, e.into(), since),
        };
        // Strangers get no memory for their bodies.
        if let Some(f) = self.unauthorized(&request) {
            return self.refuse(&stream, Some(&request), f, since);
        }
        if let Err(e) = http::read_body(&mut reader, &mut &stream, &mut request, &mut |n| body_bytes.take(n, MAX_BODIES)) {
            return self.refuse(&stream, Some(&request), e.into(), since);
        }
        let _ = stream.set_read_timeout(Some(self.io_timeout));
        match self.answer(&request, &stream) {
            Ok(status) => log_request(self.log, &request, status, since),
            Err(endpoint) => {
                // The server's thread only stops taking requests when the process ends.
                let _ = generator.send(Incoming { stream, request, endpoint, since, body_bytes });
            }
        }
    }

    /// Answer a request (`req`, if its head was read) with failure `f`.
    fn refuse(&self, out: &TcpStream, req: Option<&Request>, f: Failure, since: Instant) {
        send_failure(out, &f);
        match req {
            Some(req) => log_request(self.log, req, f.0, since),
            None => self.log(format_args!("bad request: {} {}", f.0, f.2)),
        }
    }

    /// The 401 failure of a request without the API key, if one is required
    /// (but for `/health` and CORS preflights).
    fn unauthorized(&self, req: &Request) -> Option<Failure> {
        let open = req.method == "OPTIONS" || route(&req.path) == "/health" || self.authorized(req);
        (!open).then(|| Failure(401, "authentication_error", "invalid or missing API key".into()))
    }

    /// Answer `req` unless it is for a generation endpoint, returning the status sent.
    fn answer(&self, req: &Request, out: &TcpStream) -> std::result::Result<Status, Endpoint> {
        if req.method == "OPTIONS" {
            let _ = http::write_preflight(&mut { out }, req);
            return Ok(204);
        }
        let route = route(&req.path);
        let result = match (req.method.as_str(), route.as_str()) {
            ("GET", "/health") => Ok(json!({ "status": "ok" })),
            ("GET", "/models") => Ok(json!({ "object": "list", "data": [self.model_card] })),
            ("GET", r) if r.starts_with("/models/") => Ok(self.model_card.clone()),
            ("POST", "/chat/completions") => return Err(Endpoint::Chat),
            ("POST", "/completions") => return Err(Endpoint::Text),
            ("POST", "/completion") => return Err(Endpoint::Llama),
            (_, "/health" | "/models" | "/chat/completions" | "/completions" | "/completion") => {
                Err(Failure(405, "invalid_request_error", format!("{} is not supported on {}", req.method, req.path)))
            }
            _ => Err(Failure(404, "invalid_request_error", format!("no route for {} {}", req.method, req.path))),
        };
        Ok(match result {
            Ok(body) => {
                send_json(out, 200, &body);
                200
            }
            Err(f) => {
                send_failure(out, &f);
                f.0
            }
        })
    }

    fn authorized(&self, req: &Request) -> bool {
        let Some(key) = &self.api_key else { return true };
        let bearer = req.header("authorization").and_then(|v| v.strip_prefix("Bearer ").or_else(|| v.strip_prefix("bearer ")));
        bearer.or_else(|| req.header("x-api-key")).is_some_and(|given| given.trim() == key)
    }

    fn log(&self, line: std::fmt::Arguments<'_>) {
        if self.log {
            eprintln!("{line}");
        }
    }
}

/// Log the answer to `req` when `log` is on.
pub(super) fn log_request(log: bool, req: &Request, status: Status, since: Instant) {
    if log {
        eprintln!("{} {} → {status} in {:.2}s", req.method, req.path, since.elapsed().as_secs_f64());
    }
}

/// Route of a path: `/v1` prefix, duplicate and trailing slashes removed.
fn route(path: &str) -> String {
    let path = path.split('/').filter(|s| !s.is_empty()).collect::<Vec<_>>().join("/");
    let path = path.strip_prefix("v1").filter(|r| r.is_empty() || r.starts_with('/')).unwrap_or(&path);
    format!("/{}", path.trim_start_matches('/'))
}

pub(super) fn send_json(mut out: &TcpStream, status: Status, body: &Value) {
    // A client that went away cannot be told anything.
    let _ = http::write_response(&mut out, status, "application/json", body.to_string().as_bytes());
}

pub(super) fn send_failure(out: &TcpStream, f: &Failure) {
    send_json(out, f.0, &api::error_body(&f.2, f.1));
}

/// What a look at a connection shows of its peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Peer {
    /// Connected (extra pipelined bytes count as connected).
    Open,
    /// It shut down its sending side: it may still be reading the response
    /// (a half-close, as `nc -N` does) or be gone; only a write tells.
    HalfClosed,
    /// The connection failed (e.g. was reset): nobody reads any more.
    Gone,
}

/// The state of the peer of `stream`, checked without blocking.
pub(super) fn peer(stream: &TcpStream) -> Peer {
    if stream.set_nonblocking(true).is_err() {
        return Peer::Open;
    }
    let peer = match stream.peek(&mut [0u8; 1]) {
        // After the peer's FIN, reads keep returning 0; a later reset (a
        // write reached a closed socket) shows only as a socket error.
        Ok(0) if !matches!(stream.take_error(), Ok(None)) => Peer::Gone,
        Ok(0) => Peer::HalfClosed,
        Ok(_) => Peer::Open,
        Err(e) if e.kind() == io::ErrorKind::WouldBlock => Peer::Open,
        Err(_) => Peer::Gone,
    };
    let _ = stream.set_nonblocking(false);
    peer
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_are_normalised() {
        assert_eq!(route("/v1/chat/completions"), "/chat/completions");
        assert_eq!(route("/v1//chat/completions/"), "/chat/completions");
        assert_eq!(route("/chat/completions"), "/chat/completions");
        assert_eq!(route("/v1"), "/");
        assert_eq!(route("/v1models"), "/v1models");
        assert_eq!(route("/completion"), "/completion");
        assert_eq!(route("/"), "/");
    }

    #[test]
    fn shares_are_bounded_and_given_back() {
        let used = Arc::new(AtomicUsize::new(0));
        let mut a = Share::new(&used);
        assert!(a.take(6, 10) && a.take(4, 10) && !a.take(1, 10));
        let mut b = Share::new(&used);
        assert!(!b.take(1, 10));
        drop(a);
        assert!(b.take(10, 10) && used.load(Ordering::SeqCst) == 10);
        drop(b);
        assert_eq!(used.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn request_bodies_take_their_memory_as_they_arrive() {
        let body = "x".repeat(100_000);
        let chunked = format!("Transfer-Encoding: chunked\r\n\r\n{:x}\r\n{body}\r\n0\r\n\r\n", body.len());
        for framing in [format!("Content-Length: {}\r\n\r\n{body}", body.len()), chunked] {
            let read = |limit: usize| {
                let used = Arc::new(AtomicUsize::new(0));
                let mut share = Share::new(&used);
                let mut reader = std::io::Cursor::new(format!("POST / HTTP/1.1\r\n{framing}").into_bytes());
                let mut req = http::read_head(&mut reader).unwrap().unwrap();
                let read = http::read_body(&mut reader, &mut Vec::new(), &mut req, &mut |n| share.take(n, limit));
                (read.map(|()| req.body.len()), share.mine)
            };
            assert_eq!(read(body.len()), (Ok(body.len()), body.len()));
            // Past the budget the request fails, holding what had arrived.
            let (refused, held) = read(body.len() - 1);
            assert_eq!(refused.unwrap_err().status, 503);
            assert!(held > 0 && held < body.len(), "{held}");
        }
    }

    #[test]
    fn half_closed_peers_are_told_from_gone_ones() {
        use std::io::{Read, Write};
        use std::net::Shutdown;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let accept = |mut client: &TcpStream| {
            let (server, _) = listener.accept().unwrap();
            assert_eq!(peer(&server), Peer::Open);
            client.write_all(b"GET / HTTP/1.1\r\n\r\n").unwrap();
            server
        };
        let wait_for = |server: &TcpStream, want: Peer| {
            let t0 = std::time::Instant::now();
            while peer(server) != want {
                assert!(t0.elapsed().as_secs() < 5, "never {want:?}");
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        };
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let server = accept(&client);
        server.peek(&mut [0u8; 1]).unwrap();
        let mut request = [0u8; 18];
        (&server).read_exact(&mut request).unwrap();
        // A half-close: the client still reads what the server writes.
        client.shutdown(Shutdown::Write).unwrap();
        wait_for(&server, Peer::HalfClosed);
        let mut response = http::ChunkedResponse::start(&server, "application/json").unwrap();
        assert!(response.send(b"{}") && response.finish());
        assert_eq!(peer(&server), Peer::HalfClosed);
        drop(server);
        let mut got = String::new();
        client.read_to_string(&mut got).unwrap();
        assert!(got.starts_with("HTTP/1.1 200 OK\r\n") && got.ends_with("\r\n\r\n2\r\n{}\r\n0\r\n\r\n"), "{got:?}");

        // A closed client answers the first write with a reset.
        let client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let server = accept(&client);
        (&server).read_exact(&mut request).unwrap();
        drop(client);
        wait_for(&server, Peer::HalfClosed);
        assert!(http::ChunkedResponse::start(&server, "application/json").is_ok());
        wait_for(&server, Peer::Gone);
    }
}
