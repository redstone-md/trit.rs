//! The client of a generation request: whether it is still there, and the
//! signs of life it gets while its reply takes long.
//!
//! A client that closed its connection looks at first like one that only
//! shut down its sending side and still reads (`nc -N`, some proxies):
//! only a write tells them apart, answered by the closed one with a reset.
//! So the reply to a half-closed client starts at once, and each look at it
//! writes something its parser skips: a comment in an event stream, white
//! space before a JSON body.

use std::io;
use std::net::{Shutdown, TcpStream};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use super::http::{ChunkedResponse, EventStream};
use super::ServerConfig;

/// How long a write to a half-closed connection may take to be answered
/// with a reset before a request is started for it all the same.
const RESET_WAIT: Duration = Duration::from_millis(100);

/// What a look at a connection shows of its peer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Peer {
    /// Connected (extra pipelined bytes count as connected).
    Open,
    /// It shut down its sending side: it may still be reading the response
    /// (a half-close, as `nc -N` does) or be gone; only a write tells.
    HalfClosed,
    /// The connection failed (e.g. was reset): nobody reads any more.
    Gone,
}

/// The state of the peer of `stream`, checked without blocking.
fn peer(stream: &TcpStream) -> Peer {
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

/// The response, whose head may be sent long before its content is known.
enum Response {
    /// Nothing was sent yet.
    Unsent(TcpStream),
    Json(ChunkedResponse<TcpStream>),
    Events(EventStream<TcpStream>),
    /// Ended, or failed to start.
    Closed,
}

/// A connection waiting for a reply, shared by the prefill hook and the
/// receiver of the generated text.
struct Connection {
    stream: TcpStream,
    response: Response,
    /// The response is an event stream.
    events: bool,
    /// The client understands chunked encoding.
    chunked: bool,
    /// See [`ServerConfig::heartbeat`] and [`ServerConfig::reply_start`].
    heartbeat: Duration,
    reply_start: Duration,
    /// When the client last got something; at first, when it connected.
    last_write: Instant,
    /// Nothing was written since the last look at the peer.
    quiet: bool,
    gone: bool,
}

impl Connection {
    /// Look at the peer, which a half-closed one is written something for.
    fn look(&mut self) -> Peer {
        let peer = peer(&self.stream);
        match peer {
            Peer::Open => {}
            Peer::HalfClosed if self.quiet => self.fill("waiting"),
            Peer::HalfClosed => {}
            Peer::Gone => self.gone = true,
        }
        self.quiet = true;
        peer
    }

    /// Start the response, if that was not done yet.
    fn start(&mut self) {
        self.response = match std::mem::replace(&mut self.response, Response::Closed) {
            Response::Unsent(out) => {
                let started = match self.events {
                    true => EventStream::start(out, self.chunked).map(Response::Events),
                    false => ChunkedResponse::start(out, "application/json", self.chunked).map(Response::Json),
                };
                self.wrote(started.is_ok());
                started.unwrap_or(Response::Closed)
            }
            started => started,
        };
    }

    /// Write something that is not content, starting the response if needed;
    /// an event stream says `what` is going on.
    fn fill(&mut self, what: &str) {
        self.start();
        let sent = match &mut self.response {
            Response::Events(events) => events.comment(what),
            Response::Json(body) => body.send(b" "),
            _ => false,
        };
        self.wrote(sent);
    }

    /// Write `value`: an event (called `name`, if it has one), or the body.
    fn send(&mut self, name: Option<&str>, value: &str) -> bool {
        let sent = match (&mut self.response, name) {
            (Response::Events(events), Some(name)) => events.send_named(name, value),
            (Response::Events(events), None) => events.send(value),
            (Response::Json(body), _) => body.send(value.as_bytes()),
            _ => false,
        };
        self.wrote(sent)
    }

    /// Tell the client that nothing follows. A connection that is only
    /// closed may be reset before the client has read the end of the
    /// response (seen on Windows with a half-closed one).
    fn end(&self) {
        let _ = self.stream.shutdown(Shutdown::Write);
    }

    /// Note the outcome of a write.
    fn wrote(&mut self, sent: bool) -> bool {
        (self.last_write, self.quiet) = (Instant::now(), false);
        self.gone |= !sent;
        sent
    }
}

/// The client of the request being served (a handle to it).
#[derive(Clone)]
pub(super) struct Client(Arc<Mutex<Connection>>);

impl Client {
    /// The client on `stream`, connected `since` then; `chunked`: it
    /// understands chunked encoding.
    pub fn new(stream: TcpStream, since: Instant, chunked: bool, config: &ServerConfig) -> io::Result<Self> {
        Ok(Self(Arc::new(Mutex::new(Connection {
            response: Response::Unsent(stream.try_clone()?),
            stream,
            events: false,
            chunked,
            heartbeat: config.heartbeat,
            reply_start: config.reply_start,
            last_write: since,
            quiet: true,
            gone: false,
        }))))
    }

    fn lock(&self) -> MutexGuard<'_, Connection> {
        // A panic while it was held leaves nothing worse than a cut-off response.
        self.0.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// Prepare to answer with an event stream (`events`) or a JSON body.
    /// Returns whether the client is still there: a request may have waited
    /// for minutes until the ones before it were served.
    pub fn begin(&self, events: bool) -> bool {
        let mut c = self.lock();
        c.events = events;
        let t0 = Instant::now();
        while c.look() == Peer::HalfClosed && !c.gone && t0.elapsed() < RESET_WAIT {
            // The first look wrote something; wait for the answer.
            c.quiet = false;
            std::thread::sleep(Duration::from_millis(5));
        }
        !c.gone
    }

    /// Whether the client is still there; to be asked now and then.
    pub fn is_there(&self) -> bool {
        let mut c = self.lock();
        c.look();
        !c.gone
    }

    /// Keep a client waiting for more from timing out: write something once
    /// it got nothing for long, saying `what` is going on.
    pub fn keep_waiting(&self, what: impl FnOnce() -> String) -> bool {
        let mut c = self.lock();
        let patience = if matches!(c.response, Response::Unsent(_)) { c.reply_start } else { c.heartbeat };
        if !c.gone && c.last_write.elapsed() >= patience {
            c.fill(&what());
        }
        !c.gone
    }

    /// Start the response before its content is known.
    pub fn start(&self) -> bool {
        let mut c = self.lock();
        c.start();
        !c.gone
    }

    /// Whether the response was started: a failure can then only be
    /// reported inside it.
    pub fn started(&self) -> bool {
        !matches!(self.lock().response, Response::Unsent(_))
    }

    /// Send an event of the started stream, or the body of the started
    /// response; returns whether the client is still there.
    pub fn send(&self, value: &str) -> bool {
        self.lock().send(None, value)
    }

    /// [`send`](Self::send) an event called `name`, if it has one.
    pub fn send_event(&self, name: Option<&str>, value: &str) -> bool {
        self.lock().send(name, value)
    }

    /// End the started response; returns whether the client was there to the end.
    pub fn finish(&self) -> bool {
        let mut c = self.lock();
        let ended = match std::mem::replace(&mut c.response, Response::Closed) {
            Response::Json(body) => body.finish(),
            Response::Events(events) => events.finish(),
            _ => false,
        };
        c.end();
        c.wrote(ended) && !c.gone
    }

    /// Answer with `answer`, which writes a whole response (none was started).
    pub fn answer(&self, answer: impl FnOnce(&TcpStream)) {
        let c = self.lock();
        answer(&c.stream);
        c.end();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::ChatTemplate;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    /// A client that sent its request, and the server's end of its connection.
    fn connection(listener: &TcpListener) -> (TcpStream, TcpStream) {
        let mut client = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
        let (mut server, _) = listener.accept().unwrap();
        assert_eq!(peer(&server), Peer::Open);
        let request = b"GET / HTTP/1.1\r\n\r\n";
        client.write_all(request).unwrap();
        server.read_exact(&mut [0u8; 18]).unwrap();
        (client, server)
    }

    fn wait_for(server: &TcpStream, want: Peer) {
        let t0 = Instant::now();
        while peer(server) != want {
            assert!(t0.elapsed().as_secs() < 5, "never {want:?}");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn config(heartbeat: Duration, reply_start: Duration) -> ServerConfig {
        let template = ChatTemplate::Plain { user: String::new(), assistant: String::new() };
        ServerConfig { heartbeat, reply_start, ..ServerConfig::new("m", template) }
    }

    const NEVER: Duration = Duration::from_secs(3600);

    #[test]
    fn half_closed_peers_are_told_from_gone_ones() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        for events in [false, true] {
            // A half-close: the client still reads what the server writes.
            let (mut reading, server) = connection(&listener);
            reading.shutdown(Shutdown::Write).unwrap();
            wait_for(&server, Peer::HalfClosed);
            let client = Client::new(server, Instant::now(), true, &config(NEVER, NEVER)).unwrap();
            assert!(client.begin(events) && client.is_there() && client.started());
            assert!(client.send("{}") && client.finish());
            drop(client);
            let mut got = String::new();
            reading.read_to_string(&mut got).unwrap();
            let content = if events { "\r\n\r\nA\r\ndata: {}\n\n\r\n0\r\n\r\n" } else { "\r\n\r\n2\r\n{}\r\n0\r\n\r\n" };
            assert!(got.starts_with("HTTP/1.1 200 OK\r\n") && got.contains(&content[4..]), "{got:?}");

            // A closed client answers the first write with a reset.
            let (closing, server) = connection(&listener);
            drop(closing);
            wait_for(&server, Peer::HalfClosed);
            let client = Client::new(server, Instant::now(), true, &config(NEVER, NEVER)).unwrap();
            assert!(!client.begin(events) && !client.is_there());
        }
    }

    #[test]
    fn connected_clients_get_nothing_until_they_waited_long() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let (mut reading, server) = connection(&listener);
        let client = Client::new(server, Instant::now(), true, &config(Duration::ZERO, NEVER)).unwrap();
        assert!(client.begin(false) && client.is_there() && client.keep_waiting(|| unreachable!()) && !client.started());
        // Started, it hears from the server at every heartbeat.
        assert!(client.start() && client.keep_waiting(|| "prefill 1/2".into()) && client.send("{}") && client.finish());
        drop(client);
        let mut got = String::new();
        reading.read_to_string(&mut got).unwrap();
        assert!(got.ends_with("\r\n\r\n1\r\n \r\n2\r\n{}\r\n0\r\n\r\n"), "{got:?}");

        // The time since it connected counts.
        let (mut reading, server) = connection(&listener);
        let client = Client::new(server, Instant::now(), true, &config(NEVER, Duration::ZERO)).unwrap();
        assert!(client.begin(true) && client.keep_waiting(|| "prefill 1/2".into()) && client.keep_waiting(|| unreachable!()));
        assert!(client.finish());
        drop(client);
        let mut got = String::new();
        reading.read_to_string(&mut got).unwrap();
        assert!(got.ends_with("\r\n\r\nF\r\n: prefill 1/2\n\n\r\n0\r\n\r\n"), "{got:?}");
    }
}
