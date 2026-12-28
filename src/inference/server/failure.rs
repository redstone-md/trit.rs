//! Requests that fail, as the OpenAI API reports them.

use serde_json::{json, Value};

use super::api;
use super::http::HttpError;
use crate::TritError;

/// HTTP status of an answer.
pub(super) type Status = u16;

/// A failed request.
#[derive(Debug)]
pub(super) struct Failure {
    pub status: Status,
    /// OpenAI error type.
    kind: &'static str,
    pub message: String,
    /// OpenAI error code, which clients tell errors apart by.
    code: Option<&'static str>,
    /// Tokens of a prompt too long for the context, and those the context holds.
    tokens: Option<(usize, usize)>,
}

impl Failure {
    /// Status logged for a request whose client is gone (none is sent).
    const CANCELLED: Status = 499;

    pub fn new(status: Status, kind: &'static str, message: impl Into<String>) -> Self {
        Self { status, kind, message: message.into(), code: None, tokens: None }
    }

    pub fn bad(message: impl Into<String>) -> Self {
        Self::new(400, "invalid_request_error", message)
    }

    pub fn unauthorized() -> Self {
        Self { code: Some("invalid_api_key"), ..Self::new(401, "authentication_error", "invalid or missing API key") }
    }

    /// A prompt of `prompt` tokens does not fit the context of `context`
    /// tokens, of which `why` says more. Clients that shorten the
    /// conversation by themselves look for the code or for the words
    /// "prompt is too long" or "maximum context length" in the message.
    pub fn too_long(prompt: usize, context: usize, why: &str) -> Self {
        let message = format!(
            "prompt is too long: {prompt} tokens, but this model's maximum context length is {context} tokens{why}; \
             shorten it or restart the server with a larger --ctx"
        );
        Self { code: Some("context_length_exceeded"), tokens: Some((prompt, context)), ..Self::bad(message) }
    }

    /// The client is gone: there is nobody to report it to.
    pub fn cancelled() -> Self {
        Self::new(Self::CANCELLED, "cancelled", "the client disconnected")
    }

    pub fn is_cancelled(&self) -> bool {
        self.status == Self::CANCELLED
    }

    /// The error as a response body or stream event.
    pub fn body(&self) -> Value {
        let mut body = api::error_body(&self.message, self.kind, self.code);
        if let Some((prompt, context)) = self.tokens {
            // As llama.cpp reports them.
            (body["error"]["n_prompt_tokens"], body["error"]["n_ctx"]) = (json!(prompt), json!(context));
        }
        body
    }
}

/// `status` as the log shows it.
pub(super) fn outcome(status: Status) -> String {
    match status {
        Failure::CANCELLED => "cancelled".into(),
        status => status.to_string(),
    }
}

impl From<TritError> for Failure {
    fn from(e: TritError) -> Self {
        match e {
            TritError::Config(m) => Self::bad(m),
            TritError::Json(e) => Self::bad(format!("invalid JSON: {e}")),
            TritError::Cancelled => Self::cancelled(),
            e => Self::new(500, "server_error", e.to_string()),
        }
    }
}

impl From<HttpError> for Failure {
    fn from(e: HttpError) -> Self {
        let kind = if e.status >= 500 { "server_error" } else { "invalid_request_error" };
        Self::new(e.status, kind, e.message)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn errors_carry_the_codes_clients_look_for() {
        let e = Failure::too_long(300, 128, "").body();
        assert_eq!((&e["error"]["code"], &e["error"]["type"]), (&json!("context_length_exceeded"), &json!("invalid_request_error")));
        assert_eq!((&e["error"]["n_prompt_tokens"], &e["error"]["n_ctx"]), (&json!(300), &json!(128)));
        let message = e["error"]["message"].as_str().unwrap();
        assert!(
            message.starts_with("prompt is too long: 300 tokens") && message.contains("maximum context length is 128 tokens;"),
            "{message}"
        );
        assert_eq!(Failure::unauthorized().body()["error"]["code"], "invalid_api_key");
        let other = Failure::bad("no").body();
        assert!(other["error"]["code"].is_null() && other["error"].get("n_ctx").is_none(), "{other}");
    }

    #[test]
    fn requests_of_gone_clients_are_no_answers() {
        let f = Failure::from(TritError::Cancelled);
        assert!(f.is_cancelled());
        assert_eq!((outcome(f.status), outcome(200)), ("cancelled".into(), "200".into()));
    }
}
