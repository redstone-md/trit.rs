mod replies;

use super::*;

const TAIL: &[u8] = b"</answer>";

/// Any number of `x`, then [`TAIL`].
#[derive(Clone)]
struct XsThenTail {
    written: usize,
}

impl XsThenTail {
    fn feed(&mut self, bytes: &[u8]) -> bool {
        bytes.iter().all(|&b| match self.written {
            0 if b == b'x' => true,
            n if n < TAIL.len() && TAIL[n] == b => {
                self.written += 1;
                true
            }
            _ => false,
        })
    }
}

impl Constraint for XsThenTail {
    fn allows(&self, bytes: &[u8]) -> bool {
        self.clone().feed(bytes)
    }
    fn advance(&mut self, bytes: &[u8]) {
        self.feed(bytes);
    }
    fn can_end(&self) -> bool {
        self.written == TAIL.len()
    }
    fn completion(&self) -> Option<Vec<u8>> {
        Some(TAIL[self.written..].to_vec())
    }
    fn completion_after(&self, bytes: &[u8]) -> Option<Vec<u8>> {
        let mut c = self.clone();
        c.feed(bytes).then(|| c.completion()).flatten()
    }
}

/// Token 0 is `x`, 1 the whole [`TAIL`], 2 the end of turn, `3 + b` byte `b`.
struct Words;

impl Tokenizer for Words {
    fn encode(&self, text: &str) -> Vec<u32> {
        match text.as_bytes() {
            t if t == TAIL => vec![1],
            t => t.iter().map(|&b| if b == b'x' { 0 } else { 3 + u32::from(b) }).collect(),
        }
    }
    fn decode_bytes(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter()
            .flat_map(|&t| match t {
                0 => b"x".to_vec(),
                1 => TAIL.to_vec(),
                2 => Vec::new(),
                b => vec![(b - 3) as u8],
            })
            .collect()
    }
    fn vocab_size(&self) -> usize {
        3 + 256
    }
    fn eos_id(&self) -> Option<u32> {
        Some(2)
    }
}

#[test]
fn the_completion_is_counted_in_tokens() {
    // The model wants `x`; the 9-byte tail is a single token.
    let choose = |budget: usize, wants: usize| {
        let mut sampler = Sampler::new(SamplingConfig::greedy());
        let mut logits = vec![0.0; Words.vocab_size()];
        logits[wants] = 10.0;
        let mut constraint = XsThenTail { written: 0 };
        let mut guide = Guide { constraint: &mut constraint, tokenizer: &Words };
        let mut closing = Closing::new(sampler.config());
        let token = guide.choose(&mut sampler, &logits, &[], budget, &mut closing, |t| t == 2);
        (token.unwrap(), closing.cut)
    };
    // Room for `x`, the tail and the end of turn: the model's choice stands
    // (counting the tail as 9 tokens closed it at once).
    assert_eq!(choose(3, 0), (0, false));
    assert_eq!(choose(200, 0), (0, false));
    // Only the tail and the end of turn fit: it is written, and the reply cut.
    assert_eq!(choose(2, 0), (1, true));
    assert_eq!(choose(1, 0), (1, true));
    // A model that writes the tail itself is not cut.
    assert_eq!(choose(2, 1), (1, false));
    // Nor one whose token the constraint does not allow (byte `/`).
    assert!(!choose(200, 3 + b'/' as usize).1);
}

#[test]
fn the_completion_is_written_without_banned_tokens() {
    // The model wants the banned tokens most, then `x`.
    let run = |banned: &[u32], budget: usize| {
        let mut logits = vec![0.0; Words.vocab_size()];
        logits[0] = 10.0;
        banned.iter().for_each(|&t| logits[t as usize] = 20.0);
        let logit_bias = banned.iter().map(|&t| (t, -100.0)).collect();
        let mut sampler = Sampler::new(SamplingConfig { logit_bias, ..SamplingConfig::greedy() });
        let mut constraint = XsThenTail { written: 0 };
        let mut guide = Guide { constraint: &mut constraint, tokenizer: &Words };
        let mut closing = Closing::new(sampler.config());
        let tokens: Vec<u32> =
            (1..=budget).rev().map_while(|b| guide.choose(&mut sampler, &logits, &[], b, &mut closing, |t| t == 2)).collect();
        assert!(!tokens.iter().any(|t| banned.contains(t)), "{tokens:?}");
        (String::from_utf8(Words.decode_bytes(&tokens)).unwrap(), closing.cut)
    };
    // The tail as one token, and byte by byte, which needs room for 9.
    assert_eq!(run(&[], 12), ("x".repeat(10) + "</answer>", true));
    assert_eq!(run(&[1], 12), ("xx</answer>".to_string(), true));
    assert_eq!(run(&[1], 300), ("x".repeat(290) + "</answer>", true));
    // Without `<` the tail cannot be written: the text goes on to the limit.
    assert_eq!(run(&[1, 3 + u32::from(b'<')], 12), ("x".repeat(12), false));
}
