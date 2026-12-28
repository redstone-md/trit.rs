//! Encoding core: added-token matching and byte-level BPE merging.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use super::{byte_level, check_id, falcon, format_err, AddedToken, Pair, Spec};
use crate::Result;

/// A part of the input: plain text or an added token.
pub(super) enum Segment<'a> {
    Text(&'a str),
    Added(u32),
}

/// Leftmost-longest matcher over added-token contents.
#[derive(Clone)]
pub(super) struct AddedMatcher {
    /// Tokens by decreasing length, so the first hit at a position is the longest.
    tokens: Vec<(String, u32)>,
    /// Bytes some token starts with.
    starts: [bool; 256],
}

impl AddedMatcher {
    pub(super) fn new<'a>(tokens: impl Iterator<Item = &'a AddedToken>) -> Self {
        let mut tokens: Vec<(String, u32)> = tokens.filter(|t| !t.content.is_empty()).map(|t| (t.content.clone(), t.id)).collect();
        tokens.sort_by_key(|(t, _)| Reverse(t.len()));
        let mut starts = [false; 256];
        for (t, _) in &tokens {
            starts[t.as_bytes()[0] as usize] = true;
        }
        Self { tokens, starts }
    }

    /// First match in `text` as `(start, end, id)`.
    fn find(&self, text: &str) -> Option<(usize, usize, u32)> {
        let bytes = text.as_bytes();
        (0..bytes.len())
            .filter(|&i| self.starts[bytes[i] as usize])
            .find_map(|i| self.tokens.iter().find(|(t, _)| bytes[i..].starts_with(t.as_bytes())).map(|(t, id)| (i, i + t.len(), *id)))
    }

    /// Append the segments of `text` to `out`.
    fn split<'a>(&self, mut text: &'a str, out: &mut Vec<Segment<'a>>) {
        while let Some((start, end, id)) = self.find(text) {
            if start > 0 {
                out.push(Segment::Text(&text[..start]));
            }
            out.push(Segment::Added(id));
            text = &text[end..];
        }
        if !text.is_empty() {
            out.push(Segment::Text(text));
        }
    }
}

/// Lookup tables derived from a [`Spec`].
#[derive(Clone)]
pub(super) struct Core {
    pub(super) spec: Spec,
    /// Byte-level token string → id.
    pub(super) ids: HashMap<String, u32>,
    /// Pair → (rank, merged id).
    pub(super) merges: HashMap<Pair, Pair>,
    /// Id of each single-byte token.
    pub(super) byte_ids: [Option<u32>; 256],
    /// Decoded bytes of every id.
    pub(super) bytes: Vec<Vec<u8>>,
    /// Added tokens matched on the raw text, then on the remaining pieces.
    pub(super) raw_added: AddedMatcher,
    pub(super) normalized_added: AddedMatcher,
}

impl Core {
    pub(super) fn new(spec: Spec) -> Result<Self> {
        let ids: HashMap<String, u32> = spec.vocab.iter().enumerate().filter_map(|(i, t)| Some((t.clone()?, i as u32))).collect();
        let token = |id: u32| {
            spec.vocab
                .get(id as usize)
                .and_then(Option::as_deref)
                .ok_or_else(|| format_err(format_args!("merge uses unknown token id {id}")))
        };
        let mut merges = HashMap::with_capacity(spec.merges.len());
        for (rank, &(a, b)) in spec.merges.iter().enumerate() {
            let merged = format!("{}{}", token(a)?, token(b)?);
            let id = *ids.get(&merged).ok_or_else(|| format_err(format_args!("merge result '{merged}' is not in the vocabulary")))?;
            merges.insert((a, b), (rank as u32, id));
        }
        let byte_ids = std::array::from_fn(|b| ids.get(&byte_level::byte_char(b as u8).to_string()).copied());
        let mut size = spec.vocab.len();
        for t in &spec.added_tokens {
            size = size.max(check_id(t.id)? as usize + 1);
        }
        let mut bytes: Vec<Vec<u8>> = spec.vocab.iter().map(|t| t.as_deref().map(byte_level::decode).unwrap_or_default()).collect();
        bytes.resize(size, Vec::new());
        for t in &spec.added_tokens {
            // The `ByteLevel` decoder maps added tokens too: Falcon3 has its
            // newline as one, spelled `Ċ`.
            bytes[t.id as usize] = byte_level::decode(&t.content);
        }
        let raw_added = AddedMatcher::new(spec.added_tokens.iter().filter(|t| !t.normalized));
        let normalized_added = AddedMatcher::new(spec.added_tokens.iter().filter(|t| t.normalized));
        Ok(Self { spec, ids, merges, byte_ids, bytes, raw_added, normalized_added })
    }

    pub(super) fn segments<'a>(&self, text: &'a str) -> Vec<Segment<'a>> {
        let mut raw = Vec::new();
        self.raw_added.split(text, &mut raw);
        let mut out = Vec::with_capacity(raw.len());
        for s in raw {
            match s {
                Segment::Text(t) => self.normalized_added.split(t, &mut out),
                added => out.push(added),
            }
        }
        out
    }

    /// Ids of one pre-tokenised piece.
    pub(super) fn encode_piece(&self, piece: &str) -> Vec<u32> {
        let isolated = |b: &u8| falcon::isolates_byte(self.spec.pre_tokenizer, *b);
        piece.as_bytes().chunk_by(|a, b| !isolated(a) && !isolated(b)).flat_map(|part| self.encode_bytes(part)).collect()
    }

    /// Ids of a piece, or of the part of one between isolated bytes.
    fn encode_bytes(&self, piece: &[u8]) -> Vec<u32> {
        if self.spec.ignore_merges {
            if let Some(&id) = self.ids.get(&byte_level::encode(piece)) {
                return vec![id];
            }
        }
        self.merge(piece.iter().filter_map(|&b| self.byte_ids[b as usize]).collect())
    }

    /// Apply merges one pair at a time, lowest rank first and leftmost among
    /// equal ranks (the order of `tokenizers`' `Word::merge_all`).
    fn merge(&self, mut sym: Vec<u32>) -> Vec<u32> {
        const END: usize = usize::MAX;
        let n = sym.len();
        if n < 2 {
            return sym;
        }
        let mut next: Vec<usize> = (1..n).chain([END]).collect();
        let mut prev: Vec<usize> = [END].into_iter().chain(0..n - 1).collect();
        let mut alive = vec![true; n];
        let mut heap = BinaryHeap::new();
        let push = |heap: &mut BinaryHeap<_>, sym: &[u32], left: usize, right: usize| {
            if let Some(&(rank, id)) = self.merges.get(&(sym[left], sym[right])) {
                heap.push(Reverse((rank, left, id)));
            }
        };
        for i in 0..n - 1 {
            push(&mut heap, &sym, i, i + 1);
        }
        while let Some(Reverse((_, left, id))) = heap.pop() {
            let right = next[left];
            // Skip entries whose pair has changed since they were queued.
            if !alive[left] || right == END || self.merges.get(&(sym[left], sym[right])).map(|m| m.1) != Some(id) {
                continue;
            }
            sym[left] = id;
            alive[right] = false;
            next[left] = next[right];
            if next[left] != END {
                prev[next[left]] = left;
                push(&mut heap, &sym, left, next[left]);
            }
            if prev[left] != END {
                push(&mut heap, &sym, prev[left], left);
            }
        }
        std::iter::successors(Some(0), |&i| Some(next[i]).filter(|&j| j != END)).map(|i| sym[i]).collect()
    }
}
