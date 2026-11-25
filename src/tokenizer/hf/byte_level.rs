//! GPT-2 `bytes_to_unicode`: every byte is shown as a printable character,
//! so byte-level BPE vocabularies can be stored as JSON strings. Printable
//! Latin-1 bytes stand for themselves; the other 68 bytes map, in order, to
//! U+0100 onwards (space is `Ġ`, newline `Ċ`).

/// Number of code points the mapping can produce.
const CHAR_LIMIT: usize = 0x100 + 68;

const fn is_printable(b: u32) -> bool {
    matches!(b, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF)
}

const fn byte_chars() -> [char; 256] {
    let mut table = ['\0'; 256];
    let mut shifted = 0;
    let mut b = 0;
    while b < 256 {
        let cp = if is_printable(b) {
            b
        } else {
            shifted += 1;
            0xFF + shifted
        };
        table[b as usize] = match char::from_u32(cp) {
            Some(c) => c,
            None => panic!("invalid code point"),
        };
        b += 1;
    }
    table
}

const fn char_bytes() -> [Option<u8>; CHAR_LIMIT] {
    let mut table = [None; CHAR_LIMIT];
    let mut b = 0;
    while b < 256 {
        table[BYTE_CHARS[b] as usize] = Some(b as u8);
        b += 1;
    }
    table
}

/// Character shown for each byte.
const BYTE_CHARS: [char; 256] = byte_chars();
/// Byte behind each character of the mapping, indexed by code point.
const CHAR_BYTES: [Option<u8>; CHAR_LIMIT] = char_bytes();

/// Character shown for byte `b`.
pub fn byte_char(b: u8) -> char {
    BYTE_CHARS[b as usize]
}

/// Byte-level string of raw bytes.
pub fn encode(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| byte_char(b)).collect()
}

/// Raw bytes of a byte-level token; a token with characters outside the
/// mapping is taken verbatim (as the `ByteLevel` decoder does).
pub fn decode(token: &str) -> Vec<u8> {
    token
        .chars()
        .map(|c| CHAR_BYTES.get(c as usize).copied().flatten())
        .collect::<Option<Vec<u8>>>()
        .unwrap_or_else(|| token.as_bytes().to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpt2_mapping() {
        assert_eq!(encode(b" hi\n!"), "ĠhiĊ!");
        assert_eq!(byte_char(0), 'Ā');
        assert_eq!(byte_char(0xAD), 'Ń');
        let all: Vec<u8> = (0..=255).collect();
        assert_eq!(decode(&encode(&all)), all);
        assert_eq!(decode("a b"), b"a b");
    }
}
