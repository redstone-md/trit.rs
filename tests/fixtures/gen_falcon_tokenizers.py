#!/usr/bin/env python3
"""Generates token ids of the Falcon3 and Falcon-E pre-tokenizer chains.

The reference is HuggingFace `tokenizers` (0.22). Its merges are trained
without any pre-tokenisation, so they reach across every boundary: a piece
split in the wrong place gives other ids.

Usage: python3 tests/fixtures/gen_falcon_tokenizers.py   (needs `tokenizers`)
"""
import json, os, random
from tokenizers import Tokenizer, models, pre_tokenizers, trainers

LETTERS = r"\p{Lm}\p{Lo}\p{M}"
FALCON_E = (rf"[^\r\n\p{{L}}\p{{N}}]?[\p{{Lu}}\p{{Lt}}{LETTERS}]*[\p{{Ll}}{LETTERS}]+"
            rf"|[^\r\n\p{{L}}\p{{N}}]?[\p{{Lu}}\p{{Lt}}{LETTERS}]+[\p{{Ll}}{LETTERS}]*"
            r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")
PUNCTUATION = {"type": "Punctuation", "behavior": "Contiguous"}


def byte_level(use_regex):
    return {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": use_regex}


def split(regex):
    return {"type": "Split", "pattern": {"Regex": regex}, "behavior": "Isolated", "invert": False}


# As in tiiuae/Falcon3-1B-Instruct-1.58bit and tiiuae/Falcon-E-1B-Base.
CHAINS = {
    "falcon3": [PUNCTUATION, byte_level(True), {"type": "Digits", "individual_digits": True}],
    "falcone": [PUNCTUATION, split(FALCON_E), byte_level(False), split("[0-9]")],
}
TEXTS = [
    "Hello world, it's 42! We'll see McDonald's HTTPServer in 2024.",
    "camelCase PascalCase SCREAMING_CASE iPhone XMLHttpRequest2 aBcDeF",
    "  a  b   \n\n  c  \t\tfoo();\r\n",
    "x = y/2; // comment\n/usr/bin/env\n\n    return 0;\r\n}",
    "Привет, МИР! Ещё раз: ПриВет 12,5 км² и ½ кг",
    "日本語のテキスト、カタカナ。한국어 문장입니다 中文123字",
    "العربية ١٢٣ हिन्दी में २०२४ ไทย๑๒",
    "ǅungla Ǉubav ǲ ªº ʰello e\u0301cole E\u0301COLE \u0301x",
    "10³ m² x¹ ¼ ½ ¾ ²³ Ⅳ ⅷ ① 三",
    "🙂🙂 ok 👩‍👩‍👧 — “quoted” «guillemets» …",
    "a_b-c.d@e#f$g%h^i&j*(k) [l] {m} <n> `o` ~p | \\q",
    " \u00a0\u2003x \u3000 y\u2028z\u0085w",
    "I'M he'S DON'T 'tis 'Re", "", " ", "\n", "A", "aA", "Aa", " A", " Aé", "\u0301", " \u0301", "///\n//",
]
POOL = list("aAbZz  \n\r\t'./,-_019") + ["é", "É", "я", "Я", "ǅ", "ʰ", "ª", "中", "\u0301", "²", "½", "٣", "—", "€", "🙂", "\u00a0", "ß"]


def main():
    rng = random.Random(3)
    texts = TEXTS + ["".join(rng.choices(POOL, k=rng.randint(2, 24))) for _ in range(300)]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)
    trainer = trainers.BpeTrainer(vocab_size=1100, min_frequency=2, initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts * 2, trainer)
    model = json.loads(tok.to_str())
    chains = {name: {"type": "Sequence", "pretokenizers": chain} for name, chain in CHAINS.items()}
    ids = {}
    for name, chain in chains.items():
        reference = Tokenizer.from_str(json.dumps({**model, "pre_tokenizer": chain}))
        ids[name] = [reference.encode(t, add_special_tokens=False).ids for t in texts]
    cases = [{"text": t, **{name: ids[name][i] for name in chains}} for i, t in enumerate(texts)]
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "falcon_tokenizers.json")
    with open(path, "w") as f:
        json.dump({"tokenizer": model, "pre_tokenizers": chains, "cases": cases}, f, separators=(",", ":"))
        f.write("\n")


main()
