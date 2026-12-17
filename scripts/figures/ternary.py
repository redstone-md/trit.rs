"""How a weight becomes ternary, how it is stored and how the kernels use it.

The steps follow src/quant (absmean RoundClip, the 2-bit `Planar2` codes
`w + 1`, four to a byte) and src/kernels (int8 dot products in which +1 adds
an activation, 0 skips it and -1 subtracts it). The words of the figure are
in TEXT, one table per language; the numbers are computed.
"""

from data import WEIGHTS
from svg import STATE_LABEL, Svg, fmt

W = 830
CARD_W, CARD_H, GAP_X, GAP_Y = 394, 190, 40, 18
H = 2 * CARD_H + GAP_Y + 2
PAD = 24  # left padding of a card

TEXT = {
    "en": dict(
        title="From a 16-bit weight to an integer dot product",
        cards=[("16-bit weights", "as a checkpoint stores them"),
               ("−1, 0 or +1", "w ÷ mean|w|, rounded"),
               ("2 bits each", "4 per byte, 8× smaller than f16"),
               ("Integer sums", "on int8 activations x")],
        f16="1 × f16", ternary="8 × ternary",
        verbs=("add x", "skip", "subtract x"),
        desc=("Four steps. 1: 16-bit weights such as {weights}. 2: each becomes -1, 0 or +1 times a "
              "scale s = mean |w| = {s}. 3: stored as 2-bit codes w + 1, four per byte, so eight "
              "weights take the 16 bits of one f16 weight. 4: with int8 activations x, +1 adds x, "
              "0 skips it and -1 subtracts it."),
    ),
    "ru": dict(
        title="От 16-битного веса к целочисленному скалярному произведению",
        cards=[("16-битные веса", "как их хранит чекпоинт"),
               ("−1, 0 или +1", "w ÷ mean|w| с округлением"),
               ("2 бита на вес", "4 в байте, в 8 раз меньше f16"),
               ("Целые суммы", "на int8-активациях x")],
        f16="1 × f16", ternary="8 × тернарных",
        verbs=("прибавить x", "пропустить", "вычесть x"),
        desc=("Четыре шага. 1: 16-битные веса, например {weights}. 2: каждый становится -1, 0 или +1, "
              "умноженным на масштаб s = mean |w| = {s}. 3: хранится 2-битным кодом w + 1, по четыре в "
              "байте, так что восемь весов занимают 16 бит одного веса f16. 4: на int8-активациях x "
              "+1 прибавляет x, 0 пропускает его, -1 вычитает."),
    ),
}


def absmean(ws):
    """The BitNet b1.58 scale of src/quant: mean |w|."""
    return sum(abs(w) for w in ws) / len(ws)


def round_clip(w, s):
    """`RoundClip(w / s, -1, 1)`, rounding halves away from zero as Rust does."""
    q = w / s
    q = int(abs(q) + 0.5) * (1 if q >= 0 else -1)
    return max(-1, min(1, q))


def card(svg, i, title, line):
    """Card `i` (0-based, two per row) with its number, title and one line.

    Returns the (x, y) at which its picture starts.
    """
    t = svg.t
    x, y = 1 + (i % 2) * (CARD_W + GAP_X), 1 + (i // 2) * (CARD_H + GAP_Y)
    svg.rect(x, y, CARD_W, CARD_H, t.card, rx=14, stroke=t.hair, sw=1)
    room = CARD_W - 2 * PAD
    svg.circle(x + PAD + 13, y + 32, 13, t.ink)
    svg.text(x + PAD + 13, y + 38, str(i + 1), 16, fill=t.page, weight=700, anchor="middle")
    svg.text(x + PAD + 36, y + 39, title, 20, weight=700, fit=room - 36)
    svg.text(x + PAD, y + 70, line, 17, fill=t.ink2, fit=room)
    if i % 2:
        mid = y + CARD_H / 2
        svg.arrow(x - GAP_X + 9, mid, x - 9, mid, t.ink2, sw=1.75, head=6)
    return x + PAD, y + 90


def grid(svg, x, y, cells, mono):
    """Four columns of two cells; `cells` holds (text, fill, ink) per cell."""
    cw, ch, gx, gy = 72, 32, 10, 10
    for k, (s, fill, ink) in enumerate(cells):
        r, c = divmod(k, 4)
        cx, cy = x + c * (cw + gx), y + r * (ch + gy)
        svg.rect(cx, cy, cw, ch, fill, rx=6, stroke=svg.t.hair if mono else None, sw=1 if mono else None)
        svg.text(cx + cw / 2, cy + ch / 2 + 6, s, 17 if mono else 18, fill=ink, anchor="middle", mono=mono,
                 weight=None if mono else 700)


def bits(svg, x, y, states):
    """16 bits in pairs: one f16 weight (`states` None) or eight 2-bit weights."""
    t = svg.t
    cell, inner, outer = 9, 2, 6
    for k in range(16):
        svg.rect(x, y, cell, 30, t.state(states[k // 2]) if states else t.zero, rx=2)
        x += cell + (inner if k % 2 == 0 else outer)


def build(t, lang="en"):
    tx = TEXT[lang]
    s = absmean(WEIGHTS)
    q = [round_clip(w, s) for w in WEIGHTS]
    desc = tx["desc"].format(weights=", ".join(fmt(w, 2, lang) for w in WEIGHTS), s=fmt(s, 2, lang))
    svg = Svg(t, W, H, tx["title"], desc)
    cards = tx["cards"]

    x, y = card(svg, 0, *cards[0])
    grid(svg, x, y, [(fmt(w, 2, lang).replace("-", "−"), t.page, t.ink) for w in WEIGHTS], True)

    x, y = card(svg, 1, *cards[1])
    grid(svg, x, y, [(STATE_LABEL[v], t.state(v), t.on_state(v)) for v in q], False)

    x, y = card(svg, 2, *cards[2])
    for k, (label, states) in enumerate(((tx["f16"], None), (tx["ternary"], q))):
        svg.text(x, y + 22 + 44 * k, label, 16, fill=t.ink2, fit=132)
        bits(svg, x + 140, y + 1 + 44 * k, states)

    x, y = card(svg, 3, *cards[3])
    for k, (v, verb) in enumerate(zip((1, 0, -1), tx["verbs"])):
        ry = y - 6 + k * 30
        svg.rect(x, ry, 44, 25, t.state(v), rx=6)
        svg.text(x + 22, ry + 18.5, STATE_LABEL[v], 17, fill=t.on_state(v), weight=700, anchor="middle")
        svg.text(x + 58, ry + 18.5, verb, 17, fit=CARD_W - 2 * PAD - 58)
    return svg.render()
