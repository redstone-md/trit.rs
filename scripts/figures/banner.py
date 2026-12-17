"""The README banner: the wordmark and the three ternary states.

It holds no words to translate, so both READMEs show the same file.
"""

from svg import STATE_LABEL, Svg, num

W, H = 830, 150

# "trit" in Inter Display ExtraBold (SIL Open Font License 1.1) as outlines, set
# at 100 px with the font's own spacing, baseline at y = 0: the wordmark looks
# the same whatever fonts the reader has. The dot of the i is a path of its own.
WORDMARK_SIZE, WORDMARK_ADVANCE, WORDMARK_TOP = 100, 145.26, -73.54
WORDMARK = (
    "M37.2 -51.6H26.6V-65.6H9.7V-51.6H0.9V-38.6H9.7V-14.5C9.7 -4.5 15.3 0 27.6 0H37.2V-13H31.3"
    "C27.6 -13 26.6 -14 26.6 -17.3V-38.6H37.2Z"
    "M43.9 0H60.7V-26.4C60.7 -33.7 64.8 -37.9 70.8 -37.9C73.3 -37.9 76.3 -37.8 77.5 -37.8V-51.7"
    "C76.1 -51.7 74.7 -51.8 72.9 -51.8C66 -51.8 62.2 -49 60.3 -42.5H60.2V-51.6H43.9Z"
    "M84 0H100.8V-51.6H84Z"
    "M143.2 -51.6H132.6V-65.6H115.8V-51.6H107V-38.6H115.8V-14.5C115.8 -4.5 121.3 0 133.7 0H143.2V-13"
    "H137.4C133.6 -13 132.6 -14 132.6 -17.3V-38.6H143.2Z"
)
WORDMARK_DOT = ("M92.3 -56.6C97.8 -56.6 101.6 -60.2 101.6 -65.1C101.6 -70 97.8 -73.5 92.3 -73.5"
                "C87 -73.5 83.1 -70 83.1 -65.1C83.1 -60.2 87 -56.6 92.3 -56.6Z")


def states(seed, n, zero_share=0.36):
    """`n` ternary states from a fixed linear congruential sequence."""
    out, x = [], seed
    for _ in range(n):
        x = (1103515245 * x + 12345) % 2**31
        u = x / 2**31
        out.append(0 if u < zero_share else (1 if u < (1 + zero_share) / 2 else -1))
    return out


def state_chips(svg, x, y, size, gap):
    """−1, 0 and +1 as labelled squares."""
    t = svg.t
    for v in (-1, 0, 1):
        svg.rect(x, y, size, size, t.state(v), rx=size * 0.22)
        svg.text(x + size / 2, y + size * 0.66, STATE_LABEL[v], size * 0.44, fill=t.on_state(v), weight=700,
                 anchor="middle")
        x += size + gap


def build(t, lang=None):
    svg = Svg(t, W, H, "trit", "trit: ternary LLMs in Rust. Weights take one of three values: -1, 0 or +1.")
    svg.gradient("bg", [(0.35, t.card), (1, t.glow)])
    svg.rect(0.5, 0.5, W - 1, H - 1, "url(#bg)", rx=16, stroke=t.hair, sw=1)

    # A matrix of ternary weights fading in from the left.
    cols, rows, cell, gap = 10, 5, 17, 6
    pitch = cell + gap
    x0, y0 = W - 36 - cols * pitch + gap, (H - rows * pitch + gap) / 2
    for i, v in enumerate(states(20241, cols * rows)):
        r, c = divmod(i, cols)
        fade = (c + 1) / cols
        svg.rect(x0 + c * pitch, y0 + r * pitch, cell, cell, t.state(v), rx=4, opacity=0.08 + 0.92 * fade**1.6)

    # The wordmark, centred on the banner's height, then the three states on its x-height.
    k = 1.22
    x, base = 44, H / 2 - WORDMARK_TOP * k / 2
    place = f"translate({num(x)} {num(base)}) scale({num(k)})"
    svg.el("path", dict(d=WORDMARK, fill=t.ink, transform=place))
    svg.el("path", dict(d=WORDMARK_DOT, fill=t.pos, transform=place))
    chip = 46
    state_chips(svg, x + WORDMARK_ADVANCE * k + 26, base - 51.6 * k / 2 - chip / 2, chip, 8)
    return svg.render()
