"""A terminal running the quick start's `trit generate`, with its real output.

The transcript is in data.py. It holds no words to translate, so both READMEs
show the same file.
"""

import textwrap

import data
from svg import Svg

W = 830
NBSP = "\u00a0"  # SVG collapses runs of ordinary spaces; the timing lines are aligned with them
BAR, PAD, LINE, SIZE = 38, 24, 27, 16
COLS = 76  # characters per line: 16 px monospace fonts are 8.8 to 9.9 px wide


def build(t, lang=None):
    out = data.DEMO_OUTPUT
    assert out.startswith(data.DEMO_PROMPT)
    lines = textwrap.wrap(out, COLS)
    h = BAR + PAD + LINE * (len(lines) + len(data.DEMO_TIMINGS) + 2) + PAD - 8
    desc = f"$ {data.DEMO_COMMAND}\n{out}\n" + "\n".join(data.DEMO_TIMINGS)
    svg = Svg(t, W, h, "trit generate in a terminal", desc)
    svg.rect(0.5, 0.5, W - 1, h - 1, t.card, rx=12, stroke=t.hair, sw=1)
    svg.line(0.5, BAR, W - 0.5, BAR, t.hair, 1)
    for k, v in enumerate((-1, 0, 1)):
        svg.circle(22 + 20 * k, BAR / 2, 6, t.state(v))

    y = BAR + PAD + 8
    svg.text(PAD, y, [("$" + NBSP, {"fill": t.ink2}), (data.DEMO_COMMAND, {})], SIZE, mono=True, weight=600,
             fit=W - 2 * PAD)
    # The prompt is echoed in the secondary colour, the sampled continuation in the primary one.
    prompt = len(data.DEMO_PROMPT)
    for line in lines:
        y += LINE
        runs = [(line, {})]
        if prompt > 0:
            runs = [(line[:prompt], {"fill": t.ink2}), (line[prompt:].replace(" ", NBSP, 1), {})]
            prompt -= len(line) + 1
        svg.text(PAD, y, [r for r in runs if r[0]], SIZE, mono=True, fit=W - 2 * PAD)
    y += LINE
    for timing in data.DEMO_TIMINGS:
        y += LINE
        svg.text(PAD, y, timing.replace(" ", NBSP), SIZE, fill=t.ink2, mono=True, fit=W - 2 * PAD)
    return svg.render()
