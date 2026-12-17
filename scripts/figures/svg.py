"""SVG building blocks of the README figures: colour themes, shapes and text.

Every figure is drawn once per theme, so the light and dark files differ only
in the colours below. Output is plain text built in a fixed order, so the same
input always gives the same bytes.
"""

from dataclasses import dataclass
from xml.sax.saxutils import escape

SANS = '-apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans", Helvetica, Arial, sans-serif'
MONO = 'ui-monospace, SFMono-Regular, "SF Mono", Menlo, Consolas, "Liberation Mono", monospace'


@dataclass(frozen=True)
class Theme:
    """Colour roles of one page background (GitHub's light or dark theme).

    `pos`, `zero` and `neg` are the three ternary states: a warm/cool pair
    around a neutral midpoint that recedes towards the page. `pos` is also
    trit's accent; `ctx` is the grey of the things trit is compared with.
    White text on `pos` and `neg` has a contrast of at least 4.5:1, and
    `pos`, `neg` and `ctx` stand at least 3:1 against the page.
    """

    name: str
    page: str  # page colour of the theme, for reference: figures are transparent
    ink: str  # primary text
    ink2: str  # secondary text: subtitles, axis labels, notes
    hair: str  # card outlines, axes
    grid: str  # gridlines
    card: str  # card fill
    pos: str  # +1, trit's accent
    neg: str  # -1
    zero: str  # 0, the neutral midpoint
    ctx: str  # bars of the things compared with
    on_fill: str  # text on pos and neg fills
    pos_ink: str  # text in the accent colour: pos, lightened on the dark page
    glow: str  # tint of the accent: banner gradient, the model file

    def state(self, v):
        """Fill of the ternary state `v` (-1, 0 or +1)."""
        return {1: self.pos, 0: self.zero, -1: self.neg}[v]

    def on_state(self, v):
        """Text colour on the fill of state `v`."""
        return self.ink if v == 0 else self.on_fill


LIGHT = Theme(
    name="light",
    page="#ffffff",
    ink="#1f2328",
    ink2="#59636e",
    hair="#d1d9e0",
    grid="#e8ecf0",
    card="#f6f8fa",
    pos="#0f766e",
    neg="#c2410c",
    zero="#afb8c1",
    ctx="#8c959f",
    on_fill="#ffffff",
    pos_ink="#0f766e",
    glow="#e3f4f1",
)

DARK = Theme(
    name="dark",
    page="#0d1117",
    ink="#e6edf3",
    ink2="#a1aab5",
    hair="#3d444d",
    grid="#262c36",
    card="#151b23",
    pos="#0f766e",
    neg="#c2410c",
    zero="#4b535d",
    ctx="#5c636d",
    on_fill="#ffffff",
    pos_ink="#14b8a6",
    glow="#0f2a2a",
)

THEMES = (LIGHT, DARK)
STATE_LABEL = {1: "+1", 0: "0", -1: "−1"}

# Advance widths of Helvetica/Arial for ASCII 32..126, in thousandths of an em,
# to size boxes around text; the figures leave room for wider system fonts.
_WIDTHS = [
    278, 278, 355, 556, 556, 889, 667, 191, 333, 333, 389, 584, 278, 333, 278, 278,
    556, 556, 556, 556, 556, 556, 556, 556, 556, 556, 278, 278, 584, 584, 584, 556,
    1015, 667, 667, 722, 722, 667, 611, 778, 722, 278, 500, 667, 556, 833, 722, 778,
    667, 778, 722, 667, 611, 722, 667, 944, 667, 667, 611, 278, 278, 278, 469, 556,
    333, 556, 556, 500, 556, 556, 278, 556, 556, 222, 222, 500, 222, 833, 556, 556,
    556, 556, 333, 500, 278, 556, 500, 722, 500, 500, 500, 334, 260, 334, 584,
]
_OTHER = {"·": 278, "×": 584, "−": 584, "≈": 584, "→": 1000, "÷": 584, "…": 1000, "\u202f": 200}
# The same for Cyrillic (Arial's metrics), А..Я and а..я with Ё and ё after Е and е.
_CYRILLIC = dict(zip("АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯабвгдеёжзийклмнопрстуфхцчшщъыьэюя", [
    667, 656, 667, 542, 677, 667, 667, 923, 604, 719, 719, 583, 656, 833, 722, 778, 719, 667, 722, 611,
    635, 760, 667, 740, 667, 917, 938, 792, 885, 656, 719, 1010, 722, 556, 573, 531, 365, 583, 556, 556,
    669, 458, 559, 559, 438, 583, 688, 552, 556, 542, 556, 500, 458, 500, 823, 500, 573, 521, 802, 823,
    625, 719, 521, 510, 750, 542]))


def char_width(c):
    """Advance width of `c` in thousandths of an em (600 for characters not listed)."""
    if 32 <= ord(c) < 127:
        return _WIDTHS[ord(c) - 32]
    return _CYRILLIC.get(c) or _OTHER.get(c, 600)


def text_width(s, size, bold=False, mono=False):
    """Estimated rendered width of `s` in pixels."""
    if mono:
        return 0.6 * size * len(s)
    return sum(map(char_width, s)) * size / 1000 * (1.08 if bold else 1.0)


def check_fit(s, size, room, bold=False, mono=False):
    """Fail unless `s` fits in `room` pixels in fonts up to 15% wider than Helvetica."""
    if text_width(s, size, bold, mono) * (1.02 if mono else 1.15) > room:
        raise ValueError(f"{s!r} at {size}px does not fit in {room}px")


def num(v):
    """A coordinate or size with at most two decimals and no trailing zeros."""
    s = f"{v:.2f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def fmt(v, digits=2, lang="en"):
    """A data value as printed in a figure: `digits` decimals, thousands separated.

    In Russian the decimal mark is a comma and only numbers of five digits or
    more are grouped, by a narrow no-break space.
    """
    s = f"{v:,.{digits}f}"
    if lang != "ru":
        return s
    whole = s.split(".")[0].replace(",", "").lstrip("-")
    return s.replace(",", "\u202f" if len(whole) > 4 else "").replace(".", ",")


def _attrs(attrs):
    out = []
    for key, value in attrs.items():
        if value is None:
            continue
        if isinstance(value, (float, int)) and not isinstance(value, bool):
            value = num(value)
        out.append(f'{key.rstrip("_").replace("_", "-")}="{escape(str(value), {chr(34): "&quot;"})}"')
    return (" " + " ".join(out)) if out else ""


class Svg:
    """An SVG document of `width` × `height` pixels, built element by element."""

    def __init__(self, theme, width, height, title, desc):
        self.t = theme
        self.width, self.height = width, height
        self.title, self.desc = title, desc
        self.defs = []
        self.body = []

    def el(self, tag, attrs=None, text=None, defs=False):
        """Append `<tag attrs>text</tag>` (or a self-closing tag) on one line."""
        line = f"<{tag}{_attrs(attrs or {})}"
        line += f">{text}</{tag}>" if text is not None else "/>"
        (self.defs if defs else self.body).append(line)

    def gradient(self, gid, stops, x2=1, y2=0):
        """A linear gradient `url(#gid)` through `(offset, colour)` stops."""
        self.defs.append(f'<linearGradient id="{gid}" x1="0" y1="0" x2="{x2}" y2="{y2}">')
        for offset, color in stops:
            self.el("stop", dict(offset=offset, stop_color=color), defs=True)
        self.defs.append("</linearGradient>")

    def rect(self, x, y, w, h, fill, rx=None, stroke=None, sw=None, opacity=None):
        self.el("rect", dict(x=x, y=y, width=w, height=h, rx=rx, fill=fill, stroke=stroke,
                             stroke_width=sw, opacity=opacity))

    def bar(self, x, y, w, h, fill, r=4):
        """A horizontal bar from the baseline at `x`: square there, rounded at its end."""
        if w <= 0:
            return
        r = min(r, w, h / 2)
        d = (f"M{num(x)} {num(y)}H{num(x + w - r)}A{num(r)} {num(r)} 0 0 1 {num(x + w)} {num(y + r)}"
             f"V{num(y + h - r)}A{num(r)} {num(r)} 0 0 1 {num(x + w - r)} {num(y + h)}H{num(x)}Z")
        self.el("path", dict(d=d, fill=fill))

    def line(self, x1, y1, x2, y2, stroke, sw=1, cap=None):
        self.el("line", dict(x1=x1, y1=y1, x2=x2, y2=y2, stroke=stroke, stroke_width=sw,
                             stroke_linecap=cap))

    def path(self, d, stroke=None, sw=None, fill="none", cap="round", join="round"):
        self.el("path", dict(d=d, fill=fill, stroke=stroke, stroke_width=sw,
                             stroke_linecap=cap if stroke else None,
                             stroke_linejoin=join if stroke else None))

    def circle(self, cx, cy, r, fill, stroke=None, sw=None):
        self.el("circle", dict(cx=cx, cy=cy, r=r, fill=fill, stroke=stroke, stroke_width=sw))

    def text(self, x, y, s, size, fill=None, weight=None, anchor=None, mono=False, spacing=None,
             length=None, fit=None):
        """Text at baseline `y`; `s` is a string or a list of `(string, attrs)` runs.

        With `fit`, fail unless the text fits in `fit` pixels in fonts up to 15%
        wider than Helvetica (DejaVu Sans, the widest common fallback). With
        `length`, every font draws it exactly that wide.
        """
        plain = s if isinstance(s, str) else "".join(part for part, _ in s)
        if fit is not None:
            check_fit(plain, size, fit, bool(weight), mono)
        if isinstance(s, str):
            content = escape(s)
        else:
            content = "".join(f"<tspan{_attrs(a)}>{escape(part)}</tspan>" if a else escape(part)
                              for part, a in s)
        self.el("text", dict(x=x, y=y, class_="m" if mono else None, font_size=size,
                             font_weight=weight, text_anchor=anchor, letter_spacing=spacing,
                             textLength=length, lengthAdjust="spacingAndGlyphs" if length else None,
                             fill=fill or self.t.ink), content)

    def arrow(self, x1, y1, x2, y2, color, sw=1.5, head=6):
        """A straight arrow from (x1, y1) to (x2, y2) with an open head."""
        self.line(x1, y1, x2, y2, color, sw, cap="round")
        dx, dy = x2 - x1, y2 - y1
        length = (dx * dx + dy * dy) ** 0.5
        ux, uy = dx / length, dy / length
        bx, by = x2 - ux * head, y2 - uy * head
        px, py = -uy * head * 0.7, ux * head * 0.7
        self.path(f"M{num(bx + px)} {num(by + py)}L{num(x2)} {num(y2)}L{num(bx - px)} {num(by - py)}",
                  stroke=color, sw=sw)

    def render(self):
        head = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}" '
                f'viewBox="0 0 {self.width} {self.height}" role="img" aria-labelledby="title desc">')
        style = f"<style>text{{font-family:{SANS}}}.m{{font-family:{MONO}}}</style>"
        lines = [head, f'<title id="title">{escape(self.title)}</title>',
                 f'<desc id="desc">{escape(self.desc)}</desc>', style]
        if self.defs:
            lines += ["<defs>", *self.defs, "</defs>"]
        return "\n".join(lines + self.body + ["</svg>"]) + "\n"
