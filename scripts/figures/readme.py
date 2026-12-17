"""Draw the README figures into docs/assets, one light and one dark SVG each.

    python3 scripts/figures/readme.py          write the figures
    python3 scripts/figures/readme.py --check  fail if a written figure is out of date

Standard library only. The numbers are in data.py; each figure lives in its
own module and is drawn once per theme of svg.py. A figure with words is drawn
in English into docs/assets and in Russian into docs/assets/ru; the banner and
the terminal have none to translate and are drawn once.
"""

import sys
from pathlib import Path

# The figure modules are imported after this, so no __pycache__ is left beside them.
sys.dont_write_bytecode = True
import banner
import charts
import demo
import pipeline
import ternary
from svg import THEMES

# name: (draw(theme, lang), the languages it is drawn in; None: no words)
FIGURES = {"banner": (banner.build, [None]), "demo": (demo.build, [None]),
           "ternary": (ternary.build, ["en", "ru"]), "pipeline": (pipeline.build, ["en", "ru"]),
           "size": (charts.size_chart, ["en", "ru"]), "speed": (charts.speed_chart, ["en", "ru"])}
ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "assets"
SUBDIR = {None: "", "en": "", "ru": "ru"}


def main(args):
    check = args == ["--check"]
    if args and not check:
        sys.exit(__doc__)
    stale = []
    for name, (build, langs) in FIGURES.items():
        for lang in langs:
            for theme in THEMES:
                path = OUT / SUBDIR[lang] / f"{name}-{theme.name}.svg"
                svg = build(theme, lang)
                if check:
                    if not path.exists() or path.read_text(encoding="utf-8") != svg:
                        stale.append(path)
                else:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(svg, encoding="utf-8", newline="\n")
    if stale:
        sys.exit("out of date (run scripts/figures/readme.py): " + ", ".join(str(p.relative_to(ROOT)) for p in stale))


if __name__ == "__main__":
    main(sys.argv[1:])
