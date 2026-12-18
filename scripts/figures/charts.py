"""The two charts: file sizes of one model, and speed against llama.cpp.

Horizontal bars from one baseline, values printed on the bars, trit in the
accent and what it is compared with in grey (one series is the point). The
words are in TEXT, one table per language; the numbers come from data.py.
"""

import data
from svg import Svg, check_fit, fmt, num, text_width

W = 830
STATUS_WARNING = "#fbb315"  # the method's fixed warning colour, always with an icon and words

TEXT = {
    "en": dict(
        size_title="Ternary-Bonsai-1.7B on disk",
        size_sub="in MiB; f16 computed from the parameter count, the others measured",
        sizes={"f16": ("f16, computed", "1.72 B parameters × 2 bytes"),
               "gguf": ("GGUF TQ2_0", "as published"),
               "trit": (".trit", "trit convert, default options"),
               "lora": ("LoRA adapter", "rank 16 on every projection")},
        smaller="smaller than f16",
        size_desc="On-disk size of Ternary-Bonsai-1.7B in MiB: {rows}. The .trit file is {x}× smaller than f16.",
        speed_title="trit vs llama.cpp",
        speed_sub="tokens per second · Ternary-Bonsai-1.7B TQ2_0 · shared VM, {cpu} {ghz} GHz, {vcpus} vCPUs",
        tests={"decode": "Decode", "prefill": "Prefill"}, tokens=("{n} token", "{n} tokens"),
        threads=("{n} thread", "{n} threads"),
        ratio="trit ÷ llama.cpp", fastest="fastest runs {x}×", noise="within the noise",
        median="median of {runs} runs", best="fastest run",
        quality=("Quality: ", "perplexity {trit} (trit) vs {llama} (llama.cpp), {pct}% apart"),
        provisional="Provisional",
        speed_desc=("Tokens per second, the same GGUF file in both engines, median of {runs} runs "
                    "(fastest in brackets): {rows}. "
                    "Perplexity on {tokens} WikiText-2 tokens: trit {trit}, llama.cpp {llama}."),
        speed_row="{test} ({n}) on {threads}: trit {tm} ({tb}), llama.cpp {lm} ({lb}), {x}× faster",
        speed_noise=", within the run's noise",
        speed_prov=" Provisional: a noisy shared VM, see BENCHMARKS.md.",
    ),
    "ru": dict(
        size_title="Ternary-Bonsai-1.7B на диске",
        size_sub="в MiB; f16 посчитан по числу параметров, остальное измерено",
        sizes={"f16": ("f16, расчёт", "1,72 млрд × 2 байта"),
               "gguf": ("GGUF TQ2_0", "как опубликован"),
               "trit": (".trit", "trit convert по умолчанию"),
               "lora": ("LoRA-адаптер", "ранг 16 на всех проекциях")},
        smaller="меньше, чем f16",
        size_desc="Размер Ternary-Bonsai-1.7B на диске в MiB: {rows}. Файл .trit в {x} раза меньше, чем f16.",
        speed_title="trit против llama.cpp",
        speed_sub="токенов в секунду · Ternary-Bonsai-1.7B TQ2_0 · общая ВМ, {cpu} {ghz} ГГц, {vcpus} vCPU",
        tests={"decode": "Декодирование", "prefill": "Prefill"}, tokens=("{n} токен", "{n} токена", "{n} токенов"),
        threads=("{n} поток", "{n} потока", "{n} потоков"),
        ratio="trit ÷ llama.cpp", fastest="по лучшим {x}×", noise="в пределах шума",
        median="медиана {runs} прогонов", best="лучший прогон",
        quality=("Качество: ", "перплексия {trit} (trit) и {llama} (llama.cpp), разница {pct}%"),
        provisional="Предварительно",
        speed_desc=("Токенов в секунду, один и тот же GGUF в обоих движках, медиана {runs} прогонов "
                    "(лучший в скобках): {rows}. "
                    "Перплексия на {tokens} токенах WikiText-2: trit {trit}, llama.cpp {llama}."),
        speed_row="{test} ({n}) в {threads}: trit {tm} ({tb}), llama.cpp {lm} ({lb}), быстрее в {x} раза",
        speed_noise=", в пределах шума прогона",
        speed_prov=" Предварительно: шумная общая ВМ, см. BENCHMARKS.md.",
    ),
}


def header(svg, title, subtitle):
    svg.text(0, 22, title, 20, weight=700, fit=W)
    svg.text(0, 50, subtitle, 16, fill=svg.t.ink2, fit=W)


def value_label(svg, x, y, w, h, s, fill_ink, after):
    """`s` inside the end of a bar (x, y, w, h) when it fits, else right of `after`."""
    size = 17
    if w >= text_width(s, size, bold=True) * 1.15 + 16:
        svg.text(x + w - 9, y + h / 2 + 6, s, size, fill=fill_ink, anchor="end", weight=600)
    else:
        svg.text(after + 9, y + h / 2 + 6, s, size, fill=svg.t.ink, weight=600, fit=W - after - 9)


def size_chart(t, lang="en"):
    tx = TEXT[lang]
    sizes = {form: b for form, b, _ in data.SIZES}
    largest = max(sizes.values())
    smaller = fmt(sizes["f16"] / sizes["trit"], 1, lang)
    mib = lambda b: f"{fmt(b / data.MIB, 0, lang)} MiB"
    rows = "; ".join(f"{tx['sizes'][form][0]} ({tx['sizes'][form][1]}) {mib(b)}" for form, b, _ in data.SIZES)
    svg = Svg(t, W, 316, tx["size_title"], tx["size_desc"].format(rows=rows, x=smaller))
    header(svg, tx["size_title"], tx["size_sub"])
    x0, x1, top, pitch, bh = 270, 700, 86, 56, 28
    svg.line(x0, top - 8, x0, top + pitch * len(data.SIZES) - 20, t.hair, 1)
    for k, (form, size, own) in enumerate(data.SIZES):
        label, detail = tx["sizes"][form]
        y = top + k * pitch
        svg.text(0, y + 12, label, 18, weight=600, fit=x0 - 12)
        svg.text(0, y + 33, detail, 16, fill=t.ink2, fit=x0 - 12)
        w = (x1 - x0) * size / largest
        svg.bar(x0, y + 1, w, bh, t.pos if own else t.ctx)
        value = mib(size)
        svg.text(x0 + w + 10, y + bh / 2 + 7, value, 17, weight=600, fit=W - x0 - w - 10)
        if form == "trit":
            cx = x0 + w + 10 + text_width(value, 17, bold=True) * 1.15 + 24
            big = f"{smaller}×"
            check_fit(f"{big} {tx['smaller']}", 17, W - cx - text_width(big, 28, bold=True) * 1.15 + text_width(big, 17))
            svg.text(cx, y + bh / 2 + 11, [(big, {"font-size": 28, "font-weight": 700, "fill": t.pos_ink}),
                                           (" " + tx["smaller"], {})], 17, fill=t.ink2)
    return svg.render()


def plural(n, forms):
    """`n` in the form of `forms` that goes with it: (one, many) in English, (one, few, many) in Russian."""
    if len(forms) == 2:
        return forms[n != 1].format(n=n)
    d, h = n % 10, n % 100
    return forms[0 if d == 1 and h != 11 else 1 if 2 <= d <= 4 and not 12 <= h <= 14 else 2].format(n=n)


def speed_chart(t, lang="en"):
    tx, runs, ppl = TEXT[lang], data.SPEED_RUNS, data.PERPLEXITY
    f2 = lambda v: fmt(v, 2, lang)
    rows = "; ".join(tx["speed_row"].format(test=tx["tests"][test].lower(), n=plural(n, tx["tokens"]),
                                            threads=plural(k, tx["threads"]), tm=f2(tm), tb=f2(tb), lm=f2(lm),
                                            lb=f2(lb), x=f2(tm / lm)) + ("" if real else tx["speed_noise"])
                     for test, n, pairs in data.SPEED for k, (tb, tm), (lb, lm), real in pairs)
    desc = tx["speed_desc"].format(runs=runs, rows=rows, tokens=fmt(ppl["tokens"], 0, lang),
                                   trit=fmt(ppl["trit"], 3, lang), llama=fmt(ppl["llama.cpp"], 3, lang))
    desc += tx["speed_prov"] if data.PROVISIONAL else ""

    # One block per test with its own axis (prefill runs several times faster than
    # decode), one pair of bars per thread count in it.
    x0, x1, rx = 188, 610, 646
    top, bh, gap, pair_h, below = 90, 26, 6, 74, 28
    block_h = [16 + (len(pairs) - 1) * pair_h + 2 * bh + gap + below + 46 for _, _, pairs in data.SPEED]
    ky = top + sum(block_h) - 46 + 38
    h = ky + 50
    svg = Svg(t, W, h, tx["speed_title"], desc)
    m = data.SPEED_MACHINE
    header(svg, tx["speed_title"], tx["speed_sub"].format(cpu=m["cpu"], ghz=fmt(m["ghz"], 1, lang),
                                                          vcpus=m["vcpus"]))
    if data.PROVISIONAL:
        badge(svg, W - 1, 2, tx["provisional"])
    svg.text(rx, top, tx["ratio"], 16, fill=t.ink2, fit=W - rx)

    by = top
    for (test, n, pairs), bk in zip(data.SPEED, block_h):
        best_all = max(max(tb, lb) for _, (tb, _), (lb, _), _ in pairs)
        step = next(s for s in (5, 10, 20, 50, 100, 200, 500) if best_all / s < 5)
        axis_max = step * int(best_all / step + 1)
        scale = (x1 - x0) / axis_max
        bottom = by + 16 + (len(pairs) - 1) * pair_h + 2 * bh + gap
        svg.text(0, by, [(tx["tests"][test], {"font-weight": 700, "fill": t.ink, "font-size": 18}),
                         ("  " + plural(n, tx["tokens"]), {})], 16, fill=t.ink2, fit=rx - 20)
        for v in range(0, axis_max + 1, step):
            x = x0 + v * scale
            svg.line(x, by + 10, x, bottom + 6, t.hair if v == 0 else t.grid, 1)
            svg.text(x, bottom + below, fmt(v, 0, lang), 16, fill=t.ink2, anchor="middle")
        for j, (k, trit, llama, real) in enumerate(pairs):
            py = by + 16 + j * pair_h
            svg.text(0, py + bh + gap / 2 + 6, plural(k, tx["threads"]), 16, fill=t.ink2, fit=x0 - 100)
            for e, (engine, (best, median), fill, ink) in enumerate(
                    (("trit", trit, t.pos, t.on_fill), ("llama.cpp", llama, t.ctx, t.ink))):
                y = py + e * (bh + gap)
                svg.text(x0 - 12, y + bh / 2 + 6, engine, 16, fill=t.ink if e == 0 else t.ink2, anchor="end",
                         weight=600 if e == 0 else None)
                w = median * scale
                svg.bar(x0, y, w, bh, fill)
                bx = x0 + best * scale
                svg.rect(bx - 1.5, y - 4, 3, bh + 8, t.ink2, rx=1.5)
                value_label(svg, x0, y, w, bh, f2(median), ink, max(x0 + w, bx))
            tm, lm, tb, lb = trit[1], llama[1], trit[0], llama[0]
            if real:
                svg.text(rx, py + 30, f"{f2(tm / lm)}×", 28, weight=700)
                svg.text(rx, py + 54, tx["fastest"].format(x=f2(tb / lb)), 16, fill=t.ink2, fit=W - rx)
            else:
                svg.text(rx, py + 28, f"{f2(tm / lm)}×", 22, weight=600, fill=t.ink2)
                svg.text(rx, py + 52, tx["noise"], 16, fill=t.ink2, fit=W - rx)
        by += bk

    # Key and the quality check, on one left edge.
    svg.rect(0, ky - 13, 22, 6, t.pos, rx=1.5)
    svg.rect(0, ky - 6, 22, 6, t.ctx, rx=1.5)
    label = tx["median"].format(runs=runs)
    svg.text(30, ky, label, 16, fill=t.ink2)
    kx = 30 + text_width(label, 16) * 1.15 + 24
    svg.rect(kx, ky - 15, 3, 19, t.ink2, rx=1.5)
    svg.text(kx + 11, ky, tx["best"], 16, fill=t.ink2, fit=W - kx - 11)
    pct = fmt(abs(ppl["trit"] - ppl["llama.cpp"]) / ppl["llama.cpp"] * 100, 2, lang)
    lead, rest = tx["quality"]
    svg.text(0, h - 8, [(lead, {"font-weight": 600, "fill": t.ink}),
                        (rest.format(trit=fmt(ppl["trit"], 3, lang), llama=fmt(ppl["llama.cpp"], 3, lang), pct=pct),
                         {})], 16, fill=t.ink2, fit=W)
    return svg.render()


def badge(svg, right, top, label):
    """A warning sign and `label`, right-aligned at `right`."""
    t = svg.t
    size, h = 16, 32
    w = 12 + 18 + 8 + text_width(label, size, bold=True) * 1.15 + 14
    x = right - w
    svg.rect(x, top, w, h, t.card, rx=h / 2, stroke=t.hair, sw=1)
    cx, cy = x + 12 + 9, top + h / 2
    svg.path(f"M{num(cx)} {num(cy - 9)}L{num(cx + 9.5)} {num(cy + 8)}H{num(cx - 9.5)}Z",
             fill=STATUS_WARNING, stroke=STATUS_WARNING, sw=2)
    svg.text(cx, cy + 6.5, "!", 12, fill="#0b0b0b", weight=800, anchor="middle")
    svg.text(cx + 17, cy + 6, label, size, weight=600)
