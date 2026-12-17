"""Where models come from and what the `trit` commands do with them.

Every command shown is a subcommand of the `trit` binary (`trit --help`), and
each of the commands that run a model takes `--adapter FILE`. The words are
in TEXT, one table per language; command names stay as they are.
"""

from svg import Svg, num, text_width

W, H = 830, 406
CODE = 15  # size of command text
SRC_X, SRC_W, SRC_H, SRC_Y = 1, 226, 62, (1, 79, 157)
CMD_X = 336  # centre of the command boxes
TRIT_X, TRIT_W, TRIT_Y, TRIT_H = 446, 170, 52, 106
FT_X, AD_X, AD_Y, AD_H = 724, 636, 150, 62  # centre of `trit finetune`; the adapter node
PANEL_Y, ROW_PITCH, COLS = 248, 40, (24, 430)
USES = ("generate", "chat", "serve", "bench", "perplexity", "eval-tasks")

TEXT = {
    "en": dict(
        title="Where models come from and what trit does with them",
        sources=[("HuggingFace", "safetensors or MLX"), ("GGUF", "llama.cpp's format"),
                 ("Text", "a corpus to train on")],
        trit=("2-bit weights", "memory-mapped"),
        uses=("text from a prompt", "a conversation", "OpenAI-compatible API", "speed",
              "quality on a text", "pass@k accuracy"),
        adapter=("LoRA adapter", "a file of megabytes"),
        desc=("Models come from HuggingFace checkpoints (safetensors or MLX) and GGUF files through "
              "trit convert, or from a text corpus through trit tokenize and trit train. All become a "
              ".trit file: 2-bit ternary weights, memory-mapped. It runs with trit generate, chat, "
              "serve (an OpenAI-compatible API), bench, perplexity and eval-tasks. trit finetune "
              "trains a LoRA adapter file that these commands apply with --adapter."),
    ),
    "ru": dict(
        title="Откуда берутся модели и что с ними делает trit",
        sources=[("HuggingFace", "safetensors или MLX"), ("GGUF", "формат llama.cpp"),
                 ("Текст", "корпус для обучения")],
        trit=("2-битные веса", "через mmap"),
        uses=("текст по промпту", "диалог", "OpenAI-совместимый API", "скорость",
              "качество на тексте", "точность pass@k"),
        adapter=("LoRA-адаптер", "файл в мегабайты"),
        desc=("Модели приходят из чекпоинтов HuggingFace (safetensors или MLX) и файлов GGUF через "
              "trit convert или из корпуса текста через trit tokenize и trit train. Все становятся "
              "файлом .trit: 2-битные тернарные веса, отображённые в память. Его запускают trit "
              "generate, chat, serve (OpenAI-совместимый API), bench, perplexity и eval-tasks. trit "
              "finetune обучает файл LoRA-адаптера, который эти команды подключают через --adapter."),
    ),
}


def node(svg, x, y, w, h, title, sub):
    """A box with a bold `title` over a secondary `sub`."""
    t = svg.t
    svg.rect(x, y, w, h, t.card, rx=10, stroke=t.hair, sw=1)
    svg.text(x + 16, y + h / 2 - 4, title, 18, weight=700, fit=w - 24)
    svg.text(x + 16, y + h / 2 + 19, sub, 16, fill=t.ink2, fit=w - 24)


def code_box(svg, x, cy, label, anchor="start"):
    """`label` in a code box at height `cy`, starting at `x` (or centred on it); returns its width."""
    w = text_width(label, CODE, mono=True) + 20
    left = x - w / 2 if anchor == "middle" else x
    svg.rect(left, cy - 14, w, 28, svg.t.page, rx=6, stroke=svg.t.hair, sw=1)
    svg.text(left + w / 2, cy + 5, label, CODE, mono=True, anchor="middle")
    return w


def command(svg, cx, cy, name):
    """A `trit <name>` box centred on (cx, cy); returns its half width."""
    return code_box(svg, cx, cy, f"trit {name}", anchor="middle") / 2


def arrow(svg, x1, y1, x2, y2):
    svg.arrow(x1, y1, x2, y2, svg.t.ink2, sw=1.5)


def elbow(svg, x1, y1, x2, y2, r=10):
    """An arrow from (x1, y1) right, then up or down at the middle, then right to (x2, y2)."""
    mx, dy = (x1 + x2) / 2, r if y2 > y1 else -r
    svg.path(f"M{num(x1)} {num(y1)}H{num(mx - r)}Q{num(mx)} {num(y1)} {num(mx)} {num(y1 + dy)}"
             f"V{num(y2 - dy)}Q{num(mx)} {num(y2)} {num(mx + r)} {num(y2)}H{num(x2 - 1)}",
             stroke=svg.t.ink2, sw=1.5)
    arrow(svg, x2 - 8, y2, x2, y2)


def build(t, lang="en"):
    tx = TEXT[lang]
    svg = Svg(t, W, H, tx["title"], tx["desc"])
    for (title, sub), y in zip(tx["sources"], SRC_Y):
        node(svg, SRC_X, y, SRC_W, SRC_H, title, sub)
    src_right = SRC_X + SRC_W

    # HuggingFace and GGUF meet at `trit convert`.
    conv_y = SRC_Y[0] + (SRC_Y[1] - SRC_Y[0] + SRC_H) / 2
    half = command(svg, CMD_X, conv_y, "convert")
    for y in SRC_Y[:2]:
        elbow(svg, src_right, y + SRC_H / 2, CMD_X - half, conv_y)
    arrow(svg, CMD_X + half, conv_y, TRIT_X - 2, conv_y)

    # A text corpus: `trit tokenize`, then `trit train`.
    tok_y, train_y = SRC_Y[2] + SRC_H / 2, TRIT_Y + TRIT_H - 18
    half = command(svg, CMD_X, tok_y, "tokenize")
    arrow(svg, src_right, tok_y, CMD_X - half - 2, tok_y)
    arrow(svg, CMD_X, tok_y - 14, CMD_X, train_y + 16)
    half = command(svg, CMD_X, train_y, "train")
    arrow(svg, CMD_X + half, train_y, TRIT_X - 2, train_y)

    # The .trit file.
    cx, mid = TRIT_X + TRIT_W / 2, TRIT_Y + TRIT_H / 2
    svg.rect(TRIT_X, TRIT_Y, TRIT_W, TRIT_H, t.glow, rx=12, stroke=t.pos, sw=2)
    svg.text(cx, TRIT_Y + 40, "model.trit", 19, weight=700, mono=True, anchor="middle")
    for k, line in enumerate(tx["trit"]):
        svg.text(cx, TRIT_Y + 66 + 21 * k, line, 16, fill=t.ink2, anchor="middle", fit=TRIT_W - 16)

    # Fine-tuning writes an adapter file that every command below applies.
    half = command(svg, FT_X, mid, "finetune")
    arrow(svg, TRIT_X + TRIT_W, mid, FT_X - half - 2, mid)
    arrow(svg, FT_X, mid + 14, FT_X, AD_Y - 1)
    node(svg, AD_X, AD_Y, W - AD_X - 1, AD_H, *tx["adapter"])
    arrow(svg, FT_X, AD_Y + AD_H, FT_X, PANEL_Y - 1)
    svg.text(FT_X + 10, (AD_Y + AD_H + PANEL_Y) / 2 + 5, "--adapter", CODE, fill=t.ink2, mono=True)

    # The commands that run it.
    arrow(svg, cx, TRIT_Y + TRIT_H, cx, PANEL_Y - 1)
    svg.rect(1, PANEL_Y, W - 2, H - PANEL_Y - 1, t.card, rx=12, stroke=t.hair, sw=1)
    for k, (name, sub) in enumerate(zip(USES, tx["uses"])):
        col, row = divmod(k, 3)
        x, y = COLS[col], PANEL_Y + 38 + row * ROW_PITCH
        code_box(svg, x, y, name)
        room = (COLS[1] - COLS[0] if col == 0 else W - COLS[1]) - 132 - 12
        svg.text(x + 132, y + 6, sub, 16, fill=t.ink2, fit=room)
    return svg.render()
