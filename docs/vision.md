# Images (Qwen3.5 vision-language models)

*[Русская версия](ru/vision.md) · [README](../README.md)*

Qwen3.5-family models with a vision tower understand images: Qwen3.5 (HF checkpoints
`Qwen3_5ForConditionalGeneration`, weights `model.visual.*`), Ternary-Bonsai-2 2B/4B/9B and
Ternary-Bonsai-2.5-27B (MLX packs `*-mlx-2bit` with an FP16 `vision_tower.*`). The tower is
implemented as in `transformers`: a 16×16 patch embedding (a Conv3d over two identical
frames, i.e. one matrix product), learned position embeddings bilinearly interpolated to
the image grid, 2D RoPE in attention, blocks of LayerNorm → attention over all patches of
the image → GELU MLP, and a merger that joins every 2×2 patches into one language-model
token. The tower's outputs replace the `<|image_pad|>` tokens, and positions follow the
real interleaved 3D M-RoPE (`mrope_section`, `mrope_interleaved`): text gets `(p, p, p)`,
an image the row and column of its grid, and text after an image continues from
`p + max(rows, columns)`.

Conversion is as usual; the tower goes into the `.trit` if the checkpoint has one (f16 by
default). `--vision-dtype q8` stores its matrices as 8-bit codes (half the memory, same
answers), `--no-vision` drops it. `trit info` prints a `vision: …` line. Older `.trit`
files and text-only models work as before.

```bash
trit convert path/to/Ternary-Bonsai-2-2B-mlx-2bit bonsai2-2b.trit --vision-dtype q8
trit run -m bonsai2-2b.trit --image photo.jpg -p "What is in the picture?" --no-think
```

`trit run` is `trit generate`: with `--image` (repeatable) the prompt becomes one chat
turn, laid out by the chat template flags (`--template`, `--no-think`, …), with the images
before the text; only the answer goes to standard output, reasoning to standard error. A
prompt that places the images itself with `<|vision_start|><|image_pad|><|vision_end|>` is
used as written, and the template flags are refused with it, unless `--chat` or `--system`
asks for the chat turn all the same; without any of the three flags they are a usage error.
In `trit chat`, `--image` images
go with the first message and the `/image <path>` command attaches one to the next; a
message that cannot be sent (it does not fit the context) keeps its images attached.

Images are PNG and JPEG (greyscale, palette; transparency is composited onto white as in
`transformers`; the EXIF orientation of JPEG files is applied). Preprocessing follows
`Qwen2VLImageProcessor`: `smart_resize` to sides that are multiples of 32 within the
`min/max_pixels` of `preprocessor_config.json`, a bicubic resize byte-exact with Pillow,
normalisation. Every 32×32 pixels become one prefill token, so `--image-max-pixels`
(default 512×512, at most 256 tokens per image) caps the size further; the model does not
go below its own minimum (256×256, 64 tokens, for Qwen3.5).

## Images through the server

`trit serve` accepts OpenAI message parts `{"type": "image_url", "image_url": {"url":
"data:image/png;base64,…"}}` (and `input_image`) mixed with `{"type": "text"}` parts, several
images per message and in earlier turns. A message is laid out as in the Qwen3.5 template:
the parts are concatenated and an image becomes `<|vision_start|><|image_pad|><|vision_end|>`.
The server does not download `http(s)` URLs (a 400 error suggests sending a data URL);
local files (`file://…` or an absolute path) are accepted only with `--allow-image-files`.
Limits: `--max-images` (8 per request), `--max-image-bytes` (10 MiB), `--image-max-pixels`;
a model without a tower answers 400. In `GET /v1/models` the `meta.vision` field says
whether the model has a tower.

The prefix cache tells images apart: different images have the same `<|image_pad|>`
tokens, so the generator remembers a hash of the content of every image in its context.
The same conversation with the same image is taken from the cache entirely (the tower is
not run again); a different image is recomputed from that image on.

```bash
IMG=$(base64 -w0 photo.png)
curl -s http://raspberrypi.local:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": "data:image/png;base64,'"$IMG"'"}},
    {"type": "text", "text": "What does the picture say?"}]}]
}'
```

```python
import base64
from openai import OpenAI

client = OpenAI(base_url="http://raspberrypi.local:8080/v1", api_key="anything")
image = base64.b64encode(open("photo.png", "rb").read()).decode()
reply = client.chat.completions.create(model="bonsai", messages=[{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image}"}},
    {"type": "text", "text": "Describe the picture."}]}])
print(reply.choices[0].message.content)
```

## Accuracy, memory and speed

Checked against `transformers` on Qwen3.5-0.8B (f32): merger outputs for the pixel values of
the HF processor differ by at most 4·10⁻⁴ at values up to 6.1; the logits of a whole prompt
with a 640×480 image (300 image tokens) at every text position after it differ by at most
2·10⁻⁴ with 100% top-1 agreement (also through the KV cache with token-by-token decoding).
trit's preprocessing of PNG files (gradient, text, a "photo", a narrow 700×90, RGBA) is
bit-exact with the PIL variant of the processor (same grids) and within 1–2 brightness
levels on 0.1–0.6% of the values of the torchvision variant (which has its own bicubic
resize). JPEG is decoded by `zune-jpeg`: 98–99% of the values equal Pillow/libjpeg, the rest
differ by 1–4 levels.

| Model | Tower | Tower memory (f16 / q8) | Image 640×480 → 576×416 (936 patches → 234 tokens), x86, 4 threads | Raspberry Pi 5 / Pi 4 (estimate) |
|---|---|---|---|---|
| Ternary-Bonsai-2-2B | 24 blocks, 1024, 331 M | 640 / 343 MiB | tower 6–8 s, whole 262-token prompt 13–16 s, reply ~10 tok/s | tower ~10 s / ~30 s, prompt ~25 s / ~60 s |
| Ternary-Bonsai-2.5-27B | 27 blocks, 1152, 461 M | 888 / ~470 MiB | 130 image tokens: tower 5–7 s, 157-token prompt ~100 s | tower ~8 s / ~25 s; prompt takes minutes |

The tower is bound by compute (~0.7 TFLOP for 936 patches on the 2B), not memory: its
matrices are read once per image by a blocked kernel (weight panels are expanded to f32
and multiplied in 6×16 register blocks, AVX2+FMA on x86, NEON on AArch64; ~110 GFLOPS on
the x86 host), and attention runs in blocks of queries, so memory grows linearly with the
number of patches. q8 saves memory, not time. The Pi estimate assumes ~60 GFLOPS on a
Pi 5 and ~20 on a Pi 4 in this kernel; on a Pi 4, shrink the images
(`--image-max-pixels 147456` — 384×384, at most 144 tokens — or the minimum 65536, 64 tokens,
for a tower time of ~3 s on a Pi 5). Answers on a synthetic image with the words
"HELLO 42", a red rectangle and a blue circle: 2B — "The text in the image reads "HELLO 42".
The shapes visible are a red rectangle on the left and a blue circle on the right."; 27B —
"The image displays the text "HELLO 42" above a red square and a blue circle."

Not supported: video, deepstack mergers (Qwen3-VL), GIF/WebP, downloading images over
http(s).
