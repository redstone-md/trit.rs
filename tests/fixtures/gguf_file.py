"""Writes the GGUF files of the fixtures."""
import struct
import numpy as np

TYPES = {"float32": 0, "float16": 1}

def write_gguf(path, kv, tensors):
    """GGUF v3 of `kv`, (key, type, value) triples, and `tensors`, (name, f32 or
    f16 array) pairs: metadata, tensor infos (dims reversed), 32-byte aligned data."""
    raw = lambda s: struct.pack("<Q", len(s)) + s.encode()
    formats = {"u32": (4, "<I"), "f32": (6, "<f"), "bool": (7, "<?"), "u16": (2, "<H"), "u64": (10, "<Q")}
    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    for key, ty, val in kv:
        if ty == "str":
            out += raw(key) + struct.pack("<I", 8) + raw(val)
        elif isinstance(val, list):
            code, fmt = formats[ty]
            out += raw(key) + struct.pack("<IIQ", 9, code, len(val)) + b"".join(struct.pack(fmt, x) for x in val)
        else:
            code, fmt = formats[ty]
            out += raw(key) + struct.pack("<I", code) + struct.pack(fmt, val)
    offset, data = 0, b""
    for name, x in tensors:
        x = np.ascontiguousarray(x)
        out += raw(name) + struct.pack("<I", x.ndim) + struct.pack(f"<{x.ndim}Q", *reversed(x.shape))
        out += struct.pack("<IQ", TYPES[x.dtype.name], offset)
        data += x.tobytes() + b"\0" * (-x.nbytes % 32)
        offset = len(data)
    out += b"\0" * (-len(out) % 32)
    with open(path, "wb") as f:
        f.write(out + data)
