"""Images in chat requests (Qwen4 with --mmproj; docs/vision.md): the request's image parts to pixels, the on-demand
CPU encoder sidecar (ink-vision, spawned per uncached image and exited before the engine prefill), and the layout of a
prompt that has image tokens in it."""
import base64
import binascii
import ctypes
import hashlib
import io
import math
import re
import secrets
import struct
import subprocess
import time
from pathlib import Path
from collections import OrderedDict

import numpy as np

MIN_TOKENS = 8  # as llama.cpp for this projector
MAX_PIXELS = 100_000_000  # of the image as sent, checked before it is decoded
FORMATS = ("PNG", "JPEG", "WEBP", "GIF", "BMP")


class ImageError(ValueError):
    """The request's images cannot be served (HTTP 400)."""


class Image:
    """One image, resized: rgb [h][w][3]; gw x gh image tokens. id: a negative number that stands for its tokens in the
    server's token lists, so that the prompt cache tells images apart (the model has one id for all of them)."""

    def __init__(self, rgb, side):
        self.rgb = rgb
        self.gh, self.gw = rgb.shape[0] // side, rgb.shape[1] // side
        self.n = self.gw * self.gh
        self.key = hashlib.sha256(repr(rgb.shape).encode() + rgb.tobytes()).digest()
        self.id = -1 - (int.from_bytes(self.key[:8], "little") >> 2)


def smart_resize(w, h, side, max_tokens):
    """The size an image is encoded at: multiples of `side`, the aspect ratio about kept, MIN_TOKENS to max_tokens."""
    if max(w, h) > 200 * min(w, h):
        raise ImageError(f"image of {w} x {h} pixels: the aspect ratio must be below 200")
    lo, hi = MIN_TOKENS * side * side, max_tokens * side * side
    w2, h2 = round(w / side) * side, round(h / side) * side
    if w2 * h2 > hi:
        b = math.sqrt(w * h / hi)
        w2, h2 = math.floor(w / b / side) * side, math.floor(h / b / side) * side
    elif w2 * h2 < lo:
        b = math.sqrt(lo / (w * h))
        w2, h2 = math.ceil(w * b / side) * side, math.ceil(h * b / side) * side
    return max(w2, side), max(h2, side)


def data_url_bytes(url):
    if not isinstance(url, str) or not url:
        raise ImageError("image_url needs a url")
    if url[:5].lower() != "data:":
        raise ImageError("image_url must be a base64 data: URL (data:image/png;base64,...): this server does not fetch images")
    head, comma, data = url.partition(",")
    if not comma or not head.lower().endswith(";base64"):
        raise ImageError("image_url: the data: URL must be base64 (data:image/png;base64,...)")
    try:
        return base64.b64decode("".join(data.split()), validate=True)
    except (binascii.Error, ValueError):
        raise ImageError("image_url: invalid base64") from None


def decode(data, side, max_tokens):
    import PIL.Image
    import PIL.ImageOps

    try:
        im = PIL.Image.open(io.BytesIO(data), formats=FORMATS)
        if im.width * im.height > MAX_PIXELS:
            raise ImageError(f"image of {im.width} x {im.height} pixels: too large (the limit is {MAX_PIXELS // 10**6} megapixels)")
        im = PIL.ImageOps.exif_transpose(im)
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:  # transparent: on white
            im = im.convert("RGBA")
            im = PIL.Image.alpha_composite(PIL.Image.new("RGBA", im.size, "white"), im)
        im = im.convert("RGB")
        im = im.resize(smart_resize(im.width, im.height, side, max_tokens), PIL.Image.Resampling.BICUBIC)
    except ImageError:
        raise
    except Exception as e:  # Pillow raises many kinds for damaged files
        raise ImageError(f"could not read the image ({', '.join(FORMATS)} are supported): {e}") from None
    return np.asarray(im, dtype=np.uint8)


class Media:
    """A request's images, and the markers that stand for them in its messages until the prompt is tokenized."""

    def __init__(self):
        self.images = []
        self.nonce = secrets.token_hex(8)

    def marker(self, i):
        return f"[image {self.nonce} {i}]"

    def tokenize(self, prompt, encode, start_id, end_id):
        """The rendered prompt's token ids, every marker replaced by its image (start, the image's id for each of its
        tokens, end), and the Layout of the images in it."""
        toks, spans = [], []
        for k, piece in enumerate(re.split(rf"\[image {self.nonce} (\d+)\]", prompt)):
            if k % 2 == 0:
                toks += encode(piece) if piece else []
                continue
            im = self.images[int(piece)]
            toks.append(start_id)
            spans.append((len(toks), im))
            toks += [im.id] * im.n
            toks.append(end_id)
        return toks, Layout(len(toks), spans)


class Layout:
    """Where the images of a prompt are. rope: the (t, h, w) rotary position of every token: text counts up by one; an
    image's tokens share t and take their row and column, and the text after it goes on from the larger side."""

    def __init__(self, n, spans):
        self.spans = spans  # [(index of its first token, Image)]
        self.rope = np.empty((n, 3), dtype=np.int32)
        at = pos = 0
        for i, im in spans:
            self.rope[at:i] = np.arange(pos, pos + i - at, dtype=np.int32)[:, None]
            pos += i - at
            r = np.arange(im.n, dtype=np.int32)
            self.rope[i:i + im.n] = np.stack([np.full(im.n, pos, np.int32), pos + r // im.gw, pos + r % im.gw], axis=1)
            pos += max(im.gw, im.gh)
            at = i + im.n
        self.rope[at:] = np.arange(pos, pos + n - at, dtype=np.int32)[:, None]
        self.next = pos + n - at

    def after(self, start):
        """The spans that have tokens at or after index `start`."""
        return [(i, im) for i, im in self.spans if i + im.n > start]


def _gguf_meta(path):
    """Read a GGUF file's key/value metadata without mapping its tensors (small header-only reader)."""
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
    size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def read_exact(f, n):
        b = f.read(n)
        if len(b) != n:
            raise ValueError("truncated GGUF file")
        return b

    def read_str(f):
        n = struct.unpack("<Q", read_exact(f, 8))[0]
        return read_exact(f, n).decode("utf-8", "replace")

    def read_val(f, t):
        if t in fmt:
            return struct.unpack(fmt[t], read_exact(f, size[t]))[0]
        if t == 8:
            return read_str(f)
        if t == 9:
            et, n = struct.unpack("<IQ", read_exact(f, 12))
            if et in size:
                f.seek(n * size[et], 1)
            elif et == 8:
                for _ in range(n):
                    read_str(f)
            elif et == 9:
                for _ in range(n):
                    read_val(f, 9)
            else:
                raise ValueError(f"unknown GGUF array element type {et}")
            return None
        raise ValueError(f"unknown GGUF value type {t}")

    with open(path, "rb") as f:
        if read_exact(f, 4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        ver = struct.unpack("<I", read_exact(f, 4))[0]
        if ver not in (2, 3):
            raise ValueError(f"{path}: unsupported GGUF version {ver}")
        read_exact(f, 8)  # tensor count
        nkv = struct.unpack("<Q", read_exact(f, 8))[0]
        meta = {}
        for _ in range(nkv):
            k = read_str(f)
            t = struct.unpack("<I", read_exact(f, 4))[0]
            meta[k] = read_val(f, t)
        return meta


class Encoder:
    """The projector GGUF, run on the CPU by the standalone ink-vision helper. The helper is spawned only when an
    image's rows are needed, and exits before it returns, so the projector weights are unloaded before Qwen4 prefill.
    Keeps the rows of recent images: a client sends a conversation's images again with every turn."""

    CACHE_BYTES = 256 << 20

    def __init__(self, path, max_tokens, helper=None, threads=0):
        import PIL.Image  # noqa: F401  (a missing Pillow should stop the start, not the first image)

        self.path = str(path)
        self.helper = Path(helper) if helper else Path(__file__).resolve().parent.parent / "build" / "ink-vision"
        if not self.helper.is_file():
            raise RuntimeError(f"--mmproj: image encoder helper not found: {self.helper}")
        self.threads = int(threads)
        meta = _gguf_meta(self.path)
        if meta.get("general.architecture") != "clip":
            raise RuntimeError(f"--mmproj: {self.path} is not a clip GGUF")
        proj = meta.get("clip.projector_type", meta.get("clip.vision.projector_type"))
        if proj != "qwen3vl_merger":
            raise RuntimeError(f"--mmproj: projector type '{proj}' is not supported (expected qwen3vl_merger)")
        patch = int(meta.get("clip.vision.patch_size", 16))
        merge = int(meta.get("clip.vision.spatial_merge_size", 2))
        if merge != 2:
            raise RuntimeError("--mmproj: spatial_merge_size must be 2")
        if "clip.vision.projection_dim" not in meta:
            raise RuntimeError("--mmproj: missing clip.vision.projection_dim")
        self.side, self.n_embd = patch * merge, int(meta["clip.vision.projection_dim"])
        if max_tokens < MIN_TOKENS:
            raise ValueError(f"--image-max-tokens must be at least {MIN_TOKENS}")
        self.max_tokens = max_tokens
        self.cache = OrderedDict()

    def take(self, body):
        """The request with its image parts decoded and replaced by markers: (body, Media), Media None without images."""
        media, messages = Media(), []
        for m in body.get("messages") or []:
            content = m.get("content") if isinstance(m, dict) else None
            if isinstance(content, list):
                m = dict(m, content=[self._part(p, media) for p in content])
            messages.append(m)
        return (dict(body, messages=messages), media) if media.images else (body, None)

    def _part(self, part, media):
        kind = part.get("type") if isinstance(part, dict) else None
        if kind in ("video", "video_url", "audio", "audio_url", "input_audio"):
            raise ImageError(f"content parts of type {kind} are not supported (text and image_url are)")
        if kind not in ("image", "image_url"):
            return part
        url = part.get("image_url", part.get("image", part.get("url")))
        if isinstance(url, dict):
            url = url.get("url")
        media.images.append(Image(decode(data_url_bytes(url), self.side, self.max_tokens), self.side))
        return {"type": "text", "text": media.marker(len(media.images) - 1)}

    def _encode_rgb(self, rgb):
        """Run the standalone helper on rgb [h][w][3] and return its [n_tokens][n_embd] float32 rows."""
        cmd = [str(self.helper), "--mmproj", self.path]
        if self.threads:
            cmd += ["--threads", str(self.threads)]
        cmd += ["encode", str(rgb.shape[1]), str(rgb.shape[0])]
        try:
            p = subprocess.run(cmd, input=rgb.tobytes(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as e:
            raise RuntimeError(f"image encoder: could not start {self.helper}: {e}") from None
        if p.returncode != 0:
            msg = p.stderr.decode("utf-8", "replace").strip() or f"exit status {p.returncode}"
            raise RuntimeError("image encoder: " + msg)
        n = (rgb.shape[0] // self.side) * (rgb.shape[1] // self.side)
        expected = n * self.n_embd * 4
        if len(p.stdout) != expected:
            raise RuntimeError(f"image encoder: got {len(p.stdout)} bytes, expected {expected}")
        return np.frombuffer(p.stdout, dtype=np.float32).reshape(n, self.n_embd).copy()

    def rows(self, im):
        """The image's embedding rows [n][n_embd], encoded by the on-demand CPU helper."""
        x = self.cache.get(im.key)
        if x is None:
            t0 = time.time()
            rgb = np.ascontiguousarray(im.rgb)
            x = self._encode_rgb(rgb)
            print(f"image: {rgb.shape[1]} x {rgb.shape[0]}, {im.n} tokens, encoded in {time.time() - t0:.2f} s", flush=True)
            self.cache[im.key] = x
            while len(self.cache) > 1 and sum(v.nbytes for v in self.cache.values()) > self.CACHE_BYTES:
                self.cache.popitem(last=False)
        self.cache.move_to_end(im.key)
        return x
