#!/usr/bin/env python3
"""OpenAI-compatible server for ArcAngel, the engine in libinkling.so (Inkling 2 Mini, Qwen4-35B-A3B).

    inkling_server.py --model MODEL.gguf [--n-ctx 32768] [--port 8082] [--reasoning-effort low]

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (streaming and not, reasoning in
`reasoning_content`, OpenAI tool calls). One request at a time; the engine keeps the last conversation, so a
request that extends it only processes the new tokens. When a request diverges from what the engine holds
(for example the previous answer re-sent without its reasoning), the engine rolls back to the snapshot taken
at the end of the last prompt and continues from there.
"""
import argparse
import atexit
import subprocess
import ctypes
import hashlib
import json
import os
import pickle
import re
import select
import signal
import socket
import struct
import zlib
import tempfile
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import jinja2
import numpy as np
from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

HERE = Path(__file__).resolve().parent

# The release: stable releases are tagged vX.Y.Z on main; the nightly branch carries the next version with "-dev".
__version__ = "1.2.0"


def version_string():
    """The release, plus the commit and branch when the server runs from a git checkout (not in the Docker image)."""
    try:
        git = lambda *a: subprocess.run(["git", "-C", str(HERE), *a], capture_output=True, text=True, timeout=2)
        out, br = git("rev-parse", "--short", "HEAD"), git("rev-parse", "--abbrev-ref", "HEAD")
        sha = out.stdout.strip() if out.returncode == 0 else None
        branch = br.stdout.strip() if br.returncode == 0 else "?"
    except (OSError, subprocess.SubprocessError, ValueError):
        sha = branch = None
    return f"{__version__} ({branch} {sha})" if sha else __version__

TEMPLATE_SHA256 = (HERE / "chat_template.sha256").read_text(encoding="ascii").strip()

# special tokens of the Inkling 2 vocabulary
T_MODEL = "<|message_model|>"
T_THINK = "<|content_thinking|>"
T_TEXT = "<|content_text|>"
T_TOOL = "<|content_invoke_tool_json|>"
T_END = "<|end_message|>"
T_STOP = "<|content_model_end_sampling|>"


# --------------------------------------------------------------------------------------------------
# engine

class Engine:
    SNAP_PROMPT, SNAP_ZERO = 0, 9

    def __init__(self, lib_path, model, n_ctx, chunk, kv_bits=8, stash_ram_gb=None, dspark_path=None, dflash2_dir=None):
        self.lib = ctypes.CDLL(str(lib_path))
        L = self.lib
        L.ink_open.restype = ctypes.c_void_p
        L.ink_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
        L.ink_error.restype = ctypes.c_char_p
        L.ink_n_vocab.argtypes = [ctypes.c_void_p]
        f32p = ctypes.POINTER(ctypes.c_float)
        i32p = ctypes.POINTER(ctypes.c_int32)
        L.ink_prefill.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, f32p]
        L.ink_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, f32p]
        L.ink_step_argmax.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int]
        L.ink_step_argmax.restype = ctypes.c_int
        L.ink_verify.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, f32p]
        L.ink_commit.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if hasattr(L, "ink_verify_argmax"):
            L.ink_verify_argmax.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, i32p]
        if hasattr(L, "ink_dspark_open"):
            L.ink_dspark_open.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            L.ink_dspark_inject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            L.ink_dspark_draft_greedy.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, i32p]
            L.ink_dspark_backbone.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int]
            L.ink_dspark_markov_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, f32p]
        if hasattr(L, "ink_step_sample"):
            L.ink_step_sample.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_float, ctypes.c_uint64]
            L.ink_verify_sample.argtypes = [ctypes.c_void_p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_uint64, i32p]
        self.gpu_sample = hasattr(L, "ink_step_sample") and os.environ.get("ARCANGEL_GPU_SAMPLE", "1") != "0"
        if hasattr(L, "ink_dflash2_open"):
            L.ink_dflash2_open.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
            L.ink_dflash2_inject.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            L.ink_dflash2_draft.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, i32p, ctypes.c_int, i32p, f32p]
        L.ink_save.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.ink_restore.argtypes = [ctypes.c_void_p, ctypes.c_int]
        L.ink_stash.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        L.ink_drop.argtypes = [ctypes.c_void_p, ctypes.c_int]
        if dflash2_dir:  # the drafter's needs while the engine plans (265 MiB of weights, 91 MiB of state, ~57 MiB of the
            os.environ["INK_RESERVE_MB"] = "420"  # engine's tap buffers); the safety margin is the engine's (vram_margin_bytes)
        self.h = L.ink_open(model.encode(), n_ctx, chunk, kv_bits)
        os.environ.pop("INK_RESERVE_MB", None)
        if not self.h:
            raise RuntimeError("engine: " + L.ink_error().decode())
        self.n_ctx = n_ctx
        self.n_vocab = L.ink_n_vocab(self.h)
        # 0: Inkling 2 Mini, 1: Qwen4 (its own engine: MTP drafts, host sampling, no conversation stashes)
        self.arch = 0
        if hasattr(L, "ink_arch"):
            L.ink_arch.argtypes = [ctypes.c_void_p]
            self.arch = L.ink_arch(self.h)
        self.has_mtp = False
        if self.arch == 1:
            L.ink_mtp_draft.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, i32p]
            if hasattr(L, "ink_mtp_draft_conf"):
                L.ink_mtp_draft_conf.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int, ctypes.c_int, i32p, f32p]
            self.has_mtp = True
            self.gpu_sample = False
            self.STASH_MIN = 1 << 30
            self._mtp_out = (ctypes.c_int32 * 16)()
        L.ink_chunk.argtypes = [ctypes.c_void_p]
        self.chunk = L.ink_chunk(self.h)
        self.max_check = 8  # tokens a check runs on the fast path (older libraries: 8)
        if hasattr(L, "ink_max_check"):
            L.ink_max_check.argtypes = [ctypes.c_void_p]
            self.max_check = L.ink_max_check(self.h)
        self.logits = np.zeros(self.n_vocab, dtype=np.float32)
        self.lp = self.logits.ctypes.data_as(f32p)
        self._vlogits = None
        self._dlogits = None
        self.has_dspark = False
        if dspark_path:
            if not hasattr(L, "ink_dspark_open"):
                raise RuntimeError("libinkling.so does not support --spec-dspark")
            self.check(L.ink_dspark_open(self.h, str(dspark_path).encode()))
            self.has_dspark = True
            self._dlogits = np.zeros(self.n_vocab, dtype=np.float32)
            self._dlp = self._dlogits.ctypes.data_as(f32p)
        self.has_dflash2 = False
        if dflash2_dir:
            if not hasattr(L, "ink_dflash2_open"):
                raise RuntimeError("libinkling.so does not support --spec-dflash2")
            mib = L.ink_dflash2_open(self.h, str(dflash2_dir).encode())
            if mib < 0:  # e.g. too little VRAM next to this context: serve without it
                print(f"DFlash2 drafter: not loaded ({L.ink_error().decode()}); speculative decoding without it", flush=True)
            else:
                print(f"DFlash2 drafter: {mib} MiB ({dflash2_dir})", flush=True)
                self.has_dflash2 = True
                self._d2tok = (ctypes.c_int32 * 7)()
        self.tokens = []  # what the engine has processed, in order
        # host RAM per stashed prompt token: 8 full-attention slots x K and V x 8 heads x 128 dims (+1 slot if dspark),
        # plus the f16 scale per 32 values (the sliding-window slots add a fixed ~10-20 MB per stash)
        n_full_stash = 8 + (1 if self.has_dspark else 0)
        self.stash_bpt = n_full_stash * 2 * 1024 * (kv_bits / 8 + 2 / 32)
        if stash_ram_gb is None:  # default: a quarter of the machine's RAM
            try:
                kb = int(next(l for l in open("/proc/meminfo") if l.startswith("MemTotal")).split()[1])
                stash_ram_gb = kb / 2**20 / 4
            except (OSError, StopIteration, ValueError):
                stash_ram_gb = 4.0
        self.stash_budget = stash_ram_gb * 2**30
        self.check(L.ink_save(self.h, self.SNAP_ZERO, 0))  # the empty state (zero convolution history)

    def check(self, rc):
        if rc < 0:
            raise RuntimeError("engine: " + self.lib.ink_error().decode())
        return rc

    def prefill(self, toks, pos0):
        arr = (ctypes.c_int32 * len(toks))(*toks)
        self.check(self.lib.ink_prefill(self.h, arr, len(toks), pos0, self.lp))

    def step(self, tok, pos):
        self.check(self.lib.ink_step(self.h, tok, pos, self.lp))

    def step_argmax(self, tok, pos):
        return self.check(self.lib.ink_step_argmax(self.h, tok, pos))

    def verify(self, toks, pos0):
        n = len(toks)
        if self._vlogits is None or self._vlogits.shape[0] < n:
            self._vlogits = np.zeros((max(n, 8), self.n_vocab), dtype=np.float32)
        arr = (ctypes.c_int32 * n)(*toks)
        vp = self._vlogits.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
        self.check(self.lib.ink_verify(self.h, arr, n, pos0, vp))
        return self._vlogits[:n]

    def verify_argmax(self, toks, pos0):
        n = len(toks)
        if hasattr(self.lib, "ink_verify_argmax"):
            arr = (ctypes.c_int32 * n)(*toks)
            out = (ctypes.c_int32 * n)()
            self.check(self.lib.ink_verify_argmax(self.h, arr, n, pos0, out))
            return [int(out[i]) for i in range(n)]
        vl = self.verify(toks, pos0)
        return [int(np.argmax(vl[i])) for i in range(n)]

    def commit(self, keep):
        self.check(self.lib.ink_commit(self.h, keep))

    def step_sample(self, tok, pos, temp, seed):
        return self.check(self.lib.ink_step_sample(self.h, tok, pos, temp, seed))

    def verify_sample(self, toks, pos0, temp, seed):
        """Check toks[1:] as drafts with sampling on the GPU: (accepted count, next token)."""
        arr = (ctypes.c_int32 * len(toks))(*toks)
        nxt = ctypes.c_int32(0)
        a = self.check(self.lib.ink_verify_sample(self.h, arr, len(toks), pos0, temp, seed, ctypes.byref(nxt)))
        return a, int(nxt.value)

    def dflash2_draft(self, last_tok, pos, max_k):
        """DFlash2 draft after last_tok and the number of its tokens worth checking (the engine's policy)."""
        rec = self.tokens[-7:]
        arr = (ctypes.c_int32 * max(1, len(rec)))(*rec)
        n = self.check(self.lib.ink_dflash2_draft(self.h, last_tok, pos, max_k, arr, len(rec), self._d2tok, None))
        return [int(self._d2tok[i]) for i in range(n)]

    def mtp_draft(self, last_tok, pos, k):
        """Qwen4: k greedy draft tokens from the MTP block after last_tok (the next check's first token) at pos."""
        n = self.check(self.lib.ink_mtp_draft(self.h, last_tok, pos, k, self._mtp_out))
        return [int(self._mtp_out[i]) for i in range(n)]

    def mtp_draft_conf(self, last_tok, pos, k):
        """Qwen4 MTP draft plus the top1-top2 logit margin of its first token (confidence proxy)."""
        margin = ctypes.c_float(0.0)
        n = self.check(self.lib.ink_mtp_draft_conf(self.h, last_tok, pos, k, self._mtp_out, ctypes.byref(margin)))
        return [int(self._mtp_out[i]) for i in range(n)], float(margin.value)

    def drafter_inject(self, n, pos0):
        """Give the draft model (DSpark or DFlash2) the target's hidden states of the n tokens just committed at pos0."""
        if self.has_dspark:
            self.check(self.lib.ink_dspark_inject(self.h, n, pos0))
        if self.has_dflash2:
            self.check(self.lib.ink_dflash2_inject(self.h, n, pos0))

    def dspark_draft_greedy(self, last_tok, pos0, k):
        out = (ctypes.c_int32 * k)()
        self.check(self.lib.ink_dspark_draft_greedy(self.h, last_tok, pos0, k, out))
        return [int(out[i]) for i in range(k)]

    def dspark_backbone(self, last_tok, pos0, k):
        self.check(self.lib.ink_dspark_backbone(self.h, last_tok, pos0, k))

    def dspark_markov_step(self, slot, prev_tok):
        self.check(self.lib.ink_dspark_markov_step(self.h, slot, prev_tok, self._dlp))
        return self._dlogits

    # Whole conversations stashed in host RAM (full KV up to their prompt end), so a short unrelated request
    # (opencode's titles and summaries) does not cost the main conversation a full re-read.
    STASH_MIN = 1024  # only conversations with prompts at least this long are worth stashing
    STASH_MAX = 2
    stash = None
    prompt_len = 0

    @staticmethod
    def lcp(a, b):
        n = min(len(a), len(b))
        i = 0
        while i < n and a[i] == b[i]:
            i += 1
        return i

    def _stash_active(self):
        if self.stash is None:
            self.stash, self.next_id = [], 10
        if self.prompt_len < self.STASH_MIN:
            return
        ptoks = self.tokens[:self.prompt_len]
        if any(p == ptoks for _, p in self.stash):
            return
        sid = self.next_id
        self.next_id += 1
        self.check(self.lib.ink_stash(self.h, self.SNAP_PROMPT, sid))
        self.stash.append((sid, ptoks))
        self._trim_stash()

    def _trim_stash(self, keep=0):
        """Keep at most STASH_MAX stashes and within the host RAM budget (oldest go first); never drops the
        newest `keep` entries."""
        while len(self.stash) > keep and (len(self.stash) > self.STASH_MAX or
                              sum(len(p) for _, p in self.stash) * self.stash_bpt > self.stash_budget):
            old, _ = self.stash.pop(0)
            self.lib.ink_drop(self.h, old)

    def load_prompt(self, toks):
        """Bring the engine to the state after `toks`, reusing what it holds. Returns tokens processed."""
        if len(toks) >= self.n_ctx:
            raise ValueError(f"prompt of {len(toks)} tokens does not fit the {self.n_ctx}-token context")
        lcp = self.lcp(self.tokens, toks)
        best, best_l = None, 0
        for i, (sid, ptoks) in enumerate(self.stash or []):
            l = self.lcp(ptoks, toks)
            if l > best_l:
                best, best_l = i, l
        if best is not None and best_l > lcp and best_l >= self.STASH_MIN:
            # an earlier conversation fits better: stash the live one, bring that one back
            sid, ptoks = self.stash.pop(best)  # take it out first so stashing cannot evict it
            self._stash_active()
            self.stash.append((sid, ptoks))  # most recently used last
            self._trim_stash(keep=1)  # it is restored next
            pos = self.check(self.lib.ink_restore(self.h, sid))
            self.check(self.lib.ink_save(self.h, self.SNAP_PROMPT, pos))
            self.tokens, self.prompt_len = list(ptoks), pos
            lcp = self.lcp(self.tokens, toks)
            print(f"cache: switched to a stashed conversation ({pos} tokens)", flush=True)
        elif lcp < self.STASH_MIN and self.prompt_len >= self.STASH_MIN:
            self._stash_active()  # about to overwrite a long conversation
        have = self.tokens
        if lcp == len(have) and lcp < len(toks):
            start = lcp  # the prompt extends what the engine holds
        else:
            # diverged (or nothing new): roll back to the prompt snapshot if it lies inside the shared prefix
            # (strictly before the prompt end, so there is at least one token to process), else start over
            pos = self.lib.ink_restore(self.h, self.SNAP_PROMPT)  # -1: no snapshot yet
            if 0 < pos <= lcp and pos < len(toks):
                start = pos
            else:
                self.check(self.lib.ink_restore(self.h, self.SNAP_ZERO))
                start = 0
        self.prefill(toks[start:], start)
        self.tokens = list(toks)
        self.prompt_len = len(toks)
        self.check(self.lib.ink_save(self.h, self.SNAP_PROMPT, len(toks)))
        return len(toks) - start


# --------------------------------------------------------------------------------------------------
# chat template

def _tojson(value, indent=None, sort_keys=False, separators=None, ensure_ascii=False):
    return json.dumps(value, indent=indent, sort_keys=sort_keys, separators=separators, ensure_ascii=ensure_ascii)


def _raise(msg):
    raise jinja2.exceptions.TemplateError(msg)


def load_template(path):
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != TEMPLATE_SHA256:
        raise ValueError(f"SHA-256 checksum mismatch for chat template: {path}")
    # the Hugging Face {% generation %} block only marks assistant text for training; render its contents
    src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", raw.decode("utf-8"))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals = {"namespace": env.globals["namespace"], "raise_exception": _raise}
    env.filters = {name: env.filters[name] for name in ("dictsort", "float", "trim")}
    env.filters["tojson"] = _tojson
    return env.from_string(src)


def gguf_arch(path):
    """general.architecture of a GGUF file ("" when it cannot be read)."""
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return ""
            f.read(4 + 8)
            nkv = int.from_bytes(f.read(8), "little")
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            for _ in range(min(nkv, 64)):
                k = f.read(int.from_bytes(f.read(8), "little")).decode("utf-8", "replace")
                t = int.from_bytes(f.read(4), "little")
                if t == 8:
                    v = f.read(int.from_bytes(f.read(8), "little")).decode("utf-8", "replace")
                    if k == "general.architecture":
                        return v
                elif t in sizes:
                    f.read(sizes[t])
                else:
                    return ""  # an array before the architecture key: not expected
    except OSError:
        pass
    return ""


def load_template_qwen4(path):
    """The Qwen4 template as the GGUF carries it (qwen4_assets); rendered in the same sandbox."""
    src = re.sub(r"\{%-?\s*(end)?generation\s*-?%\}", "", Path(path).read_text(encoding="utf-8"))
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.globals = {"namespace": env.globals["namespace"], "raise_exception": _raise}
    env.filters = {name: env.filters[name] for name in ("default", "trim", "items", "sort", "string", "dictsort")}
    env.filters["tojson"] = _tojson
    return env.from_string(src)


# Qwen4: tokenizer.json (byte-level BPE, llama.cpp's "qwen4" pre-tokenizer: the Qwen3.5 split, whole-word vocabulary
# hits before merges) and chat_template.jinja come from the model's own GGUF metadata
QWEN4_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+"
               r"|\s+(?!\S)|\s+")
_GGUF_T = {0: ('B', 1), 1: ('b', 1), 2: ('H', 2), 3: ('h', 2), 4: ('I', 4), 5: ('i', 4), 6: ('f', 4), 7: ('?', 1),
           10: ('Q', 8), 11: ('q', 8), 12: ('d', 8)}


def gguf_meta(path, want):
    """The metadata keys in `want` of a GGUF file."""
    out = {}
    with open(path, 'rb') as f:
        def rd(fmt, n):
            return struct.unpack('<' + fmt, f.read(n))[0]

        def rstr():
            return f.read(rd('Q', 8)).decode('utf-8', 'surrogatepass')

        def rval(t):
            if t == 8:
                return rstr()
            if t == 9:
                at, n = rd('I', 4), rd('Q', 8)
                return [rval(at) for _ in range(n)]
            fmt, n = _GGUF_T[t]
            return rd(fmt, n)

        if f.read(4) != b'GGUF':
            raise ValueError(f"{path}: not a GGUF file")
        rd('I', 4)
        rd('Q', 8)
        nkv = rd('Q', 8)
        for _ in range(nkv):
            k = rstr()
            v = rval(rd('I', 4))
            if k in want:
                out[k] = v
    return out


def build_qwen4_assets(gguf, out):
    meta = gguf_meta(gguf, {"tokenizer.ggml.model", "tokenizer.ggml.pre", "tokenizer.ggml.tokens", "tokenizer.ggml.token_type",
                            "tokenizer.ggml.merges", "tokenizer.chat_template"})
    if meta.get("tokenizer.ggml.model") != "gpt2" or meta.get("tokenizer.ggml.pre") != "qwen4":
        raise ValueError("expected a gpt2 / qwen4 tokenizer in the GGUF")
    toks, types, merges = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"], meta["tokenizer.ggml.merges"]
    added = [{"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False,
              "special": True} for i, (t, ty) in enumerate(zip(toks, types)) if ty in (3, 4)]
    tj = {
        "version": "1.0", "truncation": None, "padding": None, "added_tokens": added, "normalizer": {"type": "NFC"},
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
            {"type": "Split", "pattern": {"Regex": QWEN4_SPLIT}, "behavior": "Isolated", "invert": False},
            {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}]},
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "", "end_of_word_suffix": "",
                  "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                  "vocab": {t: i for i, t in enumerate(toks)}, "merges": [m.split(" ", 1) for m in merges]},
    }
    out.mkdir(parents=True, exist_ok=True)
    (out / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False), encoding="utf-8")
    (out / "chat_template.jinja").write_text(meta["tokenizer.chat_template"], encoding="utf-8")


def qwen4_assets(model):
    """tokenizer.json and chat_template.jinja for a Qwen4 GGUF, built from its metadata once (cached by file) in
    $XDG_CACHE_HOME/arcangel (else ~/.cache/arcangel; the temporary directory when neither is writable, e.g. in a
    container)."""
    st = os.stat(model)
    key = hashlib.sha256(f"{Path(model).resolve()}:{st.st_size}:{int(st.st_mtime)}".encode()).hexdigest()[:16]
    bases = [Path(os.environ["XDG_CACHE_HOME"])] if os.environ.get("XDG_CACHE_HOME") else []
    bases += [Path.home() / ".cache", Path(tempfile.gettempdir())]
    err = None
    for base in bases:
        out = base / "arcangel" / f"qwen4-{key}"
        if (out / "tokenizer.json").exists() and (out / "chat_template.jinja").exists():
            return out
        try:
            build_qwen4_assets(model, out)
            return out
        except OSError as e:  # not writable: the next place
            err = e
    raise RuntimeError(f"could not write the Qwen4 tokenizer and chat template: {err}")


def normalise_messages(messages):
    """OpenAI messages -> what the Inkling template expects (tool call arguments as objects)."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        if m.get("tool_calls"):
            tcs = []
            for tc in m["tool_calls"]:
                tc = json.loads(json.dumps(tc))
                fn = tc.get("function", {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args) if args.strip() else {}
                    except json.JSONDecodeError:
                        fn["arguments"] = {}
                tcs.append(tc)
            m["tool_calls"] = tcs
        if m.get("role") == "developer":
            m["role"] = "system"
        out.append(m)
    return out


# --------------------------------------------------------------------------------------------------
# sampling and output parsing

def filtered_probs(logits, temperature, top_p, top_k):
    k = top_k if top_k and top_k > 0 else 4096
    k = min(k, logits.size)
    idx = np.argpartition(logits, -k)[-k:]
    vals = logits[idx].astype(np.float64) / temperature
    order = np.argsort(-vals)
    idx, vals = idx[order], vals[order]
    p = np.exp(vals - vals[0])
    p /= p.sum()
    if 0 < top_p < 1:
        keep = int(np.searchsorted(np.cumsum(p), top_p) + 1)
        idx, p = idx[:keep], p[:keep] / p[:keep].sum()
    return idx, p


def sample(logits, temperature, top_p, top_k, rng):
    if temperature <= 0:
        return int(np.argmax(logits))
    idx, p = filtered_probs(logits, temperature, top_p, top_k)
    return int(rng.choice(idx, p=p))


def verify_accept_greedy(draft, pred):
    for a, d in enumerate(draft):
        if pred[a] != d:
            return a, int(pred[a])
    return len(draft), int(pred[len(draft)])


def verify_accept_probabilistic(draft, vlogits, temperature, top_p, top_k, rng):
    for a, d in enumerate(draft):
        idx, p = filtered_probs(vlogits[a], temperature, top_p, top_k)
        matches = np.nonzero(idx == d)[0]
        pd = float(p[matches[0]]) if matches.size else 0.0
        if pd >= 1.0 or (pd > 0.0 and rng.random() < pd):
            continue
        if matches.size:
            p = p.copy()
            p[matches[0]] = 0.0
            s = float(p.sum())
            p = p / s if s > 0.0 else np.ones_like(p) / p.size
        return a, int(rng.choice(idx, p=p))
    return len(draft), sample(vlogits[len(draft)], temperature, top_p, top_k, rng)


def verify_accept_spec_probabilistic(draft, draft_q, vlogits, temperature, top_p, top_k, rng):
    """Lossless speculative rejection sampling given draft distribution q per slot (idx, probs)."""
    for a, d in enumerate(draft):
        idx_p, p = filtered_probs(vlogits[a], temperature, top_p, top_k)
        idx_q, q = draft_q[a]
        mp = np.nonzero(idx_p == d)[0]
        p_d = float(p[mp[0]]) if mp.size else 0.0
        mq = np.nonzero(idx_q == d)[0]
        q_d = float(q[mq[0]]) if mq.size else 0.0
        if q_d > 0.0 and rng.random() < min(1.0, p_d / q_d):
            continue
        q_map = dict(zip(idx_q.tolist(), q.tolist()))
        q_on_p = np.array([q_map.get(int(tid), 0.0) for tid in idx_p], dtype=np.float64)
        res = np.maximum(0.0, p - q_on_p)
        s = float(res.sum())
        if s > 0.0:
            return a, int(rng.choice(idx_p, p=res / s))
        return a, int(rng.choice(idx_p, p=p))
    return len(draft), sample(vlogits[len(draft)], temperature, top_p, top_k, rng)


class PromptLookupDrafter:
    """N-gram suffix matcher over prompt + accepted tokens (never matches the live suffix itself)."""

    def __init__(self, seq=(), min_match=8, n_grams=(16, 8)):
        self.min_match = min_match
        self.n_grams = tuple(sorted({n for n in n_grams if n >= min_match} | {min_match}, reverse=True))
        self.seq = []
        self.idx = {}
        self.reset(seq)

    def _index_at(self, end):
        for n in self.n_grams:
            if end >= n:
                self.idx[(n, tuple(self.seq[end - n:end]))] = end

    def reset(self, seq):
        self.seq = list(seq)
        self.idx = {}
        for end in range(1, len(self.seq)):
            self._index_at(end)

    def append(self, tok):
        self.seq.append(tok)
        if len(self.seq) > 1:
            self._index_at(len(self.seq) - 1)

    def propose(self, max_k):
        if max_k <= 0:
            return []
        for n in self.n_grams:
            if len(self.seq) >= n:
                j = self.idx.get((n, tuple(self.seq[-n:])))
                if j is not None:
                    return list(self.seq[j:j + max_k])
        return []


def model_fingerprint(path):
    """Token-space id for the cache: size + mtime of the model file (no 9 GB read at start-up)."""
    try:
        st = os.stat(path)
        return f"{os.path.basename(path)}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return str(path)


def ngram_cache_path(path, model_fp):
    """Resolve the cache file for one model.

    A directory holds one file per model (named after the model file plus a digest of its
    fingerprint), so loading another model keeps its own entries instead of overwriting the
    previous model's file. A directory is detected when the path exists as one, ends with a
    separator, or has no suffix (so a not-yet-created `Ngram-ext` still means "directory").
    A plain file path keeps the single-file behaviour; the snapshot still records the model and
    starts empty when the fingerprint does not match.
    """
    p = Path(path)
    is_dir = str(path).endswith(("/", os.sep)) or p.is_dir() or (not p.exists() and not p.suffix)
    if not is_dir:
        return p
    base = os.path.basename(str(model_fp).split(":", 1)[0]) or "model"
    if base.lower().endswith(".gguf"):
        base = base[:-5]
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip("-._") or "model"
    digest = hashlib.blake2b(str(model_fp).encode(), digest_size=4).hexdigest()
    return p / f"{slug}-{digest}.bin"


class ExternalNGramCache:
    """n-gram -> continuation store persisted across requests (the external counterpart of
    PromptLookupDrafter, in the spirit of llama.cpp's ngram-map-k cache).

    Keys are the same token n-grams the in-context drafter uses, packed as int32; values are up to
    max_cont continuation tokens. Entries carry kept/tries counters so an entry that stops paying
    (stale code, another domain) stops being proposed. Every proposal is still verified by the target,
    so a bad entry can only cost speed, never change the output. The file is tied to the model's
    fingerprint (token ids are model-specific) and written atomically.

    Persistence: after the first snapshot, changes go to an append-only journal
    (<path>.journal): each record carries a sequence number, the entry hash, the key/continuation
    bytes and a CRC32, and the file is fsynced. Loading replays the journal over the snapshot and
    stops at the first short read or CRC mismatch, so a crash mid-append leaves every previous record
    usable. Compaction writes a new snapshot (tmp + fsync + rename) and only then resets the journal;
    records already covered by the snapshot (seq <= snapshot seq) are skipped on replay, so a crash
    between the rename and the reset cannot corrupt or regress the cache.
    """
    VERSION = 1
    JOURNAL_MAGIC = b"NGJRNL01"
    JOURNAL_VERSION = 1
    JOURNAL_HEADER = struct.Struct("<8sIQ")   # magic, version, fingerprint digest
    JOURNAL_MAX_RECORD = 4096                 # sanity bound for a single record payload

    def __init__(self, path, model_fp, n_grams=(16, 8), min_match=8, max_cont=15,
                 max_entries=200_000, min_conf=0.4, journal=True, journal_max_bytes=8 << 20):
        self.config_path = Path(path)      # what the user configured (file or directory)
        self.path = ngram_cache_path(path, model_fp)  # the file that belongs to this model
        self.model_fp = model_fp
        self.n_grams = tuple(sorted({n for n in n_grams if n >= min_match} | {min_match}, reverse=True))
        self.max_cont = max_cont
        self.max_n = max(self.n_grams)
        self.max_entries = max_entries
        self.min_conf = min_conf
        self.map = {}      # hash64 -> [key_bytes, cont_bytes, kept, tries]
        self.dirty = False
        self.journal_enabled = bool(journal)
        self.journal_path = Path(str(self.path) + ".journal")
        self.journal_max_bytes = max(1024, int(journal_max_bytes))
        self._journal_fp = int.from_bytes(hashlib.blake2b(str(model_fp).encode(), digest_size=8).digest(), "little")
        self._seq = 0              # last sequence number written to the journal
        self._dirty_keys = set()   # hashes changed since the last journal append/snapshot
        self.load()

    @staticmethod
    def _h(key_bytes):
        return int.from_bytes(hashlib.blake2b(key_bytes, digest_size=8).digest(), "little")

    @staticmethod
    def _pack(toks):
        return struct.pack(f"<{len(toks)}i", *toks)

    @staticmethod
    def _unpack(blob):
        return list(struct.unpack(f"<{len(blob) // 4}i", blob))

    def _trim(self):
        """Keep the map within max_entries (FIFO): a snapshot written with a larger limit, or a
        replay that added faster than one eviction per record, must not leave it oversized."""
        while len(self.map) > self.max_entries:
            self.map.pop(next(iter(self.map)))

    def _journal_header(self):
        return self.JOURNAL_HEADER.pack(self.JOURNAL_MAGIC, self.JOURNAL_VERSION, self._journal_fp)

    def load(self):
        blob = None
        try:
            with open(self.path, "rb") as f:
                blob = pickle.load(f)
        except FileNotFoundError:
            pass
        except Exception as e:  # corrupt/truncated: start clean instead of refusing to serve
            print(f"n-gram cache: ignoring {self.path}: {e}", flush=True)
        if blob is not None:
            if blob.get("version") != self.VERSION or blob.get("model") != self.model_fp:
                print(f"n-gram cache: {self.path} belongs to another model/version; starting empty", flush=True)
            else:
                self.map = blob.get("map", {})
                self._seq = int(blob.get("seq", 0) or 0)
        if self.journal_enabled:
            self._journal_replay()
        self._trim()

    def _journal_replay(self):
        try:
            data = self.journal_path.read_bytes()
        except FileNotFoundError:
            return
        except OSError as e:
            print(f"n-gram cache: cannot read {self.journal_path}: {e}", flush=True)
            return
        hdr = self.JOURNAL_HEADER.size
        if len(data) < hdr:
            if data:
                print(f"n-gram cache: {self.journal_path} has a truncated header; ignoring", flush=True)
            return
        magic, ver, fp8 = self.JOURNAL_HEADER.unpack_from(data, 0)
        if magic != self.JOURNAL_MAGIC or ver != self.JOURNAL_VERSION or fp8 != self._journal_fp:
            print(f"n-gram cache: {self.journal_path} belongs to another model/version; discarding", flush=True)
            try:
                self.journal_path.unlink()
            except OSError:
                pass
            return
        pos = hdr
        applied = skipped = 0
        while pos + 8 <= len(data):
            ln, = struct.unpack_from("<I", data, pos)
            if ln < 18 or ln > self.JOURNAL_MAX_RECORD or pos + 8 + ln > len(data):
                print(f"n-gram cache: journal truncated at byte {pos}; keeping the records before it", flush=True)
                break
            payload = data[pos + 4:pos + 4 + ln]
            crc, = struct.unpack_from("<I", data, pos + 4 + ln)
            rec_at = pos
            if (zlib.crc32(payload) & 0xFFFFFFFF) != crc:
                print(f"n-gram cache: journal CRC mismatch at byte {rec_at}; keeping the records before it", flush=True)
                break
            pos += 8 + ln
            seq, h, klen = struct.unpack_from("<QQH", payload, 0)
            o = 18
            key = payload[o:o + 4 * klen]
            o += 4 * klen
            clen, = struct.unpack_from("<H", payload, o)
            o += 2
            cont = payload[o:o + 4 * clen]
            o += 4 * clen
            if o + 8 != len(payload) or len(key) != 4 * klen or len(cont) != 4 * clen or self._h(key) != h:
                print(f"n-gram cache: journal record at byte {rec_at} is malformed; stopping", flush=True)
                break
            kept, tries = struct.unpack_from("<II", payload, o)
            if seq <= self._seq:
                skipped += 1
                continue
            self.map[h] = [key, cont, kept, tries]
            self._seq = seq
            if len(self.map) > self.max_entries:
                self.map.pop(next(iter(self.map)))  # FIFO eviction
            applied += 1
        if applied or skipped:
            print(f"n-gram cache: journal replayed {applied} entries ({skipped} already in the snapshot)", flush=True)

    def _journal_append(self):
        frames = bytearray()
        for h in self._dirty_keys:
            e = self.map.get(h)
            if e is None:
                continue
            key, cont, kept, tries = e
            self._seq += 1
            payload = (struct.pack("<QQH", self._seq, h, len(key) // 4) + key
                       + struct.pack("<H", len(cont) // 4) + cont
                       + struct.pack("<II", kept, tries))
            frames += struct.pack("<I", len(payload)) + payload + struct.pack("<I", zlib.crc32(payload) & 0xFFFFFFFF)
        if frames:
            # the journal may have been removed (or the reset interrupted) while the snapshot
            # exists: never append records to a file without the header.
            try:
                size = self.journal_path.stat().st_size
            except OSError:
                size = 0
            with open(self.journal_path, "ab" if size >= self.JOURNAL_HEADER.size else "wb") as f:
                if size < self.JOURNAL_HEADER.size:
                    f.write(self._journal_header())
                f.write(frames)
                f.flush()
                os.fsync(f.fileno())
        self._dirty_keys.clear()
        self.dirty = False

    def _reset_journal(self):
        if not self.journal_enabled:
            return
        try:
            tmp = str(self.journal_path) + ".tmp"
            with open(tmp, "wb") as f:
                f.write(self._journal_header())
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.journal_path)
        except Exception as e:
            print(f"n-gram cache: journal reset failed: {e}", flush=True)

    def _fsync_dir(self):
        try:
            dfd = os.open(str(self.path.parent), os.O_RDONLY)
            try:
                os.fsync(dfd)
            finally:
                os.close(dfd)
        except OSError:
            pass

    def compact(self):
        """Fold everything into a new snapshot (tmp + fsync + atomic rename), then reset the journal."""
        tmp = None
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            fd, tmp = tempfile.mkstemp(dir=str(self.path.parent), prefix=self.path.name + ".")
            with os.fdopen(fd, "wb") as f:
                pickle.dump({"version": self.VERSION, "model": self.model_fp,
                             "seq": self._seq, "map": self.map}, f,
                            protocol=pickle.HIGHEST_PROTOCOL)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.path)
            tmp = None  # renamed: no longer a temporary file
            self._fsync_dir()
            # only after the snapshot is durable: a crash in between is harmless, the records are
            # already covered (seq <= snapshot seq) and replay skips them
            self._reset_journal()
            self.dirty = False
            self._dirty_keys.clear()
            dt = time.perf_counter() - t0
            if dt >= 0.5:
                print(f"n-gram cache: snapshot took {dt*1000:.0f} ms for {len(self.map)} entries", flush=True)
        except Exception as e:
            if tmp is not None:
                try:
                    os.unlink(tmp)
                except OSError:
                    pass
            print(f"n-gram cache: save failed: {e}", flush=True)

    def save(self):
        if not self.dirty:
            return
        if not self.journal_enabled:
            self.compact()
            return
        # no snapshot yet, or a burst too large for the journal: write one directly
        if (not self.path.exists() or not self._dirty_keys
                or len(self._dirty_keys) * 160 >= self.journal_max_bytes):
            self.compact()
            return
        self._journal_append()
        try:
            if self.journal_path.stat().st_size >= self.journal_max_bytes:
                self.compact()
        except OSError:
            pass

    def close(self):
        """Clean shutdown: fold the journal into a snapshot so the next start reads a single file."""
        if not self.journal_enabled:
            self.save()
            return
        try:
            pending = self.journal_path.stat().st_size > self.JOURNAL_HEADER.size
        except OSError:
            pending = False
        if self.dirty or pending or not self.path.exists():
            self.compact()

    def propose(self, seq, max_k):
        """Longest n-gram match wins; returns (draft tokens, matched suffix) or ([], None)."""
        if max_k <= 0:
            return [], None
        for n in self.n_grams:
            if len(seq) < n:
                continue
            kb = self._pack(seq[-n:])
            e = self.map.get(self._h(kb))
            if e is None or e[0] != kb:  # miss or hash collision
                continue
            kept, tries = e[2], e[3]
            if tries >= 2 and kept / tries < self.min_conf:
                continue
            return self._unpack(e[1])[:max_k], list(seq[-self.max_n:])
        return [], None

    def note(self, suffix, kept, drafted):
        """Count the check on every n-gram of the suffix, so a bad entry cannot hide behind a shorter one."""
        for n in self.n_grams:
            if len(suffix) < n:
                continue
            kb = self._pack(suffix[-n:])
            h = self._h(kb)
            e = self.map.get(h)
            if e is None or e[0] != kb:
                continue
            e[2] += kept
            e[3] += drafted
            self._dirty_keys.add(h)
        self.dirty = True

    def index(self, seq, start=0):
        """Add the n-grams ending at/after `start` (the generated part) with their continuation."""
        added = 0
        for end in range(max(1, start), len(seq)):
            cont = seq[end:end + self.max_cont]
            if not cont:
                break
            cb = self._pack(cont)
            for n in self.n_grams:
                if end < n:
                    continue
                kb = self._pack(seq[end - n:end])
                h = self._h(kb)
                old = self.map.get(h)
                if old is not None:
                    if old[0] != kb:  # collision: keep the incumbent
                        continue
                    old[1] = cb
                    self._dirty_keys.add(h)
                else:
                    if len(self.map) >= self.max_entries:
                        self.map.pop(next(iter(self.map)))  # FIFO eviction
                    self.map[h] = [kb, cb, 0, 0]
                    self._dirty_keys.add(h)
                    added += 1
        # updating an existing continuation also has to reach the journal, so dirty_keys counts too
        self.dirty = self.dirty or added > 0 or bool(self._dirty_keys)
        return added


class OutputParser:
    """Turns generated token ids into reasoning / text deltas and tool calls, as they arrive."""

    def __init__(self, tok, ids):
        self.tok = tok
        self.ids = ids
        self.mode = None  # None (between blocks), "header", "think", "text", "tool"
        self.block = []   # token ids of the current block's body
        self.sent = ""    # text of the current block already emitted
        self.anchor_ids = []
        self.anchor_text = ""
        self.pending = []
        self.header = []  # token ids of a tool header (the tool's name)
        self.tool_calls = []
        self.events = []  # (kind, value): ("reasoning", str) / ("content", str) / ("tool", dict)

    def _reset_block(self, mode, tok_list=None):
        self.mode = mode
        self.block = list(tok_list) if tok_list else []
        self.sent = ""
        self.anchor_ids = []
        self.anchor_text = ""
        self.pending = list(tok_list) if tok_list else []

    def _set_anchor(self):
        cand = self.pending[-1:]
        cand_txt = self.tok.decode(cand, skip_special_tokens=False)
        if not cand_txt.endswith("\ufffd") and not cand_txt.startswith("\ufffd"):
            self.anchor_ids, self.anchor_text = cand, cand_txt
            return
        cand = (self.anchor_ids + self.pending)[-4:]
        cand_txt = self.tok.decode(cand, skip_special_tokens=False)
        if not cand_txt.endswith("\ufffd") and not cand_txt.startswith("\ufffd"):
            self.anchor_ids, self.anchor_text = cand, cand_txt
        else:
            self.anchor_ids, self.anchor_text = [], ""

    def _flush(self, final=False):
        if not self.pending:
            return
        chunk = self.tok.decode(self.anchor_ids + self.pending, skip_special_tokens=False)
        if not final and chunk.endswith("\ufffd"):
            return  # a multi-byte character is not complete yet
        if chunk.startswith(self.anchor_text):
            new = chunk[len(self.anchor_text):]
            if new and self.mode in ("think", "text"):
                self.events.append(("reasoning" if self.mode == "think" else "content", new))
            self.sent += new
            self._set_anchor()
            self.pending = []
            return
        # Fallback if a token alters the decoded anchor boundary
        text = self.tok.decode(self.block, skip_special_tokens=False)
        if not final and text.endswith("\ufffd"):
            return
        new = text[len(self.sent):]
        if new and self.mode in ("think", "text"):
            self.events.append(("reasoning" if self.mode == "think" else "content", new))
        self.sent = text
        self._set_anchor()
        self.pending = []

    def feed(self, t):
        i = self.ids
        if t == i[T_MODEL]:
            self._reset_block("header")
            self.header = []
        elif self.mode == "header" and t == i[T_THINK]:
            self.mode = "think"
        elif self.mode == "header" and t == i[T_TEXT]:
            self.mode = "text"
        elif self.mode == "header" and t == i[T_TOOL]:
            self.mode = "tool"
        elif t == i[T_END]:
            if self.mode in ("think", "text"):
                self._flush(final=True)
            elif self.mode == "tool":
                self._close_tool()
            self._reset_block(None)
        elif self.mode == "header":
            self.header.append(t)
        elif self.mode in ("think", "text", "tool"):
            self.block.append(t)
            if self.mode != "tool":
                self.pending.append(t)
                self._flush()
        else:
            # text outside any block (should not happen): treat as content
            self._reset_block("text", [t])
            self._flush()

    def _close_tool(self):
        name = self.tok.decode(self.header, skip_special_tokens=False).strip()
        body = self.tok.decode(self.block, skip_special_tokens=False)
        try:
            obj = json.loads(body)
            args = obj.get("args", {})
            name = obj.get("name", name) or name
        except json.JSONDecodeError:
            args = {"_raw": body}
        call = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        self.tool_calls.append(call)
        self.events.append(("tool", call))

    def take(self):
        ev, self.events = self.events, []
        return ev


class Qwen4Parser:
    """Qwen4 output: reasoning until </think> (the prompt opens <think>), then text; tool calls as
    <tool_call><function=NAME><parameter=P>VALUE</parameter>...</function></tool_call>."""

    def __init__(self, tok, thinking):
        self.tok = tok
        self.think_end = tok.token_to_id("</think>")
        self.tool_start = tok.token_to_id("<tool_call>")
        self.tool_end = tok.token_to_id("</tool_call>")
        self.mode = "think" if thinking else "text"
        self.block = []    # token ids of the current block (tool bodies are parsed whole)
        self.pending = []  # ids not yet emitted
        self.anchor = []   # the last emitted ids, decoded with the pending ones so multi-token characters join up
        self.started = False  # something emitted in this block (leading newlines are dropped before that)
        self.tool_calls = []
        self.events = []

    def _flush(self, final=False):
        if self.mode not in ("think", "text") or not self.pending:
            return
        a = self.tok.decode(self.anchor, skip_special_tokens=False) if self.anchor else ""
        full = self.tok.decode(self.anchor + self.pending, skip_special_tokens=False)
        if not final and full.endswith("\ufffd"):
            return  # a multi-byte character is not complete yet
        new = full[len(a):] if full.startswith(a) else full
        if not self.started:
            new = new.lstrip("\n")
        if new:
            self.events.append(("reasoning" if self.mode == "think" else "content", new))
            self.started = True
        self.anchor = (self.anchor + self.pending)[-3:]
        self.pending = []

    def _switch(self, mode):
        self._flush(final=True)
        self.mode, self.block, self.pending, self.anchor, self.started = mode, [], [], [], False

    def feed(self, t):
        if t == self.think_end and self.mode == "think":
            self._switch("text")
        elif t == self.tool_start:
            self._switch("tool")
        elif t == self.tool_end and self.mode == "tool":
            self._close_tool()
            self._switch("text")
        elif self.mode == "tool":
            self.block.append(t)
        else:
            self.pending.append(t)
            self._flush()

    def _close_tool(self):
        body = self.tok.decode(self.block, skip_special_tokens=False)
        m = re.search(r"<function=([^>\n]+)>", body)
        name = m.group(1).strip() if m else ""
        args = {}
        for pm in re.finditer(r"<parameter=([^>\n]+)>\n?(.*?)\n?</parameter>", body, re.S):
            val = pm.group(2)
            try:
                args[pm.group(1).strip()] = json.loads(val)
            except (json.JSONDecodeError, ValueError):
                args[pm.group(1).strip()] = val
        call = {"id": "call_" + uuid.uuid4().hex[:24], "type": "function",
                "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}
        self.tool_calls.append(call)
        self.events.append(("tool", call))

    def take(self):
        ev, self.events = self.events, []
        return ev


# --------------------------------------------------------------------------------------------------
# HTTP

class Server:
    qwen4 = False  # set by __init__ for a Qwen4 GGUF (tests build a Server without it)

    def __init__(self, args):
        self.args = args
        self.qwen4 = gguf_arch(args.model) == "qwen4exp"
        if self.qwen4:
            assets = Path(args.assets) if args.assets else qwen4_assets(args.model)
            self.tmpl = load_template_qwen4(assets / "chat_template.jinja")
            self.tok = Tokenizer.from_file(str(assets / "tokenizer.json"))
            self.ids = {T_STOP: self.tok.token_to_id("<|im_end|>")}
            if args.name == "inkling-2-mini":
                args.name = "qwen4-35b-a3b"
        else:
            assets = Path(args.assets) if args.assets else HERE
            self.tmpl = load_template(assets / "chat_template.jinja")
            self.tok = Tokenizer.from_file(str(assets / "tokenizer.json"))
            self.ids = {s: self.tok.token_to_id(s) for s in (T_MODEL, T_THINK, T_TEXT, T_TOOL, T_END, T_STOP)}
        self.eos_id = self.tok.token_to_id("<|endoftext|>")
        lib = Path(args.lib) if args.lib else HERE.parent / "build" / "libinkling.so"
        dspark_path = getattr(args, "spec_dspark", None)
        dflash2_dir = None if getattr(args, "no_spec_dflash2", False) else getattr(args, "spec_dflash2", None)
        if dspark_path and bool(getattr(args, "spec_copy", False)):
            raise ValueError("--spec-dspark and --spec-copy are mutually exclusive")
        if dspark_path and dflash2_dir:
            raise ValueError("--spec-dspark and --spec-dflash2 are mutually exclusive")
        # With expert offloading, checks run the offloaded layers' experts on the CPU, batched over the check's tokens
        # (CpuExperts::run_batch), next to the cached ones on the GPU: copy drafting and DFlash2 work there too
        # (B580, UD-Q4_K_XL offload: +5% prose, +21% new code, +64% a file rewrite). ARCANGEL_OFFLOAD_SPEC=0 turns them
        # off there; DSpark stays off with offloading.
        offload = os.environ.get("INK_OFFLOAD", "none") not in ("", "none")
        if offload and (dspark_path or dflash2_dir or getattr(args, "spec_copy", False)):
            if os.environ.get("ARCANGEL_OFFLOAD_SPEC", "") == "0":
                print("speculative decoding: off with expert offloading (ARCANGEL_OFFLOAD_SPEC=0)", flush=True)
                dflash2_dir = None
                args.spec_dflash2 = None
                args.spec_copy = False
            elif dspark_path:
                print("speculative decoding: DSpark is not used with expert offloading", flush=True)
            dspark_path = None
            args.spec_dspark = None
        t0 = time.time()
        self.eng = Engine(lib, args.model, args.n_ctx, args.chunk, args.kv_bits, args.stash_ram_gb, dspark_path=dspark_path,
                          dflash2_dir=dflash2_dir)
        self.version = version_string()
        tp = os.environ.get("ARCANGEL_TP", "")
        tp_note = f", tensor parallel over devices {os.environ.get('ARCANGEL_TP_DEVS') or 'auto'} (EXPERIMENTAL)" if tp not in ("", "0", "1") else ""
        print(f"ArcAngel {self.version}: engine ready in {time.time() - t0:.1f} s: context {args.n_ctx}, {args.kv_bits}-bit KV cache, prompt chunk {self.eng.chunk}, vocab {self.eng.n_vocab}{tp_note}", flush=True)
        self.model_info = {
            "id": args.name,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "arcangel",
            "aliases": [args.name],
            "tags": [],
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "context_length": self.eng.n_ctx,
            "meta": {"n_ctx": self.eng.n_ctx, "n_vocab": self.eng.n_vocab},
        }
        self.lock = threading.Lock()
        self.rng = np.random.default_rng()
        # running totals for GET /stats (the Omarchy panel's speed line); written only under self.lock
        self.stats = {"started": int(time.time()), "requests": 0, "prompt_tokens": 0, "completion_tokens": 0,
                      "gen_s": 0.0, "last": None, "last_at": None}
        # external n-gram cache (ARCANGEL_NGRAM_CACHE / --ngram-cache): the copy-drafting index persists
        # across requests and restarts. It is a second source of copy drafts, so it needs the copy path.
        self.ngram = None
        self._ngram_req = 0
        # persist after every response by default: a crash must not lose the n-grams just learned.
        # a seeded cache of hundreds of thousands of entries makes the full pickle rewrite expensive,
        # so ARCANGEL_NGRAM_SAVE_EVERY (N > 1) batches it again.
        try:
            self._ngram_save_every = max(1, int(os.environ.get("ARCANGEL_NGRAM_SAVE_EVERY", "1")))
        except ValueError:
            self._ngram_save_every = 1
        # append-only journal: save() writes only the entries that changed, so a 200k-entry cache
        # does not pay a full pickle rewrite after every response. 0/off/false/no disables it.
        _jrnl = os.environ.get("ARCANGEL_NGRAM_JOURNAL", "1").strip().lower()
        _jrnl_on = _jrnl not in ("0", "off", "false", "no")
        try:
            _jrnl_mb = max(1, int(os.environ.get("ARCANGEL_NGRAM_JOURNAL_MAX_MB", "8")))
        except ValueError:
            _jrnl_mb = 8
        if getattr(args, "ngram_cache", None):
            if not getattr(args, "spec_copy", False):
                args.spec_copy = True
            self.ngram = ExternalNGramCache(args.ngram_cache, model_fingerprint(args.model),
                                            min_match=getattr(args, "spec_min_match", 8),
                                            max_entries=getattr(args, "ngram_max_entries", 200000),
                                            min_conf=getattr(args, "ngram_min_conf", 0.4),
                                            journal=_jrnl_on, journal_max_bytes=_jrnl_mb << 20)
            where = str(self.ngram.path)
            if self.ngram.path != self.ngram.config_path:
                where += f" (per-model in {self.ngram.config_path})"
            print(f"n-gram cache: {len(self.ngram.map)} entries, {where} "
                  f"(journal {'on' if _jrnl_on else 'off'}, {_jrnl_mb} MB)", flush=True)
            atexit.register(self.ngram.close)

    def render(self, body):
        kw = dict(body.get("chat_template_kwargs") or {})
        effort = body.get("reasoning_effort") or kw.get("reasoning_effort") or self.args.reasoning_effort
        tools = body.get("tools") or None
        if body.get("tool_choice") == "none":
            tools = None
        if self.qwen4:
            if effort not in ("xhigh", "high", "low", "off"):
                effort = {"none": "off", "minimal": "off", "medium": "high"}.get(effort, "low")
            if kw.get("enable_thinking") is False:
                effort = "off"
            self._q4_thinking = effort != "off"
            return self.tmpl.render(messages=normalise_messages(body.get("messages", [])), tools=tools,
                                    reasoning_effort=effort, add_generation_prompt=True)
        prompt = self.tmpl.render(messages=normalise_messages(body.get("messages", [])), tools=tools,
                                  reasoning_effort=effort, add_generation_prompt=True)
        return prompt

    def generate(self, body, emit, gone=None):
        """Run one chat completion; emit(kind, value) for streaming. Returns the final result dict.
        gone(): True when the client has disconnected (checked every 16 tokens; generation stops)."""
        prompt = self.render(body)
        toks = self.tok.encode(prompt, add_special_tokens=False).ids
        max_new = int(body.get("max_completion_tokens") or body.get("max_tokens") or self.args.max_tokens)
        max_new = max(1, min(max_new, self.eng.n_ctx - len(toks) - 1))
        temp = float(body.get("temperature", self.args.temperature))
        top_p = float(body.get("top_p", 1.0))
        top_k = int(body.get("top_k", 0) or 0)
        rng = np.random.default_rng(body["seed"]) if body.get("seed") is not None else self.rng
        parser = Qwen4Parser(self.tok, getattr(self, "_q4_thinking", True)) if self.qwen4 else OutputParser(self.tok, self.ids)
        t0 = time.time()
        processed = self.eng.load_prompt(toks)
        t1 = time.time()
        pos = len(toks)
        stop_id = self.ids[T_STOP]
        eos_id = self.eos_id
        spec_copy = bool(getattr(self.args, "spec_copy", False))
        spec_dspark = bool(getattr(self.args, "spec_dspark", None)) or bool(getattr(self.eng, "has_dspark", False))
        spec_dflash2 = bool(getattr(self.eng, "has_dflash2", False))
        spec_mtp = bool(getattr(self.eng, "has_mtp", False)) and os.environ.get("ARCANGEL_MTP", "1") != "0"
        draft_k = int(getattr(self.args, "spec_draft_k", 3))
        mtp_k = int(os.environ.get("ARCANGEL_MTP_K", "1"))
        conf_thr = float(os.environ.get("ARCANGEL_SPEC_CONF", "0") or 0.0)
        conf_file = os.environ.get("ARCANGEL_SPEC_CONF_FILE")
        if conf_file:
            try:
                conf_thr = float(open(conf_file).read().strip() or 0.0)
            except OSError:
                pass
        conf_dbg = bool(os.environ.get("ARCANGEL_SPEC_CONF_DEBUG", ""))
        conf_enabled = self.eng.has_mtp and hasattr(self.eng.lib, "ink_mtp_draft_conf") and (conf_thr > 0 or conf_dbg)
        mtp_conf_total = mtp_conf_gated = 0
        copy_k = 7 if spec_dflash2 else draft_k  # with DFlash2 the copy matches get a full check of 8
        # a copy run that was kept whole earns a long draft next (a check of up to 16 tokens), a poor one goes back to
        # copy_k (an edited file copies long stretches; elsewhere matches end soon and a long check costs more)
        copy_long = min(15, getattr(self.eng, "max_check", 8) - 1)
        copy_cur = copy_k
        min_match = int(getattr(self.args, "spec_min_match", 8))
        drafter = PromptLookupDrafter(toks, min_match=min_match) if spec_copy else None
        ext = self.ngram if spec_copy else None  # persistent n-gram cache (same n-grams, across requests)
        ngram_steps = ngram_drafted = ngram_accepted = 0
        spec_steps = spec_drafted = spec_accepted = 0
        last_gone_check = 0
        n_gen, finish = 0, "length"
        gen = []
        next_tok = sample(self.eng.logits, temp, top_p, top_k, rng)
        # sampling on the GPU (temperature only): only token ids cross to the host
        gpu = temp > 0 and not (0 < top_p < 1) and top_k <= 0 and getattr(self.eng, "gpu_sample", False) and not spec_dspark
        _prof = {"copy": 0.0, "mtp": 0.0, "verify": 0.0, "commit": 0.0}
        while n_gen < max_new:
            t = next_tok
            n_gen += 1
            gen.append(t)
            if t == stop_id or t == eos_id:
                finish = "stop"
                break
            parser.feed(t)
            for kind, val in parser.take():
                emit(kind, val)
            if pos + 1 >= self.eng.n_ctx or n_gen >= max_new:
                break
            if gone is not None and n_gen - last_gone_check >= 16:
                last_gone_check = n_gen
                if gone():
                    finish = "cancelled"
                    break
            draft = []
            draft_q = None
            draft_conf = None
            copy_draft = False
            ngram_ctx = None
            _p0 = time.perf_counter()
            if drafter is not None:
                drafter.append(t)
                max_draft = min(copy_cur, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                draft = drafter.propose(max_draft)
                copy_draft = bool(draft)
            if not draft and ext is not None:
                max_draft = min(copy_cur, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                draft, ngram_ctx = ext.propose(drafter.seq, max_draft)
            _p1 = time.perf_counter()
            _prof["copy"] += _p1 - _p0
            if not draft and spec_mtp:
                max_draft = min(mtp_k, getattr(self.eng, "max_check", 4) - 1, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                if max_draft >= 1:
                    if conf_enabled:
                        draft, margin = self.eng.mtp_draft_conf(t, pos, max_draft)
                        if draft:
                            mtp_conf_total += 1
                            if conf_thr > 0 and margin < conf_thr:
                                mtp_conf_gated += 1
                                if conf_dbg:
                                    print(f"mtpconf margin={margin:.3f} drafted={len(draft)} accepted=- gated", flush=True)
                                draft = []
                            else:
                                draft_conf = margin
                    else:
                        draft = self.eng.mtp_draft(t, pos, max_draft)
                _prof["mtp"] += time.perf_counter() - _p1
            elif not draft and spec_dflash2:
                max_draft = min(7, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                if max_draft >= 1:
                    draft = self.eng.dflash2_draft(t, pos, max_draft)
            elif not draft and spec_dspark:
                max_draft = min(draft_k, 7, self.eng.n_ctx - pos - 2, max_new - n_gen - 1)
                if max_draft >= 1:
                    if temp <= 0:
                        draft = self.eng.dspark_draft_greedy(t, pos, max_draft)
                    else:
                        self.eng.dspark_backbone(t, pos, max_draft)
                        draft_q = []
                        prev = t
                        for s_i in range(max_draft):
                            dlogits = self.eng.dspark_markov_step(s_i, prev)
                            idx_q, q_p = filtered_probs(dlogits, temp, top_p, top_k)
                            prev = int(rng.choice(idx_q, p=q_p))
                            draft.append(prev)
                            draft_q.append((idx_q, q_p))
            if not draft:
                if temp <= 0:
                    next_tok = self.eng.step_argmax(t, pos)
                elif gpu:
                    next_tok = self.eng.step_sample(t, pos, temp, int(rng.integers(1 << 63)))
                else:
                    self.eng.step(t, pos)
                    next_tok = sample(self.eng.logits, temp, top_p, top_k, rng)
                self.eng.drafter_inject(1, pos)
                self.eng.tokens.append(t)
                pos += 1
            else:
                batch = [t] + draft
                if temp <= 0:
                    _p2 = time.perf_counter()
                    pred = self.eng.verify_argmax(batch, pos)
                    _prof["verify"] += time.perf_counter() - _p2
                    a, next_tok = verify_accept_greedy(draft, pred)
                elif gpu:
                    a, next_tok = self.eng.verify_sample(batch, pos, temp, int(rng.integers(1 << 63)))
                else:
                    vlogits = self.eng.verify(batch, pos)
                    if spec_dspark:
                        a, next_tok = verify_accept_spec_probabilistic(draft, draft_q, vlogits, temp, top_p, top_k, rng)
                    else:
                        a, next_tok = verify_accept_probabilistic(draft, vlogits, temp, top_p, top_k, rng)
                if conf_dbg and draft_conf is not None:
                    print(f"mtpconf margin={draft_conf:.3f} drafted={len(draft)} accepted={a}", flush=True)
                spec_steps += 1
                spec_drafted += len(draft)
                spec_accepted += a
                if ngram_ctx is not None:
                    ngram_steps += 1
                    ngram_drafted += len(draft)
                    ngram_accepted += a
                    ext.note(ngram_ctx, a, len(draft))
                if copy_draft:
                    copy_cur = copy_long if a == len(draft) else copy_k if 2 * a < len(draft) else copy_cur
                stop_i = next((i for i, dt in enumerate(draft[:a]) if dt == stop_id or dt == eos_id), None)
                if stop_i is not None:
                    self.eng.commit(stop_i + 1)
                    self.eng.drafter_inject(stop_i + 1, pos)
                    self.eng.tokens.extend(batch[:stop_i + 1])
                    pos += stop_i + 1
                    for dt in draft[:stop_i]:
                        n_gen += 1
                        gen.append(dt)
                        if drafter is not None:
                            drafter.append(dt)
                        parser.feed(dt)
                        for kind, val in parser.take():
                            emit(kind, val)
                    n_gen += 1
                    gen.append(draft[stop_i])
                    finish = "stop"
                    break
                _p3 = time.perf_counter()
                self.eng.commit(a + 1)
                self.eng.drafter_inject(a + 1, pos)
                _prof["commit"] += time.perf_counter() - _p3
                self.eng.tokens.extend(batch[:a + 1])
                pos += a + 1
                for dt in draft[:a]:
                    n_gen += 1
                    gen.append(dt)
                    if drafter is not None:
                        drafter.append(dt)
                    parser.feed(dt)
                    for kind, val in parser.take():
                        emit(kind, val)
        t2 = time.time()
        if ext is not None:
            added = ext.index(drafter.seq, len(toks))
            self._ngram_req += 1
            if self._ngram_req % self._ngram_save_every == 0:
                ext.save()
            if os.environ.get("ARCANGEL_NGRAM_DEBUG"):
                print(f"n-gram cache: +{added} entries ({len(ext.map)} total), "
                      f"{ngram_accepted}/{ngram_drafted} drafted tokens kept in {ngram_steps} checks", flush=True)
        if os.environ.get("ARCANGEL_PROF"):  # developer aid: where the generation time went
            print("gen profile (s): " + ", ".join(f"{k} {v:.2f}" for k, v in _prof.items()) + f", total {t2 - t1:.2f}", flush=True)
        if os.environ.get("ARCANGEL_TRACE"):  # developer aid: the token ids of every request, one JSON line each
            with open(os.environ["ARCANGEL_TRACE"], "a") as f:
                f.write(json.dumps({"prompt": toks, "gen": gen, "temp": temp}) + "\n")
        if parser.mode in ("think", "text"):
            parser._flush(final=True)
            for kind, val in parser.take():
                emit(kind, val)
        if parser.tool_calls and finish == "stop":
            finish = "tool_calls"
        timing = {"prompt_tokens": len(toks), "prompt_processed": processed, "prompt_s": round(t1 - t0, 3),
                  "completion_tokens": n_gen, "gen_s": round(t2 - t1, 3),
                  "gen_tok_s": round(n_gen / max(t2 - t1, 1e-9), 2)}
        if spec_copy or spec_dspark or spec_dflash2 or spec_mtp:
            timing["spec_steps"] = spec_steps
            timing["spec_drafted"] = spec_drafted
            timing["spec_accepted"] = spec_accepted
            if conf_thr > 0 or conf_dbg:
                timing["spec_gated"] = mtp_conf_gated
        if ext is not None:
            timing["ngram_steps"] = ngram_steps
            timing["ngram_drafted"] = ngram_drafted
            timing["ngram_accepted"] = ngram_accepted
        spec_note = ""
        if spec_steps:
            spec_note = f", {spec_accepted} of {spec_drafted} drafted tokens kept in {spec_steps} checks"
        if conf_thr > 0 or conf_dbg:
            print(f"mtp conf gate: threshold {conf_thr}, gated {mtp_conf_gated} of {mtp_conf_total} MTP drafts "
                  f"({mtp_conf_total - mtp_conf_gated} checked)", flush=True)
        print(f"request: prompt {len(toks)} ({processed} new, {t1 - t0:.2f} s), generated {n_gen} "
              f"at {timing['gen_tok_s']} tok/s{spec_note}, finish {finish}", flush=True)
        st = self.stats
        st["requests"] += 1
        st["prompt_tokens"] += len(toks)
        st["completion_tokens"] += n_gen
        st["gen_s"] += t2 - t1
        st["last"] = dict(timing, finish=finish)
        st["last_at"] = int(t2)
        return {"finish": finish, "tool_calls": parser.tool_calls, "timing": timing}


def make_handler(server):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *a):
            pass

        def gone(self):
            """The client closed the connection (readable with no data = EOF)."""
            try:
                r, _, _ = select.select([self.connection], [], [], 0)
                return bool(r) and self.connection.recv(1, socket.MSG_PEEK) == b""
            except OSError:
                return True

        def _json(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                return self._json(200, {"status": "ok", "version": server.version})
            if self.path.rstrip("/") == "/v1/models":
                return self._json(200, {"object": "list", "data": [server.model_info]})
            if self.path.rstrip("/") == "/stats":
                st = dict(server.stats)
                st["gen_tok_s"] = round(st["completion_tokens"] / st["gen_s"], 2) if st["gen_s"] > 0 else None
                st["gen_s"] = round(st["gen_s"], 3)
                st.update(busy=server.lock.locked(), n_ctx=server.eng.n_ctx, ctx_used=len(server.eng.tokens),
                          kv_bits=server.args.kv_bits, name=server.args.name, version=server.version)
                return self._json(200, st)
            self._json(404, {"error": {"message": "not found"}})

        def do_POST(self):
            path = self.path.rstrip("/")
            if path not in ("/v1/chat/completions", "/tokenize", "/v1/tokenize"):
                return self._json(404, {"error": {"message": "not found"}})
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except json.JSONDecodeError as e:
                return self._json(400, {"error": {"message": f"bad JSON: {e}"}})
            if path != "/v1/chat/completions":
                # plain text to token ids with the model's tokenizer (no chat template), for clients that count
                # tokens themselves: {"prompt": text} or {"content": text} -> {"tokens": [...], "count": n}
                text = body.get("prompt", body.get("content", ""))
                if not isinstance(text, str):
                    return self._json(400, {"error": {"message": "prompt must be a string"}})
                ids = server.tok.encode(text, add_special_tokens=False).ids
                return self._json(200, {"tokens": ids, "count": len(ids)})
            cid = "chatcmpl-" + uuid.uuid4().hex[:24]
            created = int(time.time())
            stream = bool(body.get("stream"))
            with server.lock:
                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Transfer-Encoding", "chunked")
                    self.end_headers()
                    n_tools = [0]

                    def send(obj):
                        data = ("data: " + (obj if isinstance(obj, str) else json.dumps(obj)) + "\n\n").encode()
                        self.wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
                        self.wfile.flush()

                    def chunk(delta, finish=None, usage=None):
                        c = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": server.args.name,
                             "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
                        if usage is not None:
                            c["usage"] = usage
                        send(c)

                    def emit(kind, val):
                        if kind == "content":
                            chunk({"content": val})
                        elif kind == "reasoning":
                            chunk({"reasoning_content": val})
                        elif kind == "tool":
                            chunk({"tool_calls": [{"index": n_tools[0], **val}]})
                            n_tools[0] += 1

                    try:
                        chunk({"role": "assistant", "content": ""})
                        res = server.generate(body, emit, self.gone)
                        if res["finish"] == "cancelled":
                            print("client went away: generation stopped", flush=True)
                            return
                        t = res["timing"]
                        usage = {"prompt_tokens": t["prompt_tokens"], "completion_tokens": t["completion_tokens"],
                                 "total_tokens": t["prompt_tokens"] + t["completion_tokens"]}
                        chunk({}, res["finish"], usage if (body.get("stream_options") or {}).get("include_usage") else None)
                        send("[DONE]")
                        self.wfile.write(b"0\r\n\r\n")
                    except (BrokenPipeError, ConnectionResetError):
                        print("client went away", flush=True)
                    except Exception as e:  # report inside the stream
                        print(f"error: {e}", flush=True)
                        try:
                            send({"error": {"message": str(e)}})
                            self.wfile.write(b"0\r\n\r\n")
                        except Exception:
                            pass
                    return
                parts = {"content": [], "reasoning": []}

                def emit(kind, val):
                    if kind in parts:
                        parts[kind].append(val)

                try:
                    res = server.generate(body, emit, self.gone)
                    if res["finish"] == "cancelled":
                        print("client went away: generation stopped", flush=True)
                        return
                except Exception as e:
                    return self._json(500, {"error": {"message": str(e)}})
                msg = {"role": "assistant", "content": "".join(parts["content"]) or None}
                if parts["reasoning"]:
                    msg["reasoning_content"] = "".join(parts["reasoning"])
                if res["tool_calls"]:
                    msg["tool_calls"] = res["tool_calls"]
                t = res["timing"]
                self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": server.args.name,
                                 "choices": [{"index": 0, "message": msg, "finish_reason": res["finish"]}],
                                 "usage": {"prompt_tokens": t["prompt_tokens"], "completion_tokens": t["completion_tokens"],
                                           "total_tokens": t["prompt_tokens"] + t["completion_tokens"]},
                                 "timings": t})

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lib", default=None, help="libinkling.so (default: ../build/libinkling.so)")
    ap.add_argument("--assets", default=None, help="directory with tokenizer.json and chat_template.jinja (default: next to this file)")
    ap.add_argument("--n-ctx", type=int, default=32768)
    ap.add_argument("--chunk", type=int, default=0, help="prompt chunk size (0: the largest of 1024/512/256/128 that fits the free VRAM)")
    ap.add_argument("--kv-bits", type=int, default=8, choices=(8, 4), help="K/V cache precision")
    ap.add_argument("--stash-ram-gb", type=float, default=None,
                    help="host RAM for stashed conversations (default: a quarter of the machine's RAM)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8082)
    ap.add_argument("--name", default="inkling-2-mini")
    ap.add_argument("--reasoning-effort", default="low")
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--max-tokens", type=int, default=32768)
    # speculative decoding defaults from the environment (ARCANGEL_SPEC: copy or a DSpark GGUF; ARCANGEL_DFLASH2: the
    # drafter's folder or off), so a container's env file can set them; run.sh passes them as flags
    env_spec = os.environ.get("ARCANGEL_SPEC", "")
    env_d2 = os.environ.get("ARCANGEL_DFLASH2", "")
    env_d2 = None if env_d2.lower() in ("", "off", "none", "0", "no", "false") else env_d2
    ap.add_argument("--spec-copy", action="store_true", default=env_spec == "copy",
                    help="enable prompt-lookup copy-drafting speculative decoding (default: ARCANGEL_SPEC=copy)")
    ap.add_argument("--spec-dspark", default=env_spec if env_spec.endswith(".gguf") else None,
                    help="path to dspark-Inkling-2-Mini GGUF for native speculative decoding")
    ap.add_argument("--spec-dflash2", default=env_d2,
                    help="folder with the DFlash2 drafter (config.json + model.safetensors of incoai/Inkling-2-Mini-DFlash2); "
                         "combines with --spec-copy (copy matches first); default: ARCANGEL_DFLASH2")
    ap.add_argument("--no-spec-dflash2", action="store_true", help="do not use the DFlash2 drafter (overrides --spec-dflash2)")
    ap.add_argument("--spec-draft-k", type=int, default=int(os.environ.get("ARCANGEL_SPEC_K", "3")), choices=range(1, 8), help="max draft tokens per speculative step (1..7)")
    ap.add_argument("--spec-min-match", type=int, default=int(os.environ.get("ARCANGEL_SPEC_MIN_MATCH", "8")), help="minimum suffix match length for copy drafting")
    ap.add_argument("--ngram-cache", default=os.environ.get("ARCANGEL_NGRAM_CACHE") or None,
                    help="persistent n-gram cache for copy drafting (empty: off). A directory keeps one "
                         "file per loaded model; a plain file keeps one shared cache; ARCANGEL_NGRAM_CACHE")
    ap.add_argument("--ngram-max-entries", type=int,
                    default=int(os.environ.get("ARCANGEL_NGRAM_MAX_ENTRIES", "200000")),
                    help="cap on cached n-grams (FIFO eviction); ARCANGEL_NGRAM_MAX_ENTRIES")
    ap.add_argument("--ngram-min-conf", type=float,
                    default=float(os.environ.get("ARCANGEL_NGRAM_MIN_CONF", "0.4")),
                    help="stop proposing an entry after 2 tries below this kept/tries ratio; ARCANGEL_NGRAM_MIN_CONF")
    args = ap.parse_args()
    server = Server(args)
    class Quiet(ThreadingHTTPServer):
        def handle_error(self, request, client_address):
            if isinstance(sys.exc_info()[1], (ConnectionResetError, BrokenPipeError)):
                return  # a client hung up mid-request: nothing to report
            super().handle_error(request, client_address)

    httpd = Quiet((args.host, args.port), make_handler(server))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))  # systemd stop: atexit saves the n-gram cache
    print(f"listening on http://{args.host}:{args.port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
