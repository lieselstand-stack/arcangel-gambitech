#!/usr/bin/env python3
"""Unit test for ExternalNGramCache (no GPU, no model needed).

    source/server/.venv/bin/python tests/test_ngram_cache.py
"""
import importlib.util
import sys
import tempfile
from pathlib import Path

SRV = Path(__file__).resolve().parent.parent / "server" / "inkling_server.py"
spec = importlib.util.spec_from_file_location("inkling_server", SRV)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ngram-test-"))
    path = tmp / "cache.bin"
    seq = list(range(1000, 1040))          # 40 tokens distintos

    # index + propose (16-gram e 8-gram)
    c = m.ExternalNGramCache(path, "model-A")
    assert c.n_grams == (16, 8), c.n_grams
    added = c.index(seq, 0)
    assert added > 0, added
    draft, key = c.propose(seq[:20], 7)
    assert draft == seq[20:27], (draft, seq[20:27])
    assert key is not None

    # sem match -> vazio
    assert c.propose([1, 2, 3], 7) == ([], None)
    assert c.propose(seq[:20], 0) == ([], None)

    # confianca: depois de 2 tentativas ruins a entrada deixa de ser proposta
    c.note(key, 0, 7)
    c.note(key, 0, 7)
    assert c.propose(seq[:20], 7) == ([], None), "entrada 0/14 deveria estar bloqueada"

    # persistencia + fingerprint do modelo
    c.dirty = True
    c.save()
    assert path.exists()
    c2 = m.ExternalNGramCache(path, "model-A")
    assert len(c2.map) == len(c.map)
    d2, _ = c2.propose(seq[:20], 7)
    assert d2 == [], "a entrada bloqueada continua bloqueada apos recarregar"
    c3 = m.ExternalNGramCache(path, "model-B")   # outro modelo: ignora o arquivo
    assert len(c3.map) == 0

    # cache corrompido nao derruba o servidor
    path.write_bytes(b"not a pickle")
    c4 = m.ExternalNGramCache(path, "model-A")
    assert len(c4.map) == 0

    # limite de entradas (eviccao FIFO) e start
    c5 = m.ExternalNGramCache(tmp / "small.bin", "model-A", max_entries=50)
    c5.index(seq, 0)
    assert len(c5.map) <= 50, len(c5.map)

    print("OK: index/propose/note/confianca/persistencia/fingerprint/eviccao")
    print(f"   entradas: {len(c.map)}  n_grams: {c.n_grams}  arquivo: {path}")


if __name__ == "__main__":
    main()
