#!/usr/bin/env python3
"""Journal (append-only) tests for ExternalNGramCache: replay, truncation, CRC, fingerprint,
crash-after-compaction, disabled journal and burst compaction. No GPU/model needed.

    source/server/.venv/bin/python tests/test_ngram_journal.py
"""
import importlib.util
import shutil
import struct
import tempfile
import zlib
from pathlib import Path

SRV = Path(__file__).resolve().parent.parent / "server" / "inkling_server.py"
spec = importlib.util.spec_from_file_location("inkling_server", SRV)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)

HDR = m.ExternalNGramCache.JOURNAL_HEADER.size


def records(path):
    """Parse a journal into raw record frames (payload, crc) using the file's own length prefixes."""
    data = Path(path).read_bytes()
    assert len(data) >= HDR
    out, pos = [], HDR
    while pos + 8 <= len(data):
        ln, = struct.unpack_from("<I", data, pos)
        payload = data[pos + 4:pos + 4 + ln]
        crc, = struct.unpack_from("<I", data, pos + 4 + ln)
        out.append((payload, crc, pos))
        pos += 8 + ln
    return out


def decode(payload):
    seq, h, klen = struct.unpack_from("<QQH", payload, 0)
    return seq, h


def main():
    tmp = Path(tempfile.mkdtemp(prefix="ngram-journal-"))
    path = tmp / "cache.bin"
    jrnl = Path(str(path) + ".journal")
    A, B = [list(range(1000 + 100 * i, 1060 + 100 * i)) for i in range(2)]

    # 1) append/replay: seed a snapshot, then append only what changed
    c = m.ExternalNGramCache(path, "model-A")
    assert c.index(A, 0) > 0
    c.save()                                   # no snapshot source yet -> full snapshot
    assert path.exists() and jrnl.exists() and jrnl.stat().st_size == HDR
    snap_size = path.stat().st_size
    c.index(B, 0)
    c.save()                                   # journal append, snapshot untouched
    assert path.stat().st_size == snap_size, "append must not rewrite the snapshot"
    assert jrnl.stat().st_size > HDR
    c2 = m.ExternalNGramCache(path, "model-A")
    assert len(c2.map) == len(c.map), (len(c2.map), len(c.map))
    d, k = c2.propose(B[:20], 5)
    assert d == B[20:25] and k is not None, (d, B[20:25])

    # 2) close() folds the journal back into a single snapshot
    c.close()
    assert jrnl.stat().st_size == HDR, "close must leave a header-only journal"
    c3 = m.ExternalNGramCache(path, "model-A")
    assert len(c3.map) == len(c.map)

    # 3) truncated journal: the records before the cut survive, the partial one is dropped
    p3 = tmp / "trunc.bin"
    j3 = Path(str(p3) + ".journal")
    c3 = m.ExternalNGramCache(p3, "model-A")
    c3.index(A, 0)
    c3.save()                                  # snapshot holds A only
    snap_keys = set(c3.map)
    c3.index(B, 0)
    c3.save()                                  # journal holds the new B keys
    full = j3.read_bytes()
    recs = records(j3)
    assert len(recs) >= 3, len(recs)
    last = decode(recs[-1][0])[1]
    cut = recs[-1][2] + 7                      # inside the last record
    j3.write_bytes(full[:cut])
    t = m.ExternalNGramCache(p3, "model-A")
    assert set(t.map) == snap_keys | {decode(p)[1] for p, _, _ in recs[:-1]}
    assert last not in t.map, "the partial record must not be applied"
    j3.write_bytes(full)

    # 4) CRC mismatch: stop at the corrupted record, keep the ones before it
    recs = records(j3)
    mid = len(recs) // 2
    victim = recs[mid]
    pos = victim[2]
    bad = bytearray(full)
    bad[pos + 4 + 3] ^= 0xFF                   # flip a payload byte, keep the length valid
    j3.write_bytes(bytes(bad))
    x = m.ExternalNGramCache(p3, "model-A")
    assert set(x.map) == snap_keys | {decode(p)[1] for p, _, _ in recs[:mid]}
    assert decode(victim[0])[1] not in x.map, "the corrupt record must be rejected"
    j3.write_bytes(full)

    # 5) journal from another model is discarded, not replayed
    c4 = m.ExternalNGramCache(path, "model-B")
    assert len(c4.map) == 0
    assert not jrnl.exists(), "foreign journal must be removed"

    # 6) crash between the snapshot rename and the journal reset: stale records are skipped by seq
    c5 = m.ExternalNGramCache(path, "model-A")
    seed = c5.index(A, 0)
    c5.save()                                  # snapshot (seq stays 0)
    c5.index(B, 0)
    c5.save()                                  # append records seq 1..N
    stale = jrnl.read_bytes()
    assert len(records(jrnl)) > 0
    c5.compact()                               # snapshot now covers seq N, journal header-only
    assert jrnl.stat().st_size == HDR
    jrnl.write_bytes(stale)                    # simulate a crash before the reset hit the disk
    c6 = m.ExternalNGramCache(path, "model-A")
    assert c6._seq == c5._seq, (c6._seq, c5._seq)
    assert set(c6.map) == set(c5.map), "stale journal must not change the compacted snapshot"
    d, _ = c6.propose(B[:20], 5)
    assert d == B[20:25]

    # 7) journal disabled: every save is a full atomic snapshot, no .journal file
    p7 = tmp / "off.bin"
    o = m.ExternalNGramCache(p7, "model-A", journal=False)
    o.index(A, 0)
    o.save()
    assert p7.exists() and not Path(str(p7) + ".journal").exists()
    o.index(B, 0)
    o.save()
    o7 = m.ExternalNGramCache(p7, "model-A", journal=False)
    assert len(o7.map) == len(o.map) > 0

    # 8) a burst too big for the journal compacts instead of appending
    p8 = tmp / "burst.bin"
    b = m.ExternalNGramCache(p8, "model-A", journal=True, journal_max_bytes=1024)
    b.index(A, 0)
    b.save()                                   # snapshot
    for chunk in (B, [x + 5000 for x in A], [x + 9000 for x in B]):
        b.index(chunk, 0)
    b.save()                                   # len(dirty)*160 >= 1024 -> snapshot
    assert Path(str(p8) + ".journal").stat().st_size == HDR
    b2 = m.ExternalNGramCache(p8, "model-A", journal_max_bytes=1024)
    assert len(b2.map) == len(b.map)

    # 9) replay respects max_entries (FIFO eviction while applying records)
    p9 = tmp / "limit.bin"
    w = m.ExternalNGramCache(p9, "model-A", max_entries=100000)
    w.index(A, 0)
    w.save()
    w.index(B, 0)
    w.save()                                   # journal has many records
    r = m.ExternalNGramCache(p9, "model-A", max_entries=5)
    assert len(r.map) <= 5, len(r.map)

    print("OK: journal append/replay/truncamento/CRC/fingerprint/crash-compactacao/"
          "desligado/burst/max_entries")
    print(f"   tmp: {tmp}")
    shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
