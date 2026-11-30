"""
External `bench` tool hooks used during compression: token counts for vocabulary
pruning (`bench count`), and activation statistics for AWQ (`bench calib`).
`bench` is provided by nham (https://github.com/ygaraty/nham) and resolved via
--bench, $KYSE_BENCH, ./bench, or PATH. Results are cached in a .kyse directory
next to the source model so a second compression reuses them.
"""
import hashlib, os, shutil, subprocess
from pathlib import Path

NHAM_URL = "https://github.com/ygaraty/nham"


class KyseError(Exception):
    """An error with a message for the user; the CLI prints it without a traceback."""


def _is_exec(path):
    return bool(path) and Path(path).is_file() and os.access(path, os.X_OK)


def find_bench(explicit=None):
    """Locate the external `bench` binary: --bench, $KYSE_BENCH, ./bench, or PATH."""
    if explicit:
        if _is_exec(explicit):
            return str(Path(explicit).resolve())
        raise KyseError("no executable bench at %s" % explicit)

    for c in (os.environ.get("KYSE_BENCH"), "bench", shutil.which("bench")):
        if _is_exec(c):
            return str(Path(c).resolve())

    raise KyseError(
        "this step needs the `bench` tool from nham (%s); pass --bench, set $KYSE_BENCH, "
        "or put `bench` on PATH (or skip with --counts / --calib / --keep-vocab / --no-awq)" % NHAM_URL
    )


def _fingerprint(*parts):
    """A short key from strings and files (path, size and modification time; not the contents)."""
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, Path):
            st = p.stat()
            p = "%s:%d:%d" % (p.resolve(), st.st_size, st.st_mtime_ns)
        h.update(str(p).encode() + b"\0")
    return h.hexdigest()[:12]


def _cache(model):
    return Path(model).parent / ".kyse"


def cached_counts(model, tokenizer, corpus):
    """Path of the token counts for this tokenizer and corpus, and whether they exist already."""
    key = _fingerprint("counts", Path(tokenizer), *map(Path, corpus))
    path = _cache(model) / ("counts-%s.txt" % key)
    return path, path.exists()


def cached_calib(model, text, chunks, chunk_bytes):
    key = _fingerprint("calib", Path(model), Path(text), chunks, chunk_bytes)
    path = _cache(model) / ("calib-%s.bin" % key)
    return path, path.exists()


def count_tokens(bench, tokenizer, corpus, out):
    """`bench count`: writes "id count" lines to out."""
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out) + ".partial")
    with open(tmp, "w") as f:
        try:
            subprocess.run([bench, "count", str(tokenizer)] + [str(c) for c in corpus], stdout=f, check=True)
        except subprocess.CalledProcessError as e:
            raise KyseError("`bench count` failed (exit %d)" % e.returncode) from None
    tmp.replace(out)


def calibrate(bench, model, tokenizer, text, out, chunks=32, chunk_bytes=1024):
    """`bench calib`: the mean |x| of every input channel of every layer matrix."""
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(out) + ".partial")
    try:
        subprocess.run([bench, "calib", str(model), str(text), str(tmp), "-k", str(chunks), "-l", str(chunk_bytes),
                        "-z", str(tokenizer)], stdout=subprocess.DEVNULL, check=True)
    except subprocess.CalledProcessError as e:
        tmp.unlink(missing_ok=True)
        raise KyseError("`bench calib` failed (exit %d)" % e.returncode) from None
    tmp.replace(out)

