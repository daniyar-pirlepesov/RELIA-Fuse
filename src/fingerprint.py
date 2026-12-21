"""Fingerprints for cached outputs: a cached file is reused only if the code and the inputs that made it are unchanged.

fingerprint(sources, inputs, **params) -> dict with the SHA-256 of every source file, of every input file and the
parameters. check(path, fp) returns True only if the fingerprint stored next to the outputs is identical, and
raises otherwise (set FORCE_REBUILD=1 to rebuild instead); write(path, fp) certifies outputs once they are complete.
A valid-mask check alone cannot tell two arrays with the same support but different values apart, so caches are
tied to hashes, not to shapes or masks.
"""
import os, json, hashlib

_SRC = os.path.dirname(os.path.abspath(__file__))
_memo = {}


def sha256_file(path, chunk=1 << 22):
    path = os.path.abspath(path)
    st = os.stat(path)
    key = (path, st.st_size, st.st_mtime_ns)
    if key not in _memo:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(chunk), b""):
                h.update(b)
        _memo[key] = h.hexdigest()
    return _memo[key]


def _input_keys(inputs):
    """Keys for input files: each path relative to the deepest folder that contains all inputs, with forward slashes,
    so that C01_0725/hf.npy and C10_0725/hf.npy stay separate and a cache stays valid when the data folder is moved.
    Inputs on different Windows drives have no common folder; their absolute paths are used instead."""
    absp = [os.path.abspath(p) for p in inputs]
    try:
        root = os.path.commonpath([os.path.dirname(p) for p in absp]) if absp else ""
        keys = [os.path.relpath(p, root).replace(os.sep, "/") for p in absp]
    except ValueError:
        keys = [p.replace(os.sep, "/") for p in absp]
    assert len(set(keys)) == len(keys), "the same input file is listed twice"
    return keys


def fingerprint(sources, inputs, **params):
    """Input keys are relative paths (see _input_keys); fingerprints written by the first release keyed inputs by file
    name only, so two inputs with the same name collapsed into one entry. Such old fingerprints no longer match and
    make check() stop: rebuild them in a new output folder (or with FORCE_REBUILD=1)."""
    inputs = list(inputs)
    return dict(sources={os.path.basename(s): sha256_file(os.path.join(_SRC, s)) for s in sources},
                inputs={k: sha256_file(p) for k, p in zip(_input_keys(inputs), inputs)},
                params={k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in params.items()})


def check(path, fp, outputs_exist=False):
    """True: the stored fingerprint equals fp, so the cached outputs may be reused. False: the caller must build them
    (no outputs yet, or FORCE_REBUILD=1; a stale fingerprint is then removed so that an interrupted rebuild is never
    certified) and call write() when every output is complete. Raises RuntimeError on a mismatch, and when outputs
    exist without a fingerprint (unknown provenance)."""
    force = os.environ.get("FORCE_REBUILD") == "1"
    if force:
        if os.path.exists(path):
            os.remove(path)
        return False
    if not os.path.exists(path):
        if outputs_exist:
            raise RuntimeError(f"outputs next to {path} have no fingerprint, so their code and inputs are unknown. "
                               "Move them away, or set FORCE_REBUILD=1 to rebuild them.")
        return False
    old = json.load(open(path))
    if old == fp:
        return True
    diff = [f"{sec}.{k}" for sec in fp for k in set(fp[sec]) | set(old.get(sec, {})) if fp[sec].get(k) != old.get(sec, {}).get(k)]
    raise RuntimeError(f"{path}: cached outputs were made from different code or inputs ({', '.join(sorted(diff))}). "
                       "Use a new output folder, or set FORCE_REBUILD=1 to rebuild them.")


def write(path, fp):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(fp, open(path, "w"), indent=1, sort_keys=True)
