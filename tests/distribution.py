"""Validate a pristine distribution (root + delta) without reading paper answers."""
import csv, hashlib
from pathlib import Path

root = Path(__file__).resolve().parents[1]

def check(v, msg):
    if not v:
        raise SystemExit(msg)

def verify_tree(base: Path, prefix: str = ""):
    files = {}
    for s in (base / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        h, fn = s.split("  ", 1)
        p = base / fn
        check(p.is_file() and not p.is_symlink() and base in p.resolve().parents, prefix + fn)
        check(hashlib.sha256(p.read_bytes()).hexdigest() == h, "file mismatch: " + prefix + fn)
        files[fn] = h
    with (base / "FILE_LICENSES.csv").open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    check(len(rows) == len(files) + 1, "incorrect scope count in " + (prefix or "root"))
    check({x["path"] for x in rows} == set(files) | {"SHA256SUMS"}, "license/file mismatch in " + (prefix or "root"))
    for row in rows:
        p = row["path"]
        terms = row["terms"]
        check("REVIEW-ONLY" not in terms and "HOLD" not in terms, "uncleared license: " + prefix + p)
        if (
            p.startswith(("data/", "expected/", "delta/data/", "delta/expected/"))
            or p in {"configs/vision.json", "claims.csv", "assets/overview.png"}
        ):
            check(terms == "CC-BY-4.0", prefix + p)
        elif p.startswith("LICENSE") or p == "delta/LICENSE":
            check(terms == "License notice", prefix + p)
        else:
            check(terms == "MIT", prefix + p)
    return len(rows)

n_root = verify_tree(root, "")
n_delta = verify_tree(root / "delta", "delta/")
print("PASS: checksums and cleared file terms for", n_root, "root entries (including", n_delta, "delta entries)")
