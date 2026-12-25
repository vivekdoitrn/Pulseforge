"""File-integrity manifest. `create` hashes every file that exists now (the PROTECTED set: AI4I data, src, models, configs, Stage 3-5 results,
existing tests, dashboard, outputs). `verify` re-hashes them and reports anything changed or missing. New Stage 6 files are never in the protected set.
Usage: python -m stage6.integrity create NAME | verify NAME"""
import hashlib, json, re, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent; OUT = ROOT / "stage6" / "results" / "integrity"
SKIP_DIRS = {"__pycache__", ".pytest_cache"}; SKIP_PREFIX = ("stage6/",)
# Final polish: the user-approved LOCAL git checkpoint legitimately changes these .git bookkeeping files. They are reported separately as
# "expected_git_changes"; any other change (including any other .git file such as config or hooks) is still unauthorized. Manifests are never edited.
GIT_BOOKKEEPING = re.compile(r"^\.git/(index|COMMIT_EDITMSG|ORIG_HEAD|packed-refs|info/exclude|logs/HEAD|logs/refs/.*|refs/heads/.*|refs/tags/.*|objects/.*)$")

def _files():
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT).as_posix()
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS) and not rel.startswith(SKIP_PREFIX) and not rel.endswith(".pyc"):
            yield rel, p

def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def create(name):
    m = {rel: sha(p) for rel, p in _files()}; OUT.mkdir(parents=True, exist_ok=True); (OUT / f"manifest_{name}.json").write_text(json.dumps(m, indent=0, sort_keys=True))
    print(f"manifest_{name}.json: {len(m)} protected files")

# The clean runnable ZIP omits bulky or rebuildable files (git history, Stage 4/5 caches, NASA raw data). It carries a marker file; only then are those
# paths reported as "excluded_in_clean_copy" instead of missing. Any other missing file is still unauthorized. The full project and the archival backup have no marker.
CLEAN_MARKER = "stage6/results/integrity/CLEAN_COPY.txt"
CLEAN_EXCLUDED = re.compile(r"^(\.git/|stage4/cache/|stage5/cache/|stage6/data/nasa_milling/raw/|stage6/data/nasa_milling/mill\.zip$)")

def split_missing(missing):
    if not (ROOT / CLEAN_MARKER).exists(): return [], missing
    ex = [r for r in missing if CLEAN_EXCLUDED.match(r)]; return ex, [r for r in missing if r not in ex]

def verify(name):
    m = json.loads((OUT / f"manifest_{name}.json").read_text()); now = dict(_files()); changed = [r for r in m if r in now and sha(now[r]) != m[r]]; missing = [r for r in m if r not in now]
    added = [r for r in now if r not in m]
    git = [r for r in changed if GIT_BOOKKEEPING.match(r)]; changed = [r for r in changed if r not in git]
    af = OUT / "approved_changes.json"; appr = json.loads(af.read_text()) if af.exists() else {}          # edits approved by the user, valid only while the hash matches
    approved = [r for r in changed if r in appr and sha(now[r]) == appr[r]["sha256"]]; changed = [r for r in changed if r not in approved]
    excluded, missing = split_missing(missing)
    rep = {"manifest": name, "approved_changes": approved, "excluded_in_clean_copy": len(excluded), "protected_files": len(m), "changed": changed, "missing": missing, "expected_git_changes": git, "new_files_outside_stage6": added}
    (OUT / f"verify_{name}.json").write_text(json.dumps(rep, indent=1)); print(json.dumps({k: (v if not isinstance(v, list) else (len(v), v[:8])) for k, v in rep.items()}))
    return not changed and not missing

if __name__ == "__main__":
    {"create": create, "verify": lambda n: sys.exit(0 if verify(n) else 1)}[sys.argv[1]](sys.argv[2])
