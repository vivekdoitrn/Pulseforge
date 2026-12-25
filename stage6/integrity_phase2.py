"""Phase 2 integrity records. Unlike stage6.integrity (which protects the original project), this manifest protects EVERYTHING that existed
before Phase 2 started: the original project AND all Phase 1 code, caches, results, figures and reports. Excluded: __pycache__, the integrity
folder itself, and this file. Usage: python -m stage6.integrity_phase2 create NAME | verify NAME"""
import json, re, sys
from pathlib import Path
from stage6.integrity import ROOT, OUT, sha, GIT_BOOKKEEPING, split_missing
SKIP_DIRS = {"__pycache__", ".pytest_cache"}; SKIP_PREFIX = ("stage6/results/integrity/", "stage6/integrity_phase2.py")

def _files():
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT).as_posix()
        if p.is_file() and not (set(p.relative_to(ROOT).parts) & SKIP_DIRS) and not rel.startswith(SKIP_PREFIX) and not rel.endswith(".pyc"):
            yield rel, p

def create(name):
    m = {rel: sha(p) for rel, p in _files()}; OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"manifest_{name}.json").write_text(json.dumps(m, indent=0, sort_keys=True)); print(f"manifest_{name}.json: {len(m)} protected files")

# --- Approved differences (added in the final polish; the historical manifests themselves are never edited) -------------------------------
# 1. Git bookkeeping that the user-approved LOCAL git checkpoint changes. Only these .git paths may differ; any other .git change
#    (config, hooks, remotes) or any change outside .git is still reported as unauthorized.
# GIT_BOOKKEEPING is defined in stage6.integrity (single source of truth).
# 2. Explicitly approved project-file edits, recorded in approved_changes.json as {path: {"sha256": <hash of the approved content>, "reason": ...}}.
#    A file only counts as approved while its content still equals the recorded hash, so later edits are caught.
def _approved():
    f = OUT / "approved_changes.json"
    return json.loads(f.read_text()) if f.exists() else {}

def classify(name):
    """Compare the project with manifest `name` and split differences into expected git changes, approved edits, and unauthorized changes."""
    m = json.loads((OUT / f"manifest_{name}.json").read_text()); now = dict(_files()); appr = _approved()
    changed = [r for r in m if r in now and sha(now[r]) != m[r]]; missing = [r for r in m if r not in now]; added = sorted(r for r in now if r not in m)
    excluded, missing = split_missing(missing)
    git = [r for r in changed if GIT_BOOKKEEPING.match(r)]
    approved = [r for r in changed if r in appr and sha(now[r]) == appr[r]["sha256"]]
    bad_changed = [r for r in changed if r not in git and r not in approved]
    return {"manifest": name, "protected_files": len(m), "unauthorized_changed": bad_changed, "unauthorized_missing": missing,
            "expected_git_changes": git, "approved_changes": approved, "excluded_in_clean_copy": len(excluded), "new_files": added}

def verify(name):
    rep = classify(name)
    (OUT / f"verify_{name}.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: (v if not isinstance(v, list) or k.startswith(("unauth", "expected", "approved")) else len(v)) for k, v in rep.items()}))
    return not rep["unauthorized_changed"] and not rep["unauthorized_missing"]

if __name__ == "__main__":
    {"create": create, "verify": lambda n: sys.exit(0 if verify(n) else 1)}[sys.argv[1]](sys.argv[2])
