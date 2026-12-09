#!/usr/bin/env python3
"""Run all deterministic Zero-GPU labs and write data/exports/lab-verification-results.json."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

LABS_DIR = Path(__file__).resolve().parent
REPO_ROOT = LABS_DIR.parent
OUT_PATH = REPO_ROOT / "data" / "exports" / "lab-verification-results.json"


def main() -> int:
    results = []
    for path in sorted(LABS_DIR.glob("lab*.py")):
        spec = importlib.util.spec_from_file_location(path.stem, path)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Could not load {path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        res = mod.simulate()
        if not isinstance(res, dict) or res.get("status") != "passed":
            raise AssertionError(f"Lab {path.name} failed: {res}")
        results.append(res)

    payload = {
        "repo": REPO_ROOT.name,
        "labs_count": len(results),
        "all_passed": all(r.get("status") == "passed" for r in results),
        "results": results,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(results)} labs -> {OUT_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
