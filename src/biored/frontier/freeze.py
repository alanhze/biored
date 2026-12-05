"""The Phase 5 freeze, checked the way Phase 5 wrote it.

configs/frontier_frozen.yaml holds {"prompt", "k", "arms": {name: {**arm, "prompt_hash"}}}, where
prompt_hash = prompt_hash(system, {**arm, "k": k}) and arm is the entry from frontier_arms.yaml
without cache_1h (run_frontier.py hashed before setting it). frozen_arm() recomputes exactly that.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import yaml

from biored.frontier.prompt import prompt_hash

FROZEN = "configs/frontier_frozen.yaml"
TAG = "frontier-freeze"


def frozen_arm(name: str, frozen_path: str = FROZEN) -> tuple[dict, str, str]:
    """(arm with k, system prompt text, hash). Exits if the hash no longer matches."""
    frozen = yaml.safe_load(Path(frozen_path).read_text())
    if name not in frozen["arms"]:
        sys.exit(f"unknown arm {name!r}; frozen arms: {sorted(frozen['arms'])}")
    entry = dict(frozen["arms"][name])
    want = entry.pop("prompt_hash")
    arm = {**entry, "k": frozen["k"]}
    system = Path(frozen["prompt"]).read_text(encoding="utf-8")
    got = prompt_hash(system, arm)
    if got != want:
        sys.exit(f"{name}: prompt hash {got} != frozen {want}. The prompt, schema or arm settings changed "
                 f"after the freeze; restore them from the {TAG} tag.")
    return arm, system, want


def unchanged_since_tag(paths: list[str], tag: str = TAG) -> tuple[bool, str]:
    """(True, "") if none of `paths` differ from `tag`; otherwise (False, reason)."""
    r = subprocess.run(["git", "diff", "--stat", tag, "--", *paths], capture_output=True, text=True, check=False)
    if r.returncode != 0:
        return False, f"git diff against {tag} failed: {r.stderr.strip()}"
    return (r.stdout.strip() == ""), r.stdout.strip()


def frozen_files(frozen_path: str = FROZEN) -> list[str]:
    return [frozen_path, yaml.safe_load(Path(frozen_path).read_text())["prompt"]]
