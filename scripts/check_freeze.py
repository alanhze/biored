"""Phase 8 pre-flight: is every Claude arm still exactly what Phase 5 froze?

1. Each arm's prompt hash, recomputed as Phase 5 computed it, equals configs/frontier_frozen.yaml.
2. The frozen prompt file and configs/frontier_frozen.yaml are unchanged since the frontier-freeze tag.
3. build_params() from prompt.py at the tag and from today's prompt.py (edited in Phase 7 for
   parse_text) produce byte-identical requests for 5 dev abstracts, with and without cache_1h.

Loads train and dev only. Exit code 1 on any difference.
Usage: python scripts/check_freeze.py [--root DIR]
"""
import argparse
import json
import subprocess
import sys
import types
from pathlib import Path

import yaml

from biored.frontier import prompt as current
from biored.frontier.freeze import (
    FROZEN,
    TAG,
    frozen_arm,
    frozen_files,
    unchanged_since_tag,
)
from biored.testrun import load_test

ap = argparse.ArgumentParser()
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
args = ap.parse_args()

problems = []
arms = yaml.safe_load(Path(FROZEN).read_text())["arms"]
checked = {name: frozen_arm(name) for name in arms}          # exits on a hash mismatch
for name, (_, _, h) in checked.items():
    print(f"hash ok  {name:11s} {h}")

ok, diff = unchanged_since_tag(frozen_files())
print(f"frozen files unchanged since {TAG}: {ok}")
if not ok:
    problems.append(f"frozen files changed since {TAG}:\n{diff}")

src = subprocess.run(["git", "show", f"{TAG}:src/biored/frontier/prompt.py"], capture_output=True, text=True, check=False)
if src.returncode != 0:
    problems.append(f"cannot read prompt.py at {TAG}: {src.stderr.strip()}")
else:
    old = types.ModuleType("prompt_at_freeze")
    # runs your own prompt.py as committed at the tag, to compare its build_params()
    exec(compile(src.stdout, "prompt_at_freeze.py", "exec"), old.__dict__)  # noqa: S102
    splits, _, eligible = load_test(args.data_config, args.root, splits=("train", "dev"))
    same = True
    for name, (arm, system, _) in checked.items():
        for cache_1h in (False, True):
            a = {**arm, "cache_1h": cache_1h}
            for d in splits["dev"][:5]:
                new_p = current.build_params(a, d, splits["train"], system, eligible)
                old_p = old.build_params(a, d, splits["train"], system, eligible)
                if json.dumps(new_p, sort_keys=True) != json.dumps(old_p, sort_keys=True):
                    same = False
                    problems.append(f"build_params differs from {TAG} for {name}, cache_1h={cache_1h}, dev {d.pmid}")
    print(f"build_params identical to {TAG} (6 arms x 5 dev abstracts x 2 cache settings): {same}")

print("\n" + ("FREEZE INTACT" if not problems else "FAILED:\n  " + "\n  ".join(problems[:10])))
sys.exit(1 if problems else 0)
