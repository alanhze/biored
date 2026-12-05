"""Phase 8: a PubTator prediction file for the BC8 post-task CodaLab Test phase (external check).

Copies a template PubTator file (titles, abstracts, mentions) and replaces its relations with one
system's predictions. Check the competition's Participate tab for the file name and which document
set it expects, and pass that file as --template if it is not the 400-abstract test file.
The output holds abstract text: it goes under results/raw/ (git-ignored) and only to CodaLab.

Usage: python scripts/write_codalab.py --system encoder_int8 [--template FILE] [--name submission.pubtator]
"""
import argparse
import zipfile
from pathlib import Path

import yaml

from biored.data import load_config
from biored.eval import load_preds
from biored.official import write_pubtator
from biored.testrun import preds_path

ap = argparse.ArgumentParser()
ap.add_argument("--system", required=True)
ap.add_argument("--template", default=None, help="default: the test file in configs/data.yaml")
ap.add_argument("--name", default="submission.pubtator", help="file name inside the zip")
ap.add_argument("--data-config", default="configs/data.yaml")
ap.add_argument("--root", default=None)
args = ap.parse_args()

systems = {s["id"]: s for s in yaml.safe_load(Path("configs/test_systems.yaml").read_text())["systems"]}
pred = load_preds(preds_path(systems[args.system]["pred"]))
template = args.template or load_config(args.data_config, args.root)["test"][0]
out = Path("results/raw/codalab") / args.system / args.name
write_pubtator(template, pred, out)
zpath = out.with_suffix(".zip")
with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
    z.write(out, arcname=args.name)
print(f"{sum(len(v) for v in pred.values())} relations -> {zpath}")
