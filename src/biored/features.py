"""Text features shared by training and serving: labels, entity markers and mark().

Imports no torch, so the serving container (ONNX Runtime + tokenizers) can use it.
Moved here from models/encoder.py in Phase 10; encoder.py re-exports every name.
"""
from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from biored.eval import NOVELTY, REL_TYPES  # noqa: F401 (NOVELTY re-exported)

if TYPE_CHECKING:
    from biored.data import Doc

LABELS = ["None", *REL_TYPES]
SHORT = {"GeneOrGeneProduct": "GENE", "DiseaseOrPhenotypicFeature": "DISEASE",
         "ChemicalEntity": "CHEM", "SequenceVariant": "VAR"}
TAGS = [*SHORT.values(), "ENT"]
MARKERS = [f"[{t}]" for t in TAGS] + [f"[/{t}]" for t in TAGS]


def mark(doc: Doc, eligible: set[str], typed: bool = True):
    """Wrap every eligible mention once. Returns the marked text and, per entity,
    the character offsets of its opening markers.

    Mentions of entities whose type is not in `eligible` are left unmarked. A span shared by
    several entities gets one marker pair, tagged with the first entity's type, and its offset is
    recorded for each of them. A mention that overlaps an earlier marked mention is skipped.
    typed=False uses the generic [ENT] tag for every mention (an ablation in configs/encoder.yaml).
    """
    by_span = defaultdict(list)
    for eid, ent in doc.entities.items():
        if ent.type in eligible:
            for m in ent.mentions:
                by_span[(m.start, m.end)].append(eid)
    parts, cursor, length, opens = [], 0, 0, defaultdict(list)
    for (s, e), eids in sorted(by_span.items()):
        if s < cursor:                    # overlapping mention: skipped
            continue
        tag = SHORT.get(doc.entities[eids[0]].type, "ENT") if typed else "ENT"
        before = doc.text[cursor:s] + " "
        parts.append(before)
        length += len(before)
        for eid in eids:
            opens[eid].append(length)
        chunk = f"[{tag}] {doc.text[s:e]} [/{tag}] "
        parts.append(chunk)
        length += len(chunk)
        cursor = e
    parts.append(doc.text[cursor:])
    return "".join(parts), dict(opens)
