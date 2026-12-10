"""Load BioRED PubTator and BioC XML files into Doc objects, and define candidate entity pairs.

Loader rules (DATA_CARD.md, section 5.1):
- PubTator lines are grouped by their PMID|t| header, so a missing blank line cannot merge documents.
- A line of 5+ fields with numeric start and end is a mention; any other line of 5+ fields is a
  relation; a 4-field line is a direction line (BioREDirect test file), kept apart and never read
  as a relation.
- Identifier fields are split on ',' and ';' only, because variant IDs contain '|'. The identifier
  '-' is dropped, so unnormalized mentions do not merge into one fake entity.
- 'Organism' is normalized to 'OrganismTaxon'.
- All gold relations are kept, including the ones no pair-based model can predict, so scores stay
  comparable with the BC8 track. Data quirks go to Doc.warnings instead of raising.

Candidate pairs are two different entities of a document whose entity-type pair occurs in at least
one train relation (allowed_type_pairs). The baseline and the encoder score exactly these pairs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path

# Used only to flag unknown labels while loading. The label order the models and the scorer use
# is biored.eval.REL_TYPES / NOVELTY.
REL_TYPES = [
    "Association",
    "Positive_Correlation",
    "Negative_Correlation",
    "Bind",
    "Cotreatment",
    "Comparison",
    "Drug_Interaction",
    "Conversion",
]
NOVELTY = ["No", "Novel"]
TYPE_ALIASES = {"Organism": "OrganismTaxon"}

_HEADER = re.compile(r"^([^|\s]+)\|([ta])\|(.*)$")
_ID_SEP = re.compile(r"[,;]")


@dataclass
class Mention:
    start: int  # character offsets into Doc.text
    end: int
    text: str


@dataclass
class Entity:
    id: str
    type: str
    mentions: list[Mention] = field(default_factory=list)


@dataclass(frozen=True)
class Relation:
    e1: str
    e2: str
    type: str
    novel: str  # "Novel" or "No"

    @property
    def key(self) -> tuple[str, str]:
        return tuple(sorted((self.e1, self.e2)))


@dataclass
class Doc:
    pmid: str
    text: str
    entities: dict[str, Entity] = field(default_factory=dict)
    relations: list[Relation] = field(default_factory=list)
    title_end: int = 0
    n_mention_lines: int = 0  # raw count, comparable with inventory.py
    directions: list[tuple[str, ...]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def norm_type(t: str) -> str:
    t = t.strip()
    return TYPE_ALIASES.get(t, t)


def split_ids(raw: str) -> list[str]:
    """'D001,D002' or 'D001;D002' -> two IDs. Never split on '|': variant IDs contain it."""
    return [x.strip() for x in _ID_SEP.split(raw) if x.strip() and x.strip() != "-"]


def _add_mention(
    doc: Doc, raw_id: str, etype: str, start: int, end: int, text: str
) -> None:
    etype = norm_type(etype)
    ids = split_ids(raw_id)
    if not ids:
        doc.warnings.append(f"no_id\t{start}-{end}\t{etype}")
        return
    for eid in ids:
        ent = doc.entities.setdefault(eid, Entity(eid, etype))
        if ent.type != etype:
            doc.warnings.append(
                f"type_conflict\t{eid}\t{ent.type} vs {etype} (kept {ent.type})"
            )
        if all((m.start, m.end) != (start, end) for m in ent.mentions):
            ent.mentions.append(Mention(start, end, text))


def _add_relation(doc: Doc, rtype: str, e1: str, e2: str, novel: str) -> None:
    rtype, e1, e2, novel = rtype.strip(), e1.strip(), e2.strip(), novel.strip()
    if rtype not in REL_TYPES:
        doc.warnings.append(f"unknown_rel_type\t{rtype}")
    if novel not in NOVELTY:
        doc.warnings.append(f"unknown_novelty\t{novel}")
    if e1 == e2:
        doc.warnings.append(f"self_relation\t{e1}")
    doc.relations.append(Relation(e1, e2, rtype, novel))


def load_pubtator(path: str | Path) -> list[Doc]:
    """Line by line, grouped by the PMID|t| header, so missing blank lines can't merge documents."""
    docs: list[Doc] = []
    cur: Doc | None = None
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        m = _HEADER.match(line)
        if m:
            pmid, kind, body = m.groups()
            if kind == "t":
                cur = Doc(pmid, body, title_end=len(body))
                docs.append(cur)
            else:
                assert cur is not None and cur.pmid == pmid, (
                    f"{path}:{n}: abstract without its title"
                )
                cur.text = f"{cur.text} {body}"  # PubTator abstract offsets start at len(title) + 1
            continue
        f = line.split("\t")
        assert cur is not None and f[0] == cur.pmid, (
            f"{path}:{n}: line for {f[0]} outside its document"
        )
        if len(f) >= 5 and f[1].isdigit() and f[2].isdigit():
            cur.n_mention_lines += 1
            _add_mention(
                cur, f[5] if len(f) > 5 else "", f[4], int(f[1]), int(f[2]), f[3]
            )
        elif len(f) >= 5:
            _add_relation(cur, f[1], f[2], f[3], f[4])
        elif len(f) == 4:
            cur.directions.append(tuple(f[1:]))
        else:
            cur.warnings.append(f"unparsed_line\t{line[:80]}")
    return docs


def load_bioc_xml(path: str | Path) -> list[Doc]:
    from bioc import biocxml  # imported here so the serving image doesn't need bioc

    with open(path, encoding="utf-8") as fp:
        collection = biocxml.load(fp)
    docs = []
    for d in collection.documents:
        size = max(p.offset + len(p.text or "") for p in d.passages)
        chars = [" "] * size
        for p in d.passages:
            chars[p.offset : p.offset + len(p.text or "")] = list(p.text or "")
        doc = Doc(d.id, "".join(chars), title_end=len(d.passages[0].text or ""))
        for p in d.passages:
            for a in p.annotations:
                doc.n_mention_lines += 1
                for loc in a.locations:
                    _add_mention(
                        doc,
                        a.infons.get("identifier", ""),
                        a.infons.get("type", ""),
                        loc.offset,
                        loc.offset + loc.length,
                        a.text,
                    )
        for r in list(d.relations) + [r for p in d.passages for r in p.relations]:
            inf = r.infons
            if not {"entity1", "entity2", "type"} <= inf.keys():
                doc.warnings.append(f"relation_infons\t{sorted(inf)}")
                continue
            _add_relation(
                doc, inf["type"], inf["entity1"], inf["entity2"], inf.get("novel", "No")
            )
        docs.append(doc)
    return docs


def load_any(path: str | Path) -> list[Doc]:
    return (
        load_bioc_xml(path)
        if str(path).lower().endswith(".xml")
        else load_pubtator(path)
    )


def load_config(
    path: str | Path = "configs/data.yaml", root: str | Path | None = None
) -> dict[str, list[str]]:
    """Read split -> file names. `root` overrides the config's root, e.g. /kaggle/input/biored-re-splits."""
    import yaml

    cfg = yaml.safe_load(Path(path).read_text())
    base = Path(root or cfg.get("root", "."))
    return {s: [str(base / f) for f in cfg[s]] for s in ("train", "dev", "test")}


def load_splits(paths: dict[str, list[str]]) -> dict[str, list[Doc]]:
    splits = {
        name: [d for p in files for d in load_any(p)] for name, files in paths.items()
    }
    seen: dict[str, str] = {}
    for name, docs in splits.items():
        for d in docs:
            assert d.pmid not in seen, f"{d.pmid} is in both {seen[d.pmid]} and {name}"
            seen[d.pmid] = name
    return splits


def type_combo(doc: Doc, a: str, b: str) -> tuple[str, str]:
    return tuple(sorted((doc.entities[a].type, doc.entities[b].type)))


def allowed_type_pairs(train: list[Doc]) -> set[tuple[str, str]]:
    """Entity-type pairs (sorted tuples) that carry at least one relation in `train`. Relations
    with an endpoint that has no mention in the document are ignored."""
    return {
        type_combo(d, r.e1, r.e2)
        for d in train
        for r in d.relations
        if r.e1 in d.entities and r.e2 in d.entities
    }


def candidate_pairs(doc: Doc, allowed: set[tuple[str, str]]) -> list[tuple[str, str]]:
    """Every pair of two different entities whose type pair is in `allowed`, as (a, b) with
    a < b, in sorted order."""
    return [
        (a, b)
        for a, b in combinations(sorted(doc.entities), 2)
        if type_combo(doc, a, b) in allowed
    ]


_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


def sentence_spans(doc: Doc) -> list[tuple[int, int]]:
    """Rough splitter, title kept as its own sentence. Good enough for error analysis."""
    spans, start = [(0, doc.title_end)], doc.title_end + 1
    for m in _SENT_END.finditer(doc.text, start):
        spans.append((start, m.start()))
        start = m.end()
    spans.append((start, len(doc.text)))
    return spans
