"""Probe: can embedding similarity map taxonomy-unplaceable room names to the
mandatory taxonomy at the precision a training target needs?

Read-only and CPU-only. Scores hand-labelled dropped names (see the labels
file's `_about`) under the matching rule an embedding expander would use:

    top-1 cosine >= threshold and top-1 minus top-2 >= gap  -> mapped
    top-1 cosine >= threshold and gap too small             -> flagged
    otherwise                                               -> unmatched

Usage:
    python eval/taxonomy_embedding_probe.py --labels <labels.json> \
        --counts <unplaceable_counts.json> --out <result.json> \
        --model <hf id> [--model ...] [--nli-model <hf id>]

`--counts` is a JSON list of [name, record_count] pairs, used to weight
results by how many dropped records each name stands for.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from preprocessing_annotations.automation.taxonomy import MANDATORY_CLASSES  # noqa: E402

CONTEXT_TEMPLATE = "A room in an architectural floor plan labeled '{}'."
THRESHOLDS = [round(t, 2) for t in np.arange(0.40, 0.96, 0.05)]
GAPS = [0.0, 0.05, 0.10]


def _encode(model, texts: Sequence[str]) -> np.ndarray:
    return model.encode(list(texts), normalize_embeddings=True, batch_size=64)


def class_scores(model, names: List[str], mode: str) -> np.ndarray:
    """Cosine of each name against each mandatory class, shape (names, classes)."""
    classes = list(MANDATORY_CLASSES)
    if mode == "name":
        return _encode(model, names) @ _encode(model, classes).T
    if mode == "context":
        q = _encode(model, [CONTEXT_TEMPLATE.format(n) for n in names])
        c = _encode(model, [CONTEXT_TEMPLATE.format(k) for k in classes])
        return q @ c.T
    # variants_max: best cosine over the class name and every surface variant.
    q = _encode(model, names)
    out = np.full((len(names), len(classes)), -1.0)
    for j, cls in enumerate(classes):
        v = _encode(model, [cls] + list(MANDATORY_CLASSES[cls]))
        out[:, j] = (q @ v.T).max(axis=1)
    return out


def decide(scores: np.ndarray, threshold: float, gap: float):
    classes = list(MANDATORY_CLASSES)
    order = np.argsort(-scores, axis=1)
    top1 = scores[np.arange(len(scores)), order[:, 0]]
    top2 = scores[np.arange(len(scores)), order[:, 1]]
    rows = []
    for i in range(len(scores)):
        if top1[i] < threshold:
            d = "unmatched"
        elif top1[i] - top2[i] < gap:
            d = "flagged"
        else:
            d = "mapped"
        rows.append((classes[order[i, 0]], float(top1[i]), float(top1[i] - top2[i]), d))
    return rows


def score(rows, names, labels, weights) -> Dict[str, float]:
    m = {"mapped": 0, "correct": 0, "wrong_class": 0, "not_room_mapped": 0,
         "w_mapped": 0, "w_correct": 0, "flagged": 0}
    rooms = sum(1 for n in names if isinstance(labels[n], list))
    w_rooms = sum(weights[n] for n in names if isinstance(labels[n], list))
    for n, (cls, _, _, d) in zip(names, rows):
        if d == "flagged":
            m["flagged"] += 1
        if d != "mapped":
            continue
        m["mapped"] += 1
        m["w_mapped"] += weights[n]
        if labels[n] == "NOT_ROOM":
            m["not_room_mapped"] += 1
        elif cls in labels[n]:
            m["correct"] += 1
            m["w_correct"] += weights[n]
        else:
            m["wrong_class"] += 1
    m["precision"] = m["correct"] / m["mapped"] if m["mapped"] else None
    m["recall"] = m["correct"] / rooms if rooms else None
    m["w_precision"] = m["w_correct"] / m["w_mapped"] if m["w_mapped"] else None
    m["w_recall"] = m["w_correct"] / w_rooms if w_rooms else None
    return m


def nli_filter(nli, rows, names, min_entail: float):
    """Keep a mapped row only when 'labeled X' entails 'is a <class>'."""
    idx = [i for i, r in enumerate(rows) if r[3] == "mapped"]
    if not idx:
        return rows
    pairs = [(f"The room is labeled {names[i]}.", f"The room is a {rows[i][0].lower()}.") for i in idx]
    logits = nli.predict(pairs, apply_softmax=True)
    labels = {v.lower(): k for k, v in nli.model.config.id2label.items()}
    ent = logits[:, labels["entailment"]]
    out = list(rows)
    for i, e in zip(idx, ent):
        if e < min_entail:
            cls, s, g, _ = out[i]
            out[i] = (cls, s, g, "flagged")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--counts", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", action="append", required=True)
    ap.add_argument("--nli-model")
    ap.add_argument("--rule-threshold", type=float, default=0.70)
    ap.add_argument("--rule-gap", type=float, default=0.05)
    ap.add_argument("--nli-min-entail", type=float, default=0.6)
    a = ap.parse_args()

    labels = {k: v for k, v in json.loads(Path(a.labels).read_text())["labels"].items() if v != "AMBIG"}
    weights = {n: c for n, c in json.loads(Path(a.counts).read_text())}
    names = sorted(labels)

    from sentence_transformers import SentenceTransformer
    nli = None
    if a.nli_model:
        from sentence_transformers import CrossEncoder
        nli = CrossEncoder(a.nli_model, device="cpu")

    result = {"n_names": len(names),
              "n_room": sum(1 for n in names if isinstance(labels[n], list)),
              "n_not_room": sum(1 for n in names if labels[n] == "NOT_ROOM"),
              "rule": {"threshold": a.rule_threshold, "gap": a.rule_gap}, "models": {}}
    for model_id in a.model:
        model = SentenceTransformer(model_id, device="cpu")
        per_mode = {}
        for mode in ("name", "variants_max", "context"):
            t0 = time.perf_counter()
            s = class_scores(model, names, mode)
            secs = time.perf_counter() - t0
            rule_rows = decide(s, a.rule_threshold, a.rule_gap)
            entry = {"encode_seconds": round(secs, 2),
                     "rule": score(rule_rows, names, labels, weights),
                     "rule_mapped": [[n, r[0], round(r[1], 3), round(r[2], 3), labels[n]]
                                     for n, r in zip(names, rule_rows) if r[3] == "mapped"],
                     "top1_room_median": float(np.median([s[i].max() for i, n in enumerate(names) if isinstance(labels[n], list)])),
                     "top1_not_room_median": float(np.median([s[i].max() for i, n in enumerate(names) if labels[n] == "NOT_ROOM"]))}
            best = None
            for t in THRESHOLDS:
                for g in GAPS:
                    sc = score(decide(s, t, g), names, labels, weights)
                    if sc["precision"] is not None and sc["precision"] >= 0.95:
                        if best is None or sc["correct"] > best["correct"]:
                            best = {**sc, "threshold": t, "gap": g}
            entry["best_at_p95"] = best
            if nli is not None:
                entry["rule_plus_nli"] = score(nli_filter(nli, rule_rows, names, a.nli_min_entail), names, labels, weights)
            per_mode[mode] = entry
        result["models"][model_id] = per_mode
        print(model_id, {m: (e["rule"]["precision"], e["rule"]["recall"], e["rule"]["mapped"]) for m, e in per_mode.items()}, flush=True)
    Path(a.out).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
