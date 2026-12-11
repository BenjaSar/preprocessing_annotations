"""Junk-target gate probe: would a VLM crop re-read catch the junk SFT targets?

The 2026-10-29 sample audit found 16 of 96 targets were junk (OCR fragments,
notes text, title-block rows, legend tags, boxes on empty paper), all
OCR-sourced, and a text-density filter could not separate them. This measures
one candidate gate before anything is built: re-read each target's label box
with the pipeline's own CropTextReader and ask the pipeline's own
consistency guard whether the re-read agrees with the trained room name.

Three steps, each its own sub-command so labelling and GPU time stay apart:

  sample  (CPU)  seeded sample of the datasets' TRAIN targets, as magnified
                 crops, via export/sft_sample_audit.write_sample_audit -- the
                 same crops and seed rule every export already audits with.
  read    (GPU)  CropTextReader on each target's label box, cropped with
                 ingestion/crop_reread.crop_box and judged with is_consistent,
                 i.e. exactly what the pipeline's crop re-read step does.
  score   (CPU)  joins the re-reads with human labels (junk / partial /
                 clean) into a confusion table. No threshold is chosen here.

The datasets are only read: each one gets a probe directory whose images/
links to the dataset's tiles, so the audit writer reads the tiles the model
trained on and writes its crops beside the probe, never into the dataset.
"""

import argparse
import dataclasses
import json
import logging
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from PIL import Image

from preprocessing_annotations.config import PipelineConfig, SFTDatasetConfig
from preprocessing_annotations.export.sft_sample_audit import write_sample_audit
from preprocessing_annotations.ingestion.crop_reread import crop_box, is_consistent
from preprocessing_annotations.orchestration.run_lock import single_instance
from preprocessing_annotations.vlm.read import CropTextReader, UnslothCropTextReader
from preprocessing_annotations.vlm.vlm_backend import UnslothQwenBackend

from report_io import emit_report

SAMPLE_FILE = "sample.json"
REREADS_FILE = "rereads.json"
TRAIN_SPLIT = "train"
IMAGES_SUBDIR = "images"
JUNK = "junk"


def _train_examples(dataset: Path) -> List[Tuple[str, dict]]:
    with open(dataset / f"{TRAIN_SPLIT}.jsonl") as f:
        return [(TRAIN_SPLIT, json.loads(line)) for line in f if line.strip()]


def _target_count(examples: Sequence[Tuple[str, dict]]) -> int:
    return sum(len(json.loads(e["messages"][-1]["content"][0]["text"])) for _, e in examples)


def allocate(counts: Dict[str, int], size: int) -> Dict[str, int]:
    """Split `size` across datasets in proportion to their target counts
    (largest remainder), so the sample stands for the pooled training set."""
    total = sum(counts.values())
    if total == 0 or size <= 0:
        return {name: 0 for name in counts}
    exact = {name: size * n / total for name, n in counts.items()}
    shares = {name: int(v) for name, v in exact.items()}
    by_remainder = sorted(counts, key=lambda name: exact[name] - shares[name], reverse=True)
    for name in by_remainder[: size - sum(shares.values())]:
        shares[name] += 1
    return shares


def sample(datasets: Sequence[Path], size: int, out: Path) -> Dict[str, Any]:
    examples = {d.name: _train_examples(d) for d in datasets}
    shares = allocate({name: _target_count(ex) for name, ex in examples.items()}, size)
    items: List[Dict[str, Any]] = []
    for dataset in datasets:
        probe_dir = out / dataset.name
        probe_dir.mkdir(parents=True, exist_ok=True)
        link = probe_dir / IMAGES_SUBDIR
        if not link.exists():
            link.symlink_to((dataset / IMAGES_SUBDIR).resolve(), target_is_directory=True)
        config = dataclasses.replace(SFTDatasetConfig(), audit_sample_size=shares[dataset.name])
        block = write_sample_audit(examples[dataset.name], probe_dir, config)
        for item in block["items"]:
            items.append({
                **item,
                "key": f"{dataset.name}/{item['id']:03d}",
                "dataset": str(dataset.resolve()),
                "crop": str((probe_dir / item["crop"]).resolve()),
            })
    report = {"size": len(items), "shares": shares, "seed": SFTDatasetConfig().audit_sample_seed, "items": items}
    (out / SAMPLE_FILE).write_text(json.dumps(report, indent=2))
    return report


def _label_box_crop(tile: Image.Image, bbox: Sequence[float], padding: float) -> Image.Image:
    x1, y1, x2, y2 = bbox
    quad = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
    return tile.crop(crop_box(quad, tile.size, padding))


def read(out: Path, reader: CropTextReader, padding: float, consistency_min: float) -> Dict[str, Any]:
    items = json.loads((out / SAMPLE_FILE).read_text())["items"]
    rereads = []
    for item in items:
        with Image.open(Path(item["dataset"]) / item["tile_image"]) as tile:
            text = reader.read(_label_box_crop(tile.convert("RGB"), item["bbox"], padding))
        rereads.append({
            "key": item["key"],
            "room_name": item["room_name"],
            "reread": text,
            "consistent": is_consistent(item["room_name"], text, consistency_min),
        })
    report = {"padding_box_heights": padding, "consistency_min": consistency_min, "rereads": rereads}
    (out / REREADS_FILE).write_text(json.dumps(report, indent=2))
    return report


def score(out: Path, labels_path: Path) -> Dict[str, Any]:
    """Confusion of human label x gate verdict. The gate drops a target when
    the re-read is NOT consistent with its name."""
    labels = {row["key"]: row["label"] for row in json.loads(labels_path.read_text())}
    rereads = json.loads((out / REREADS_FILE).read_text())["rereads"]
    missing = [r["key"] for r in rereads if r["key"] not in labels]
    if missing:
        raise SystemExit(f"{len(missing)} re-read target(s) have no label, e.g. {missing[:3]}")
    table = Counter((labels[r["key"]], "dropped" if not r["consistent"] else "kept") for r in rereads)
    by_label = Counter(labels[r["key"]] for r in rereads)
    junk = by_label[JUNK]
    not_junk = len(rereads) - junk
    junk_dropped = table[(JUNK, "dropped")]
    other_dropped = sum(n for (label, verdict), n in table.items() if label != JUNK and verdict == "dropped")
    return {
        "targets": len(rereads),
        "labels": dict(by_label),
        "table": {f"{label}|{verdict}": n for (label, verdict), n in sorted(table.items())},
        "junk_caught": junk_dropped,
        "junk_caught_rate": junk_dropped / junk if junk else None,
        "non_junk_lost": other_dropped,
        "non_junk_lost_rate": other_dropped / not_junk if not_junk else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_sample = sub.add_parser("sample", help="seeded crops of training targets (CPU)")
    p_sample.add_argument("--dataset", type=Path, action="append", required=True,
                          help="SFT dataset dir with train.jsonl and images/; repeat per dataset")
    p_sample.add_argument("--size", type=int, required=True, help="targets to sample across all datasets")
    p_sample.add_argument("--out", type=Path, required=True)
    p_read = sub.add_parser("read", help="VLM re-read of every sampled label box (GPU)")
    p_read.add_argument("--out", type=Path, required=True)
    p_score = sub.add_parser("score", help="confusion of labels x gate (CPU)")
    p_score.add_argument("--out", type=Path, required=True)
    p_score.add_argument("--labels", type=Path, required=True,
                         help='JSON list of {"key": ..., "label": "junk"|"partial"|"clean"}')
    p_score.add_argument("--report", type=Path, help="also write the score here")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)
    logging.getLogger("preprocessing_annotations").setLevel(logging.WARNING)
    if args.command == "sample":
        args.out.mkdir(parents=True, exist_ok=True)
        report = sample(args.dataset, args.size, args.out)
        emit_report({"size": report["size"], "shares": report["shares"]}, None)
    elif args.command == "read":
        pipeline_config = PipelineConfig()
        reread_config = pipeline_config.crop_reread
        reader = UnslothCropTextReader(UnslothQwenBackend(pipeline_config.vlm))
        with single_instance():
            report = read(args.out, reader, reread_config.crop_padding_box_heights,
                          reread_config.consistency_min)
        emit_report({"read": len(report["rereads"]),
                     "inconsistent": sum(not r["consistent"] for r in report["rereads"])}, None)
    else:
        emit_report(score(args.out, args.labels), args.report)


if __name__ == "__main__":
    main()
