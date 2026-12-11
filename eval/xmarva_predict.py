"""Room/wall boxes from the xmarva MMDetection detector, as a predictions file.

Runs in the detector's OWN environment (Python 3.11, torch 2.1.2, mmcv 2.1.0,
mmdet 3.3.0), never in the pipeline's venv, whose torch it cannot share. So it
imports nothing from preprocessing_annotations: the predictions JSON it writes
is the whole interface, and eval/fallback_room_eval.py scores it with the
pipeline's own room-GT scorer.

Output:
  {"model": ..., "config": ..., "checkpoint": ..., "device": ...,
   "score_threshold": ..., "cfg_options": {...}, "classes": [...],
   "pages": {"<image file name>": [{"bbox": [x1, y1, x2, y2], "label": ..., "score": ...}]}}
Boxes are in the input image's own pixel space (mmdet maps them back from its
internal resize).

--cfg-options overrides the detector config the way mmdet's own tools do
(e.g. test_dataloader.dataset.pipeline.1.scale="(2666,1600)" to run at another
input scale); the overrides are recorded in the output.
"""

import argparse
import json
import time
from pathlib import Path

from mmengine.config import DictAction

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, required=True, help="the detector's mmdet config")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--images", type=Path, required=True, help="directory of page images")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True, help="e.g. cpu or cuda:0")
    parser.add_argument("--score-threshold", type=float, required=True,
                        help="keep boxes at or above this score; 0 keeps everything the model returns")
    parser.add_argument("--cfg-options", nargs="+", action=DictAction, default={},
                        help="key=value overrides merged into the config, as in mmdet's tools")
    args = parser.parse_args()

    from mmdet.apis import inference_detector, init_detector

    model = init_detector(str(args.config), str(args.checkpoint), device=args.device,
                          cfg_options=args.cfg_options)
    classes = list(model.dataset_meta["classes"])
    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)
    pages = {}
    seconds = []
    for image in images:
        started = time.time()
        instances = inference_detector(model, str(image)).pred_instances
        seconds.append(time.time() - started)
        keep = instances.scores >= args.score_threshold
        pages[image.name] = [
            {"bbox": [round(float(v), 1) for v in box], "label": classes[int(label)], "score": round(float(score), 4)}
            for box, label, score in zip(
                instances.bboxes[keep].tolist(), instances.labels[keep].tolist(), instances.scores[keep].tolist()
            )
        ]
        print(f"{image.name}: {len(pages[image.name])} boxes, {seconds[-1]:.1f}s", flush=True)

    args.out.write_text(json.dumps({
        "model": "xmarva/floorplan-detection",
        "config": str(args.config),
        "checkpoint": str(args.checkpoint),
        "device": args.device,
        "score_threshold": args.score_threshold,
        "cfg_options": {key: repr(value) for key, value in args.cfg_options.items()},
        "classes": classes,
        "seconds_per_page": round(sum(seconds) / len(seconds), 2) if seconds else None,
        "pages": pages,
    }, indent=1))


if __name__ == "__main__":
    main()
