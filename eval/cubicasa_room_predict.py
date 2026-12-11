"""In-repo CubiCasa5K CNN room boxes, as a predictions file.

Re-produces the 2026-10-11 no-label-fallback proxy (detect_rooms with
per_class and a minimum component area; class-agnostic boxes) in the same
predictions format eval/xmarva_predict.py writes, so both are scored by one
scorer (eval/fallback_room_eval.py) on one protocol. The original spike
script lived in a scratchpad that no longer exists; matching its published
numbers is what validates this scorer.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from preprocessing_annotations.detection.cubicasa5k_detector import CubiCasa5KDetector

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg")
ROOM = "room"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", type=Path, required=True, help="directory of page images")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", required=True, help="e.g. cpu or cuda")
    parser.add_argument("--min-area-px", type=int, required=True)
    parser.add_argument("--union-classes", action="store_true",
                        help="per_class=False (the undersegmenting union; off reproduces the proxy)")
    args = parser.parse_args()

    detector = CubiCasa5KDetector(device=args.device)
    if not detector.load_model():
        raise SystemExit("CubiCasa5K model failed to load")
    pages = {}
    seconds = []
    for image_path in sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES):
        with Image.open(image_path) as img:
            image = np.array(img.convert("RGB"))
        started = time.time()
        mask = detector.detect_rooms(image, per_class=not args.union_classes, min_area_px=args.min_area_px)
        seconds.append(time.time() - started)
        pages[image_path.name] = [{"bbox": [float(v) for v in box], "label": ROOM, "score": 1.0} for box in mask.bboxes]
        print(f"{image_path.name}: {len(pages[image_path.name])} boxes", flush=True)
    args.out.write_text(json.dumps({
        "model": "in-repo CubiCasa5K CNN",
        "device": args.device,
        "min_area_px": args.min_area_px,
        "per_class": not args.union_classes,
        "classes": [ROOM],
        "seconds_per_page": round(sum(seconds) / len(seconds), 2) if seconds else None,
        "pages": pages,
    }, indent=1))


if __name__ == "__main__":
    main()
