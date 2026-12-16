"""Combine a finished pipeline run's named rooms with xmarva room boxes, per page.

The rule lives in deploy/combine_rooms.py, which the release runs; this is its
command line for evaluation (room_combine_chain.sh), so the scored code and the
shipped code are one code. See that module for the rule and the output.

Writes <out>/<page stem>.json and <out>/summary.json; reads the run directory,
never writes it.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "deploy"))

from combine_rooms import (  # noqa: E402,F401  (re-exported for the scorer and tests)
    EXTENT_SOURCE,
    FINAL_DIR,
    PRE_STEP4_DIR,
    applied_zones,
    combine_page,
    combine_run,
    in_exclusion_zone,
    page_inputs,
    split_by_zones,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=Path, required=True, help="finished pipeline run directory")
    parser.add_argument("--predictions", type=Path, required=True, help="eval/xmarva_predict.py output")
    parser.add_argument("--label", required=True, help="xmarva class used as a room")
    parser.add_argument("--score-threshold", type=float, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--layout-markers", action="store_true",
                        help="also drop boxes in logo / revision-table zones, as the release does")
    parser.add_argument("--title-strips", action="store_true",
                        help="also drop boxes in title strips found on <run>/images, as the release does")
    args = parser.parse_args()
    summary = combine_run(args.run, json.loads(args.predictions.read_text()), args.label,
                          args.score_threshold, args.out, layout_markers=args.layout_markers,
                          title_strip_images=args.run / "images" if args.title_strips else None)
    print(json.dumps(summary["totals"]))


if __name__ == "__main__":
    main()
