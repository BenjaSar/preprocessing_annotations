"""Pick an unseen-PDF volume batch and lay it out as page-capped chunk inputs.

The pipeline's RAM grows with the pages of one run (batch3 was OOM-killed as
one run and finished as four chunks of <=110 pages), so a volume batch is
split into chunks by page count. Which PDFs go in is a seeded random draw
from the pool minus every PDF any earlier run already took as input -- by
name AND by content, because the same drawing has been re-used under another
file name before.

Writes one directory per chunk holding symlinks to the chosen PDFs, plus a
manifest recording the seed, the pool and every exclusion, so the draw can be
re-derived and audited. Nothing is copied and the pool is never modified.
"""

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Dict, List, Sequence

import fitz


def _digest(path: Path) -> str:
    return hashlib.md5(path.resolve().read_bytes()).hexdigest()


def _page_count(path: Path) -> int:
    with fitz.open(path) as document:
        return document.page_count


def pack(pdfs: Sequence[str], pages: Dict[str, int], chunks: int, chunk_pages: int) -> List[List[str]]:
    """Fill `chunks` chunks of at most `chunk_pages` pages each, taking PDFs
    in the given (already shuffled) order and skipping one that fits nowhere."""
    filled: List[List[str]] = [[] for _ in range(chunks)]
    load = [0] * chunks
    for pdf in pdfs:
        for index in range(chunks):
            if load[index] + pages[pdf] <= chunk_pages:
                filled[index].append(pdf)
                load[index] += pages[pdf]
                break
        if min(load) == chunk_pages:
            break
    return filled


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--pool", type=Path, required=True, help="directory searched for *.pdf")
    parser.add_argument("--used", type=Path, action="append", required=True,
                        help="input directory of an earlier run; repeat for every one")
    parser.add_argument("--out-prefix", type=Path, required=True,
                        help="chunk i is written to <out-prefix>_c<i>_input")
    parser.add_argument("--chunks", type=int, required=True)
    parser.add_argument("--chunk-pages", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    used = [p for d in args.used for p in d.rglob("*.pdf")]
    used_names = {p.name for p in used}
    used_digests = {_digest(p) for p in used}

    candidates: Dict[str, Path] = {}
    excluded: Dict[str, str] = {}
    seen_digests: Dict[str, str] = {}
    pages: Dict[str, int] = {}
    for path in sorted(args.pool.rglob("*.pdf")):
        name = path.name
        if name in used_names:
            excluded[name] = "name already used"
            continue
        digest = _digest(path)
        if digest in used_digests:
            excluded[name] = "content already used under another name"
            continue
        if digest in seen_digests:
            excluded[name] = f"duplicate of {seen_digests[digest]}"
            continue
        try:
            pages[name] = _page_count(path)
        except (RuntimeError, ValueError) as error:
            excluded[name] = f"unreadable: {error}"
            continue
        seen_digests[digest] = name
        candidates[name] = path

    order = sorted(candidates)
    random.Random(args.seed).shuffle(order)
    too_big = [n for n in order if pages[n] > args.chunk_pages]
    for name in too_big:
        excluded[name] = f"{pages[name]} pages > chunk limit {args.chunk_pages}"
    chunks = pack([n for n in order if n not in too_big], pages, args.chunks, args.chunk_pages)

    layout = []
    for index, names in enumerate(chunks, start=1):
        directory = Path(f"{args.out_prefix}_c{index}_input")
        directory.mkdir(parents=True, exist_ok=False)
        for name in names:
            (directory / name).symlink_to(candidates[name].resolve())
        layout.append({"dir": str(directory), "pdfs": names, "pages": sum(pages[n] for n in names)})

    manifest = {
        "pool": str(args.pool.resolve()),
        "used_inputs": [str(d.resolve()) for d in args.used],
        "seed": args.seed,
        "chunk_pages": args.chunk_pages,
        "candidates": len(candidates),
        "candidate_pages": sum(pages.values()),
        "excluded": excluded,
        "chunks": layout,
        "selected_pdfs": sum(len(c["pdfs"]) for c in layout),
        "selected_pages": sum(c["pages"] for c in layout),
    }
    args.manifest.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("excluded", "chunks")}, indent=2))
    for chunk in layout:
        print(f"  {chunk['dir']}: {len(chunk['pdfs'])} PDFs, {chunk['pages']} pages")


if __name__ == "__main__":
    main()
