"""Draw boxes on a page image: the one drawing primitive, and the combined-room view.

`draw_boxes` is shared: the release draws each combined page with it, and the
evaluation overlays (eval/fallback_room_overlay.py) draw GT outlines first and
then call it, so a picture in a report and a picture from a release are drawn
by the same code.

The combined view needs no ground truth. Each colour is one kind of output in
combine_rooms.combine_page:
  blue   a named room's extent (xmarva box), captioned with the room's name;
  grey   a named room that got no extent: its label box, captioned;
  orange an unnamed room (a kept xmarva box no single room label claimed).
"""

from pathlib import Path
from typing import Any, Dict, List, NamedTuple, Optional, Sequence, Tuple

from PIL import Image, ImageDraw

NAMED_EXTENT = (0, 90, 255)
NAMED_NO_EXTENT = (128, 128, 128)
UNNAMED = (255, 140, 0)
HEADER_FILL = (255, 255, 255)
HEADER_TEXT = (0, 0, 0)

Outline = Tuple[Sequence[Tuple[float, float]], tuple]


class DrawnBox(NamedTuple):
    """One xyxy box to draw, its outline colour, and an optional caption (e.g. a room name)."""
    box: Sequence[float]
    colour: tuple
    text: Optional[str] = None


def draw_boxes(
    image_path: Path, items: Sequence[DrawnBox], max_side: int, out_path: Path, header: str,
    outlines: Sequence[Outline] = (),
) -> None:
    """Outlines (closed point lists) first, then each box in its own colour, then a header.

    The image is scaled so its longest side is at most `max_side`; coordinates
    are in the original image's pixels.
    """
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    scale = min(1.0, max_side / max(image.size))
    if scale < 1.0:
        image = image.resize((round(image.width * scale), round(image.height * scale)))
    width = max(2, round(max(image.size) / 500))
    draw = ImageDraw.Draw(image)
    for points, colour in outlines:
        draw.line([(x * scale, y * scale) for x, y in points], fill=colour, width=width)
    for item in items:
        corners = [v * scale for v in item.box]
        draw.rectangle(corners, outline=item.colour, width=width)
        if item.text:
            draw.text((corners[0] + width, corners[1] + width), item.text, fill=item.colour)
    left, top, right, bottom = draw.textbbox((0, 0), header)
    draw.rectangle([0, 0, right + 8, bottom + 8], fill=HEADER_FILL)
    draw.text((4, 4), header, fill=HEADER_TEXT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(out_path)


def combined_items(page: Dict[str, Any]) -> List[DrawnBox]:
    """The boxes of one combine_rooms page, coloured by kind (module docstring)."""
    items = []
    for room in page["rooms"]:
        if room["extent"] is not None:
            items.append(DrawnBox(room["extent"]["bbox"], NAMED_EXTENT, room["name"]))
        else:
            items.append(DrawnBox(room["label_bbox"], NAMED_NO_EXTENT, room["name"]))
    items.extend(DrawnBox(r["bbox"], UNNAMED) for r in page["unnamed_rooms"])
    return items


def combined_header(stem: str, page: Dict[str, Any]) -> str:
    counts = page["counts"]
    zone_dropped = (counts["zone_dropped"] + counts.get("layout_zone_dropped", 0)
                    + counts.get("title_strip_dropped", 0))
    return (f"{stem} | named rooms {counts['rooms']}: {counts['rooms_with_extent']} with extent (blue), "
            f"{counts['rooms'] - counts['rooms_with_extent']} label only (grey) | "
            f"unnamed rooms {counts['unnamed_rooms']} (orange) | "
            f"zone-dropped boxes {zone_dropped}")


def draw_combined_page(image_path: Path, page: Dict[str, Any], max_side: int, out_path: Path) -> None:
    draw_boxes(image_path, combined_items(page), max_side, out_path,
               combined_header(Path(page["image_file"]).stem, page))
