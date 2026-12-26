"""Contact sheet: one thumbnail per query with its id, video, timestamp and score."""

from __future__ import annotations

import json
import os
import tempfile
from typing import Dict, List

from PIL import Image, ImageDraw, ImageFont

from .frames import frame_at
from .index import IndexReader

CELL_W = 480
CELL_H = 270
CAPTION_H = 46
COLS = 2


def _font(size: int):
    for path in ("C:/Windows/Fonts/arial.ttf",
                 "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                 "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"):
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def build_contact_sheet(index_dir: str, answers_path: str, out_path: str,
                        videos_dir: str | None = None, queries_path: str | None = None) -> str:
    index = IndexReader(index_dir)
    with open(answers_path) as fh:
        answers = json.load(fh)

    texts: Dict[str, str] = {}
    if queries_path and os.path.exists(queries_path):
        with open(queries_path, encoding="utf-8-sig") as fh:
            texts = {q["id"]: q["text"] for q in json.load(fh)}

    rows = (len(answers) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * CELL_W, rows * (CELL_H + CAPTION_H)), (24, 24, 28))
    draw = ImageDraw.Draw(sheet)
    title_font = _font(17)
    small_font = _font(13)

    with tempfile.TemporaryDirectory() as tmp:
        for i, ans in enumerate(answers):
            col, row = i % COLS, i // COLS
            x0 = col * CELL_W
            y0 = row * (CELL_H + CAPTION_H)
            rejected = ans["status"] == "NOT_FOUND"
            path = None if rejected else index.video_path(ans["video_id"], videos_dir)
            if rejected:
                draw.text((x0 + 20, y0 + 115), "No matching evidence", font=title_font,
                          fill=(253, 195, 123))
            elif path:
                thumb_path = os.path.join(tmp, f"{i}.jpg")
                frame_at(path, float(ans["time_s"]), thumb_path, width=CELL_W)
                thumb = Image.open(thumb_path).convert("RGB")
                thumb.thumbnail((CELL_W, CELL_H))
                sheet.paste(thumb, (x0 + (CELL_W - thumb.width) // 2, y0 + (CELL_H - thumb.height) // 2))
            else:
                draw.text((x0 + 10, y0 + 10), f"frame unavailable for {ans['video_id']}", font=small_font,
                          fill=(255, 120, 120))

            caption = (f"{ans['id']}  |  NOT_FOUND" if rejected else
                       f"{ans['id']}  |  {ans['video_id']}  |  {ans['time_s']:.2f}s  |  score {ans['score']:.3f}")
            draw.rectangle([x0, y0 + CELL_H, x0 + CELL_W, y0 + CELL_H + CAPTION_H], fill=(38, 38, 44))
            draw.text((x0 + 8, y0 + CELL_H + 4), caption, font=title_font, fill=(240, 240, 240))
            if ans["id"] in texts:
                label = texts[ans["id"]]
                if len(label) > 66:
                    label = label[:63] + "..."
                draw.text((x0 + 8, y0 + CELL_H + 26), label, font=small_font, fill=(168, 168, 176))
            draw.rectangle([x0, y0, x0 + CELL_W - 1, y0 + CELL_H + CAPTION_H - 1], outline=(70, 70, 78))

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    sheet.save(out_path, quality=92)
    return out_path
