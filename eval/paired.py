"""Compare both scorers on the same sampled evidence, before refinement."""
import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from eval.score import in_window, keyed
from videoseek.embed import ClipEmbedder
from videoseek.frames import frame_at
from videoseek.index import IndexReader
from videoseek.query import _anchor_constraint, load_queries
from videoseek.ranking import rank
from videoseek.temporal import normalise_query, parse_temporal


def compare(index, encoder, question, label):
    constraint = parse_temporal(question["text"])
    subject = constraint.subject if constraint else normalise_query(question["text"])
    vec = encoder.embed_text(subject)
    before = index.embeddings @ vec
    after, mode = rank(index, vec, subject)
    mask = np.ones(len(index), bool)
    if constraint:
        mask, _ = _anchor_constraint(index, encoder, constraint, after)
    ids = [index.video_ids[v] for v in index.video_idx]
    positive = np.array([in_window(label, v, t) for v, t in zip(ids, index.times)])
    rows = np.flatnonzero(mask)
    result = {"eligible_frames": len(rows), "mode": mode}
    scores = {"baseline": before, "stage2": after}
    if mode not in ("scene", "global"):
        # Additional control: remove posture, garment and neighbor evidence.
        r = index.regions
        tiles = (r["tiles"] @ vec).max(1)
        people = np.where(r["boxes"][..., 3] > 0, r["people"] @ vec, -np.inf).max(1)
        scores["appearance_only"] = np.where(np.isfinite(people),
            .4*before + .25*tiles + .35*people, .65*before + .35*tiles)

    ranks = {}
    for name, values in scores.items():
        order = rows[np.argsort(-values[rows], kind="stable")]
        hits = positive[order]
        ranks[name] = np.zeros(len(index), int)
        ranks[name][order] = np.arange(1, len(order)+1)
        result[name] = {
            "first_hit_rank": int(hits.argmax())+1 if hits.any() else None,
            "hits_in_top5": int(hits[:5].sum()),
        }
    # Store each sampled frame only once, with its position in both lists.
    union = rows[(ranks["baseline"][rows] <= 5) | (ranks["stage2"][rows] <= 5)]
    result["evidence"] = [
        {"video_id": ids[i], "time_s": float(index.times[i]), "in_window": bool(positive[i]),
         **{key: {"rank": int(ranks[key][i]), "score": round(float(scores[key][i]), 5)}
            for key in scores}} for i in union
    ]
    return result


def font(size):
    for face in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(face, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


def render(index, videos, question, data, out):
    sheet = Image.new("RGB", (1300, 1440), "#101824")
    draw = ImageDraw.Draw(sheet)
    draw.text((34, 23), question["id"] + "    /    SAME FRAMES, TWO RANKINGS", font=font(20), fill="#93e7cd")
    draw.text((34, 61), question["text"], font=font(24), fill="white")
    draw.text((34, 104), "Each caption gives the rank of that exact frame under the other scorer. Times are seconds from clip start.",
              font=font(18), fill="#bdc9de")
    with tempfile.TemporaryDirectory() as tmp:
        for col, (key, other, title) in enumerate([
                ("baseline", "stage2", "01    Whole frame"),
                ("stage2", "baseline", "02    Scene and person evidence")]):
            x = 34 + 630*col
            draw.text((x, 165), title, font=font(24), fill=["#ffca88", "#93e7cd"][col])
            for k, row in enumerate(sorted(data["evidence"], key=lambda e: e[key]["rank"])[:5]):
                y = 217 + k*239
                v, t = row["video_id"], row["time_s"]
                source = index.video_path(v, videos)
                jpg = str(Path(tmp) / f"{col}-{k}.jpg")
                frame_at(source, t, jpg, width=680)
                with Image.open(jpg) as img:
                    img.thumbnail((384, 216))
                    sheet.paste(img, (x, y))
                draw.text((x+400, y+19), f"#{k+1}   {v}", font=font(26), fill="white")
                draw.text((x+400, y+64), f"{t:.2f} s", font=font(22), fill="#dce7ee")
                draw.text((x+400, y+119), f"Other rank  {row[other]['rank']}", font=font(19), fill="#b5c6d9")
                draw.text((x+400, y+157), "In window" if row["in_window"] else "Outside window",
                          font=font(18), fill="#93e7cd" if row["in_window"] else "#ffca88")
    sheet.save(out, quality=94)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--index", required=True)
    ap.add_argument("--videos")
    ap.add_argument("--queries", default="reports/stage2/queries.json")
    ap.add_argument("--labels", type=Path, default=Path("eval/stage2_windows.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--illustrate", help="optional question ID for a paired contact sheet")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    index = IndexReader(args.index)
    if index.regions is None:
        ap.error("provide a Stage 2 index containing both global and local features")
    queries = keyed(load_queries(args.queries))
    labels = keyed(json.loads(args.labels.read_text()))
    enc = ClipEmbedder(index.meta["model"]["image_text_model"])
    result = {qid: compare(index, enc, q, labels[qid]) for qid, q in queries.items()}
    (args.out / "ranks.json").write_text(json.dumps(result, indent=2)+"\n", encoding="utf-8")
    if args.illustrate:
        key = args.illustrate
        render(index, args.videos, queries[key], result[key], args.out / "comparison.jpg")


if __name__ == "__main__":
    main()
