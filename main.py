#!/usr/bin/env python3
"""AI2See checkpoint 4 - semantic search with rejection and event order.

Two commands are the assessment interface:

    python main.py index  --videos videos --out index
    python main.py search --index index --queries queries.json --out answers.json

`report` is a helper that renders the contact sheet from an answers file.
"""

from __future__ import annotations

import argparse
import json
import sys


def cmd_index(args) -> int:
    from videoseek.index import build_index

    meta = build_index(
        videos_dir=args.videos,
        out_dir=args.out,
        fps=args.fps,
        width=args.width,
        model_id=args.model,
        device=None if args.device == "auto" else args.device,
        cache_dir=args.cache_dir,
        batch_size=args.batch_size,
    )
    print(json.dumps({
        "videos": meta["counts"]["videos"],
        "frames": meta["counts"]["frames"],
        "index_bytes": meta["counts"]["index_bytes"],
        "model": meta["model"]["image_text_model"],
        "device": meta["model"]["device"],
        "total_index_s": meta["timings"]["total_index_s"],
    }, indent=2))
    return 0


def cmd_search(args) -> int:
    from videoseek.query import search

    result = search(
        index_dir=args.index,
        queries_path=args.queries,
        out_path=args.out,
        top_k=args.top_k,
        refine=not args.no_refine,
        refine_fps=args.refine_fps,
        window_s=args.window,
        videos_dir=args.videos,
        diversify_results=args.diversify,
        device=None if args.device == "auto" else args.device,
        cache_dir=args.cache_dir,
    )
    print(json.dumps(result["stats"], indent=2))
    if args.stats_out:
        with open(args.stats_out, "w") as fh:
            json.dump(result["stats"], fh, indent=2)
    return 0


def cmd_report(args) -> int:
    from videoseek.report import build_contact_sheet

    path = build_contact_sheet(args.index, args.answers, args.out,
                               videos_dir=args.videos, queries_path=args.queries)
    print(f"contact sheet written to {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    p_index = sub.add_parser("index", help="index every video in a directory")
    p_index.add_argument("--videos", required=True, help="directory of video files (named by clip id)")
    p_index.add_argument("--out", required=True, help="index output directory")
    p_index.add_argument("--fps", type=float, default=2.0, help="frames sampled per second (default 2.0)")
    p_index.add_argument("--width", type=int, default=640, help="stored frame width in pixels (default 640)")
    p_index.add_argument("--model", default=None, help="CLIP model id (default openai/clip-vit-base-patch32)")
    p_index.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p_index.add_argument("--cache-dir", default=None, help="where model weights are cached")
    p_index.add_argument("--batch-size", type=int, default=8)
    p_index.set_defaults(func=cmd_index)

    p_search = sub.add_parser("search", help="answer a queries.json against a saved index")
    p_search.add_argument("--index", required=True)
    p_search.add_argument("--queries", required=True, help="JSON array of {id, text}")
    p_search.add_argument("--out", required=True, help="answers.json to write")
    p_search.add_argument("--videos", default=None,
                          help="source videos, used only to refine answers from an index built before Stage 4")
    p_search.add_argument("--top-k", type=int, default=50, help="candidate limit for --diversify")
    p_search.add_argument("--no-refine", action="store_true", help="skip the +/-0.5 s refinement pass")
    p_search.add_argument("--diversify", action=argparse.BooleanOptionalAction, default=False,
                          help="experimentally favor distinct frames across the query batch")
    p_search.add_argument("--refine-fps", type=float, default=6.0,
                          help="only for an index built before Stage 4, newer ones store 3x the search rate")
    p_search.add_argument("--window", type=float, default=0.5, help="refinement half-window in seconds")
    p_search.add_argument("--device", default="auto")
    p_search.add_argument("--cache-dir", default=None)
    p_search.add_argument("--stats-out", default=None, help="also write run statistics here")
    p_search.set_defaults(func=cmd_search)

    p_report = sub.add_parser("report", help="render the contact sheet for an answers file")
    p_report.add_argument("--index", required=True)
    p_report.add_argument("--answers", required=True)
    p_report.add_argument("--out", required=True)
    p_report.add_argument("--videos", default=None)
    p_report.add_argument("--queries", default=None)
    p_report.set_defaults(func=cmd_report)
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
