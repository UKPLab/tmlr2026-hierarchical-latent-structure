"""Extract a corpus.txt for the assumption probes from a Dolma/C4 gzipped JSONL file
(e.g. c4-0000.json.gz). Each output line = one document, internal whitespace flattened
to single spaces (the probe reads one document per line). Filters out short documents so
every sequence has real context for the query positions.

Usage:
    python make_corpus.py --input c4-0000.json.gz --output corpus.txt \
                          --num_docs 400 --min_words 60 --max_words 400
"""
import argparse
import gzip
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="c4-0000.json.gz")
    ap.add_argument("--output", default="corpus.txt")
    ap.add_argument("--num_docs", type=int, default=400, help="how many docs to keep")
    ap.add_argument("--min_words", type=int, default=60,
                    help="skip docs shorter than this (want real context)")
    ap.add_argument("--max_words", type=int, default=400,
                    help="truncate very long docs to keep the file small")
    ap.add_argument("--text_field", default="text")
    args = ap.parse_args()

    written = seen = skipped_short = 0
    opener = gzip.open if args.input.endswith(".gz") else open
    with opener(args.input, "rt", encoding="utf-8") as f, \
            open(args.output, "w", encoding="utf-8") as out:
        for line in f:
            line = line.strip()
            if not line:
                continue
            seen += 1
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            text = obj.get(args.text_field)
            if not text:
                continue
            words = text.split()               # collapses newlines/tabs/runs of spaces
            if len(words) < args.min_words:
                skipped_short += 1
                continue
            out.write(" ".join(words[:args.max_words]) + "\n")
            written += 1
            if written >= args.num_docs:
                break

    print(f"Read {seen} lines, skipped {skipped_short} short docs, "
          f"wrote {written} documents to {args.output}")


if __name__ == "__main__":
    main()
