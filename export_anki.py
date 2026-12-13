#!/usr/bin/env python3
"""
Exports a word-tracker session JSON file into an Anki-ready TSV/TXT file.

  Front: Context sentence with target occurrences replaced by XXX1, XXX2, ...
  Back:  <base_form> (XXX1=<actual_word_1>, XXX2=<actual_word_2>, ...)

Usage:
  python export_anki.py sessions/session_2026-12-13_12-00-00_to_2026-12-13_12-30-00.json
  python export_anki.py sessions/<file>.json --out-dir anki --deck "Spanish::C1" --tags "podcast c1"
"""
import argparse
import csv
import json
import os
import re
import sys

import simplemma


def mask_target_words(context, target_lemma, literal_words, lang, placeholder="XXX"):
    """Replace each occurrence of `target_lemma` in `context` with `XXX1`, `XXX2`, ...
    Returns `(masked_context, matched_tokens_in_order)`.
    """
    literal_set = {w.lower() for w in literal_words}
    matched_tokens = []

    def replace_match(match):
        token = match.group(0)
        lower = token.lower()
        is_match = lower == target_lemma or lower in literal_set
        if not is_match and lang and lang != "auto":
            try:
                is_match = simplemma.lemmatize(lower, lang=lang).lower() == target_lemma
            except ValueError:
                pass

        if is_match:
            matched_tokens.append(token)
            return f"{placeholder}{len(matched_tokens)}"
        return token

    masked = re.sub(r"[^\W_]+(?:['’-][^\W_]+)*", replace_match, context)
    return masked, matched_tokens


def main():
    p = argparse.ArgumentParser(description="Export word-tracker session JSON to Anki TSV/TXT.")
    p.add_argument("session_file", help="path to session_*.json produced by tracker.py")
    p.add_argument("--out-dir", default="anki",
                   help="directory where exported Anki files are written (default: anki)")
    p.add_argument("-o", "--output", default=None,
                   help="explicit output file path (overrides --out-dir)")
    p.add_argument("--deck", default=None,
                   help="target Anki deck name (e.g. 'Spanish::Podcasts')")
    p.add_argument("--tags", default=None,
                   help="space-separated Anki tags to attach to all imported notes (e.g. 'spanish c1')")
    p.add_argument("--placeholder", default="XXX",
                   help="prefix used to hide target words in context (default: XXX -> XXX1, XXX2...)")
    p.add_argument("--language", default=None,
                   help="override session language code for matching inflected forms (e.g. es, en)")
    p.add_argument("--sort-by", choices=("count", "alpha", "order"), default="count",
                   help="order cards by occurrence count descending, alphabetically, or session order (default: count)")
    args = p.parse_args()

    try:
        with open(args.session_file, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        sys.exit(f"File not found: {args.session_file}")
    except json.JSONDecodeError as e:
        sys.exit(f"Invalid JSON in {args.session_file}: {e}")

    meta = data.get("meta", {})
    counts = data.get("counts", {})
    contexts = data.get("contexts", {})
    lang = args.language or meta.get("language", "es")

    if not contexts:
        sys.exit("No contexts found in session file. Nothing to export.")

    items = list(contexts.items())
    if args.sort_by == "count":
        items.sort(key=lambda kv: (-counts.get(kv[0], 0), kv[0]))
    elif args.sort_by == "alpha":
        items.sort(key=lambda kv: kv[0])

    if args.output:
        out_path = args.output
        out_dir = os.path.dirname(out_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
    else:
        os.makedirs(args.out_dir, exist_ok=True)
        base_name = os.path.splitext(os.path.basename(args.session_file))[0]
        out_path = os.path.join(args.out_dir, f"{base_name}_anki.txt")

    headers = [
        "#separator:Tab",
        "#html:false",
        "#notetype:Basic",
    ]
    if args.deck:
        headers.append(f"#deck:{args.deck}")
    if args.tags:
        headers.append(f"#tags:{args.tags}")
    headers.append("#columns:Front\tBack")

    exported = 0
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        for line in headers:
            f.write(line + "\n")

        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        for lemma, ctx_entry in items:
            if isinstance(ctx_entry, dict):
                context_text = ctx_entry.get("text", "")
                saved_words = ctx_entry.get("words") or (
                    [ctx_entry["word"]] if "word" in ctx_entry else [lemma]
                )
            else:
                context_text = ctx_entry
                saved_words = [lemma]

            masked_context, matched_tokens = mask_target_words(
                context_text,
                lemma.lower(),
                saved_words,
                lang,
                placeholder=args.placeholder,
            )
            display_words = matched_tokens if matched_tokens else saved_words
            mappings = ", ".join(
                f"{args.placeholder}{i}={w}" for i, w in enumerate(display_words, start=1)
            )
            back_text = f"{lemma} ({mappings})"
            writer.writerow([masked_context, back_text])
            exported += 1

    print(f"Exported {exported} flashcards to {out_path}")


if __name__ == "__main__":
    main()