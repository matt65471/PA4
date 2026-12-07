#!/usr/bin/env python3
"""
extract_corpus.py -- turn a folder of PDF papers into a training corpus for the toy GPT (PA4)

Reads every PDF in an input folder, extracts and lightly cleans the text, concatenates it,
and writes a single plain-text corpus file (plus basic stats). This is the corpus the
nanoGPT-style trainer reads.

Usage:
  python3 extract_corpus.py --in ./papers --out corpus.txt
  python3 extract_corpus.py --in ./papers --out corpus.txt --min-chars 500

Notes:
 - Uses pypdf (pure-python, no system deps). Install:  pip install pypdf
 - Research PDFs are messy (columns, headers/footers, references, math). We do LIGHT cleanup
   only -- the toy GPT learns style, so perfect extraction isn't needed. We DO drop obvious
   junk (very short lines, page numbers) to reduce noise.
 - Honest expectation: ~70 papers is ~0.5-1M tokens -- Shakespeare-demo scale. The model will
   mimic ML-paper STYLE, not answer questions. (See PA4 handout.)
"""
import argparse, os, glob, re, sys

def extract_pdf_text(path):
    """Extract text from one PDF using pypdf. Returns '' on failure (and warns)."""
    try:
        from pypdf import PdfReader
    except ImportError:
        print("ERROR: pypdf not installed.  Run:  pip install pypdf", file=sys.stderr); sys.exit(1)
    try:
        reader = PdfReader(path)
        pages = []
        for pg in reader.pages:
            try:
                pages.append(pg.extract_text() or "")
            except Exception:
                pages.append("")
        return "\n".join(pages)
    except Exception as e:
        print(f"  WARN: could not read {os.path.basename(path)} ({type(e).__name__}) -- skipping", file=sys.stderr)
        return ""

def clean(text):
    """Light cleanup: normalize whitespace, drop page-number-only lines and very short noise lines."""
    # drop lone UTF-16 surrogates some PDFs produce (they can't be written as UTF-8)
    text = text.encode("utf-8", "ignore").decode("utf-8")
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if re.fullmatch(r'\d{1,4}', s):          # bare page numbers
            continue
        if len(s) < 3:                            # stray single chars
            continue
        out.append(s)
    text = "\n".join(out)
    text = re.sub(r'[ \t]+', ' ', text)           # collapse runs of spaces/tabs
    text = re.sub(r'\n{3,}', '\n\n', text)        # collapse big blank gaps
    return text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="indir", required=True, help="folder containing the PDF papers")
    ap.add_argument("--out", default="corpus.txt", help="output corpus text file")
    ap.add_argument("--min-chars", type=int, default=500,
                    help="skip a PDF whose cleaned text is shorter than this (likely a failed extract)")
    args = ap.parse_args()

    pdfs = sorted(glob.glob(os.path.join(args.indir, "**", "*.pdf"), recursive=True))
    if not pdfs:
        print(f"No PDFs found under {args.indir}", file=sys.stderr); sys.exit(1)
    print(f"Found {len(pdfs)} PDF(s) under {args.indir}")

    parts, kept, skipped, total_chars = [], 0, 0, 0
    for path in pdfs:
        raw = extract_pdf_text(path)
        txt = clean(raw)
        if len(txt) < args.min_chars:
            print(f"  skip (too little text): {os.path.basename(path)} ({len(txt)} chars)")
            skipped += 1
            continue
        parts.append(txt)
        kept += 1; total_chars += len(txt)
        print(f"  ok: {os.path.basename(path)} ({len(txt):,} chars)")

    corpus = "\n\n".join(parts)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(corpus)

    # rough token estimate: ~4 chars/token for English text
    est_tokens = total_chars / 4
    print("\n--- corpus summary ---")
    print(f"PDFs kept / skipped      : {kept} / {skipped}")
    print(f"total characters         : {total_chars:,}")
    print(f"estimated tokens (~4 ch) : {est_tokens:,.0f}  (~{est_tokens/1e6:.2f}M)")
    print(f"written to               : {args.out}")
    print()
    print("Reminder: this is Shakespeare-demo scale. The toy GPT will mimic ML-paper STYLE,")
    print("not answer questions. That is expected -- see the PA4 handout.")
    if est_tokens < 3e5:
        print("NOTE: under ~0.3M tokens -- consider adding more papers for slightly richer style.")

if __name__ == "__main__":
    main()
