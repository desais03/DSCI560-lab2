#!/usr/bin/env python3
"""
DSCI-560 Lab 2 -- Data Exploration
Domain: University Data Science Study Group

Collects and explores data from three source types relevant to building
a domain-specific AI chatbot for a university data-science study group:

  1. CSV / Excel  - Q&A trivia data via the Open Trivia Database API
  2. HTML / Forum - Web-scraped content from Data Science Stack Exchange
  3. PDF          - Text extracted from the "Attention Is All You Need" paper

After collection, each dataset is analysed (shape, missing values, basic
statistics) and all sources are merged into a single unified CSV.
"""

import html as html_lib
import json
import os
import re
import sys
from io import BytesIO

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import pandas as pd
import pdfplumber
import requests
from bs4 import BeautifulSoup

OUTPUT_DIR = "data"
REPORT_PATH = os.path.join(OUTPUT_DIR, "exploration_output.txt")


def setup():
    """Create the output directory if it does not exist."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)


# --------------------------------------------------------------
# Formatted report writer
# --------------------------------------------------------------

class ReportWriter:
    """Accumulates formatted text and writes it to a file at the end."""

    def __init__(self):
        self._lines = []

    def w(self, text=""):
        self._lines.append(text)

    def header(self, title, subtitle=""):
        self.w()
        self.w("=" * 70)
        self.w(f"  {title}")
        if subtitle:
            self.w(f"  {subtitle}")
        self.w("=" * 70)
        self.w()

    def section_analysis(self, df, title, subtitle=""):
        self.header(title, subtitle)

        self.w(f"  Dimensions : {df.shape[0]} rows x {df.shape[1]} columns")
        self.w(f"  Total cells: {df.size}")
        mem_kb = df.memory_usage(deep=True).sum() / 1024
        self.w(f"  Memory     : {mem_kb:.1f} KB")
        self.w()

        self.w("  Column Data Types:")
        for col in df.columns:
            self.w(f"    {col:<30s} {str(df[col].dtype)}")
        self.w()

        self.w("  First 3 Records:")
        self.w("  " + "-" * 66)
        for idx, row in df.head(3).iterrows():
            self.w(f"  Record {idx}:")
            for col in df.columns:
                val = str(row[col])
                if len(val) > 120:
                    val = val[:117] + "..."
                self.w(f"    {col:<30s}: {val}")
            self.w()

        missing = df.isnull().sum()
        self.w("  Missing Values:")
        if missing.sum() > 0:
            for col, count in missing[missing > 0].items():
                self.w(f"    {col:<30s}: {count}")
        else:
            self.w("    None")
        self.w()

        self.w("  Descriptive Statistics:")
        self.w("  " + "-" * 66)
        desc = df.describe(include="all")
        for stat in desc.index:
            self.w(f"    [{stat}]")
            for col in desc.columns:
                val = desc.loc[stat, col]
                if pd.isna(val):
                    continue
                val_str = str(val)
                if len(val_str) > 80:
                    val_str = val_str[:77] + "..."
                self.w(f"      {col:<28s}: {val_str}")
            self.w()
        self.w("  " + "-" * 66)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            f.write("\n".join(self._lines) + "\n")


report = ReportWriter()


# --------------------------------------------------------------
# Part 1: CSV / Excel -- Open Trivia Database API
# --------------------------------------------------------------

def collect_csv_data():
    """Fetch computer-science trivia Q&A from the Open Trivia DB API,
    store the results as both CSV and Excel files, and return a DataFrame."""

    print("=" * 60)
    print("PART 1 -- CSV / Excel Data Collection")
    print("Source : Open Trivia Database API  (category = Computers)")
    print("=" * 60)

    url = "https://opentdb.com/api.php"
    params = {"amount": 50, "category": 18, "type": "multiple"}

    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    results = resp.json().get("results", [])

    records = []
    for item in results:
        records.append({
            "question": html_lib.unescape(item["question"]),
            "correct_answer": html_lib.unescape(item["correct_answer"]),
            "incorrect_answers": " | ".join(
                html_lib.unescape(a) for a in item["incorrect_answers"]
            ),
            "category": html_lib.unescape(item["category"]),
            "difficulty": item["difficulty"],
        })

    df = pd.DataFrame(records)

    csv_path = os.path.join(OUTPUT_DIR, "qa_dataset.csv")
    xlsx_path = os.path.join(OUTPUT_DIR, "qa_dataset.xlsx")
    df.to_csv(csv_path, index=False)
    df.to_excel(xlsx_path, index=False)

    print(f"  -> Retrieved {len(df)} Q&A records")
    print(f"  -> Saved to {csv_path}  and  {xlsx_path}")

    report.section_analysis(
        df,
        "PART 1: CSV / Excel Data Collection",
        "Source: Open Trivia Database API  (category = Computers)",
    )
    return df


# --------------------------------------------------------------
# Part 2: HTML / Forum -- Data Science Stack Exchange
# --------------------------------------------------------------

def collect_html_data():
    """Scrape the top-voted questions from Data Science Stack Exchange
    using requests + BeautifulSoup and fall back to the SE API if the
    HTML layout has changed."""

    print("\n" + "=" * 60)
    print("PART 2 -- HTML / Forum Data Collection  (Web Scraping)")
    print("Source : Data Science Stack Exchange")
    print("=" * 60)

    df = _scrape_dsse_html()

    if df is None or df.empty:
        print("  WARNING: HTML scraping yielded no results -- falling back to SE API")
        df = _fetch_dsse_api()

    csv_path = os.path.join(OUTPUT_DIR, "forum_data.csv")
    df.to_csv(csv_path, index=False)
    print(f"  -> Saved {len(df)} forum posts to {csv_path}")

    report.section_analysis(
        df,
        "PART 2: HTML / Forum Data Collection  (Web Scraping)",
        "Source: Data Science Stack Exchange",
    )
    return df


def _scrape_dsse_html():
    """Attempt direct HTML scraping of the questions page."""
    url = "https://datascience.stackexchange.com/questions?tab=votes&pagesize=50"
    headers = {"User-Agent": "Mozilla/5.0 (DSCI-560 Lab2 Educational Project)"}

    try:
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
    except requests.RequestException as exc:
        print(f"  Request failed: {exc}")
        return None

    soup = BeautifulSoup(resp.text, "html.parser")

    containers = (
        soup.select("#questions .s-post-summary")
        or soup.select(".question-summary")
    )

    questions = []
    for c in containers:
        title_el = c.select_one("h3 a") or c.select_one(".question-hyperlink")
        title = title_el.get_text(strip=True) if title_el else ""
        href = title_el.get("href", "") if title_el else ""

        excerpt_el = (
            c.select_one(".s-post-summary--content-excerpt")
            or c.select_one(".excerpt")
        )
        excerpt = excerpt_el.get_text(strip=True) if excerpt_el else ""

        tag_els = c.select(".post-tag") or c.select(".s-tag")
        tags = [t.get_text(strip=True) for t in tag_els]

        stats = c.select(".s-post-summary--stats-item-number")
        votes = stats[0].get_text(strip=True) if len(stats) > 0 else ""
        answers = stats[1].get_text(strip=True) if len(stats) > 1 else ""
        views = stats[2].get_text(strip=True) if len(stats) > 2 else ""

        if title:
            questions.append({
                "title": title,
                "excerpt": excerpt,
                "tags": ", ".join(tags),
                "votes": votes,
                "answers": answers,
                "views": views,
                "url": (
                    f"https://datascience.stackexchange.com{href}"
                    if href.startswith("/") else href
                ),
            })

    return pd.DataFrame(questions) if questions else None


def _fetch_dsse_api():
    """Fallback: use the Stack Exchange public API (no key required)."""
    url = "https://api.stackexchange.com/2.3/questions"
    params = {
        "order": "desc",
        "sort": "votes",
        "site": "datascience",
        "pagesize": 50,
    }
    resp = requests.get(url, params=params, timeout=30)
    resp.raise_for_status()
    items = resp.json().get("items", [])

    records = []
    for q in items:
        records.append({
            "title": html_lib.unescape(q.get("title", "")),
            "excerpt": "",
            "tags": ", ".join(q.get("tags", [])),
            "votes": q.get("score", 0),
            "answers": q.get("answer_count", 0),
            "views": q.get("view_count", 0),
            "url": q.get("link", ""),
        })
    return pd.DataFrame(records)


# --------------------------------------------------------------
# Part 3: PDF -- Text extraction  (+ optional OCR demo)
# --------------------------------------------------------------

def collect_pdf_data():
    """Download the landmark 'Attention Is All You Need' paper from arXiv,
    extract per-page text with pdfplumber, and optionally attempt OCR."""

    print("\n" + "=" * 60)
    print("PART 3 -- PDF Data Collection")
    print("Source : arXiv -- 'Attention Is All You Need' (1706.03762)")
    print("=" * 60)

    pdf_url = "https://arxiv.org/pdf/1706.03762v7"
    pdf_path = os.path.join(OUTPUT_DIR, "attention_paper.pdf")

    headers = {"User-Agent": "DSCI560-Lab2/1.0"}
    resp = requests.get(pdf_url, headers=headers, timeout=60)
    resp.raise_for_status()

    with open(pdf_path, "wb") as f:
        f.write(resp.content)
    print(f"  -> Downloaded PDF ({len(resp.content) / 1024:.0f} KB) to {pdf_path}")

    pages = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                pages.append({
                    "page": i + 1,
                    "text": text.strip(),
                    "chars": len(text),
                    "words": len(text.split()),
                })

    df = pd.DataFrame(pages)
    csv_path = os.path.join(OUTPUT_DIR, "pdf_extracted.csv")
    df.to_csv(csv_path, index=False)

    full_text = "\n\n".join(p["text"] for p in pages)
    txt_path = os.path.join(OUTPUT_DIR, "pdf_full_text.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(full_text)

    total_words = sum(p["words"] for p in pages)
    print(f"  -> Extracted {len(pages)} pages, {total_words} words")
    print(f"  -> Saved to {csv_path}  and  {txt_path}")

    df_display = df.copy()
    df_display["text"] = df_display["text"].str[:120] + " ..."
    report.section_analysis(
        df_display,
        "PART 3: PDF Data Collection",
        "Source: arXiv -- 'Attention Is All You Need' (1706.03762)",
    )

    _attempt_ocr(pdf_path)
    return df


def _attempt_ocr(pdf_path):
    """Best-effort OCR on the first page using pytesseract.
    Gracefully skips if dependencies are missing."""
    try:
        import pytesseract
        from PIL import Image

        print("\n  Attempting OCR with pytesseract on page 1 ...")

        try:
            import fitz  # PyMuPDF
            doc = fitz.open(pdf_path)
            pix = doc[0].get_pixmap(dpi=200)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            doc.close()
        except ImportError:
            from pdf2image import convert_from_path
            img = convert_from_path(pdf_path, first_page=1, last_page=1, dpi=200)[0]

        ocr_text = pytesseract.image_to_string(img)
        ocr_path = os.path.join(OUTPUT_DIR, "ocr_sample.txt")
        with open(ocr_path, "w", encoding="utf-8") as f:
            f.write(ocr_text)
        print(f"  -> OCR extracted {len(ocr_text)} chars  ->  {ocr_path}")

    except ImportError:
        print("  (OCR skipped -- pytesseract or image library not installed)")
    except Exception as exc:
        print(f"  (OCR skipped -- {exc})")


# --------------------------------------------------------------
# Unified dataset
# --------------------------------------------------------------

def create_unified_dataset(csv_df, html_df, pdf_df):
    """Merge all three sources into a single, cleaned CSV."""

    print("\n" + "=" * 60)
    print("UNIFIED DATASET -- Merging all sources")
    print("=" * 60)

    rows = []

    for _, r in csv_df.iterrows():
        rows.append({
            "source": "open_trivia_db",
            "source_type": "csv",
            "content": f"Q: {r['question']}  A: {r['correct_answer']}",
            "metadata": f"{r['category']} | {r['difficulty']}",
        })

    for _, r in html_df.iterrows():
        rows.append({
            "source": "datascience_stackexchange",
            "source_type": "html",
            "content": f"{r.get('title', '')}  {r.get('excerpt', '')}".strip(),
            "metadata": f"Tags: {r.get('tags', '')} | Votes: {r.get('votes', '')}",
        })

    for _, r in pdf_df.iterrows():
        rows.append({
            "source": "arxiv_paper_1706.03762",
            "source_type": "pdf",
            "content": str(r["text"])[:500],
            "metadata": f"Page {r['page']} | {r['words']} words",
        })

    unified = pd.DataFrame(rows)
    unified["content"] = unified["content"].str.strip()
    unified = unified[unified["content"].str.len() > 0]

    out_path = os.path.join(OUTPUT_DIR, "unified_dataset.csv")
    unified.to_csv(out_path, index=False)

    print(f"  -> {len(unified)} records from "
          f"{unified['source_type'].nunique()} source types  ->  {out_path}")

    report.section_analysis(
        unified,
        "UNIFIED DATASET",
        "All sources merged into a single dataset",
    )
    return unified


# --------------------------------------------------------------
# Main
# --------------------------------------------------------------

def main():
    print("=" * 60)
    print("  DSCI-560  Lab 2 -- Data Exploration")
    print("  Domain : University Data Science Study Group")
    print("=" * 60 + "\n")

    setup()

    report.header(
        "DSCI-560 Lab 2 -- Data Exploration Output Report",
        "Domain: University Data Science Study Group",
    )

    csv_df = collect_csv_data()
    html_df = collect_html_data()
    pdf_df = collect_pdf_data()

    unified = create_unified_dataset(csv_df, html_df, pdf_df)

    # --- write the formatted report file ---
    report.header("OUTPUT FILES")
    for fname in sorted(os.listdir(OUTPUT_DIR)):
        fpath = os.path.join(OUTPUT_DIR, fname)
        size_kb = os.path.getsize(fpath) / 1024
        report.w(f"    {fname:<35s} {size_kb:>8.1f} KB")
    report.save(REPORT_PATH)

    print("\n" + "=" * 60)
    print("ALL DONE!")
    print("=" * 60)
    print(f"\n  For detailed, readable output see:  {REPORT_PATH}")
    print(f"  All data files are in the '{OUTPUT_DIR}/' directory.\n")


if __name__ == "__main__":
    main()
