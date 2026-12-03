"""
MedAssist AI - dataset downloader (Group 38)

Downloads the five datasets used in the project and saves them as clean CSV files:

    data/raw/medquad.csv            MedQuAD (GitHub)                 knowledge base
    data/raw/medmcqa_<split>.csv    MedMCQA (Hugging Face)           knowledge base
    data/raw/healthcaremagic.csv    HealthCareMagic-100k (HF)        knowledge base
    data/raw/icliniq.csv            iCliniq (HF)                     held-out test pool
    data/raw/nhs_pages.csv          NHS website content (API v2)     knowledge base (UK)

Usage
    python download_datasets.py                       # everything except NHS
    python download_datasets.py --only medquad icliniq
    python download_datasets.py --only nhs --nhs-env prod      # needs NHS_API_KEY

The NHS step needs an API key from the NHS developer portal, set as an
environment variable called NHS_API_KEY. Use --nhs-env sandbox to test the code
without a key (the sandbox only returns a few sample pages).
"""

import argparse
import html
import io
import json
import os
import re
import sys
import time
import zipfile
from datetime import date, datetime
from pathlib import Path
import xml.etree.ElementTree as ET

import pandas as pd
import requests

RAW = Path("data/raw")
LOG_FILE = RAW / "download_log.json"
TODAY = date.today().isoformat()

# --------------------------------------------------------------------------- helpers

def log(msg):
    print(f"[{datetime.now():%H:%M:%S}] {msg}", flush=True)


def save_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    log(f"  saved {len(df):,} rows -> {path}")


def clean_html(text):
    """Strip HTML tags and tidy whitespace."""
    if not isinstance(text, str):
        return ""
    text = re.sub(r"<(br|/p|/li|/h\d)[^>]*>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s*\n+", "\n", text)
    return text.strip()


def update_log(name, info):
    data = {}
    if LOG_FILE.exists():
        data = json.loads(LOG_FILE.read_text())
    data[name] = {"downloaded_on": TODAY, **info}
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    LOG_FILE.write_text(json.dumps(data, indent=2))


# --------------------------------------------------------------------------- MedQuAD

MEDQUAD_ZIPS = [
    "https://github.com/abachaa/MedQuAD/archive/refs/heads/master.zip",
    "https://github.com/abachaa/MedQuAD/archive/refs/heads/main.zip",
]


def download_medquad():
    log("MedQuAD: downloading from GitHub ...")
    content = None
    for url in MEDQUAD_ZIPS:
        r = requests.get(url, timeout=120)
        if r.status_code == 200:
            content = r.content
            break
    if content is None:
        raise RuntimeError("Could not download MedQuAD from GitHub.")

    rows = []
    with zipfile.ZipFile(io.BytesIO(content)) as z:
        xml_files = [n for n in z.namelist() if n.lower().endswith(".xml")]
        log(f"  parsing {len(xml_files):,} XML files ...")
        for name in xml_files:
            folder = name.split("/")[1] if name.count("/") >= 2 else ""
            try:
                root = ET.fromstring(z.read(name))
            except ET.ParseError:
                continue
            doc_id = root.get("id", "")
            source = root.get("source", "")
            url = root.get("url", "")
            focus = (root.findtext("Focus") or "").strip()
            for pair in root.iter("QAPair"):
                q = pair.find("Question")
                a = pair.find("Answer")
                question = (q.text or "").strip() if q is not None else ""
                answer = (a.text or "").strip() if a is not None else ""
                rows.append({
                    "doc_id": doc_id,
                    "pair_id": pair.get("pid", ""),
                    "folder": folder,
                    "source": source,
                    "focus": focus,
                    "qtype": q.get("qtype", "") if q is not None else "",
                    "question": question,
                    "answer": answer,
                    "has_answer": bool(answer),
                    "url": url,
                })

    df = pd.DataFrame(rows)
    save_csv(df, RAW / "medquad.csv")
    n_ans = int(df["has_answer"].sum())
    log(f"  {len(df):,} pairs in total, {n_ans:,} with answers "
        f"(answers in some MedlinePlus subsets were removed by the authors for copyright reasons)")
    update_log("medquad", {"source": MEDQUAD_ZIPS[0], "pairs": len(df), "with_answers": n_ans})


# --------------------------------------------------------------------------- Hugging Face datasets

def load_hf(repo):
    from datasets import load_dataset  # imported here so other steps work without it
    log(f"  loading {repo} from Hugging Face ...")
    return load_dataset(repo)


def download_medmcqa():
    log("MedMCQA: downloading ...")
    ds = load_hf("openlifescienceai/medmcqa")
    counts = {}
    for split in ds:
        df = ds[split].to_pandas()
        save_csv(df, RAW / f"medmcqa_{split}.csv")
        counts[split] = len(df)
    log("  note: the test split has no public answers, so only train and validation are useful")
    update_log("medmcqa", {"source": "https://huggingface.co/datasets/openlifescienceai/medmcqa", "rows": counts})


def download_healthcaremagic():
    log("HealthCareMagic-100k: downloading ...")
    ds = load_hf("lavita/ChatDoctor-HealthCareMagic-100k")
    df = ds["train"].to_pandas()
    # columns are instruction / input / output: input = patient question, output = doctor reply
    df = df.rename(columns={"input": "question", "output": "answer"})
    save_csv(df, RAW / "healthcaremagic.csv")
    update_log("healthcaremagic", {"source": "https://huggingface.co/datasets/lavita/ChatDoctor-HealthCareMagic-100k", "rows": len(df)})


def download_icliniq():
    log("iCliniq: downloading (held out for testing - never index this) ...")
    ds = load_hf("lavita/ChatDoctor-iCliniq")
    df = ds["train"].to_pandas()
    df = df.rename(columns={"input": "question", "answer_icliniq": "answer"})
    save_csv(df, RAW / "icliniq.csv")
    update_log("icliniq", {"source": "https://huggingface.co/datasets/lavita/ChatDoctor-iCliniq", "rows": len(df)})


# --------------------------------------------------------------------------- NHS website content API v2

NHS_BASES = {
    "sandbox": "https://sandbox.api.service.nhs.uk/nhs-website-content",
    "int": "https://int.api.service.nhs.uk/nhs-website-content",
    "prod": "https://api.service.nhs.uk/nhs-website-content",
}


def nhs_get(session, url, params=None, tries=4):
    for attempt in range(tries):
        r = session.get(url, params=params, timeout=60)
        if r.status_code == 429:           # rate limited: wait and retry
            time.sleep(2 ** attempt)
            continue
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"NHS API kept rate-limiting: {url}")


def walk_text(node, heading, out):
    """Collect (section heading, text) pairs from the nested NHS JSON."""
    if isinstance(node, dict):
        h = node.get("headline") or node.get("name") or heading
        if isinstance(node.get("text"), str):
            t = clean_html(node["text"])
            if t:
                out.append((h, t))
        for key in ("mainEntityOfPage", "hasPart"):
            if key in node:
                walk_text(node[key], h, out)
    elif isinstance(node, list):
        for item in node:
            walk_text(item, heading, out)


def download_nhs(env, sections, delay):
    key = os.environ.get("NHS_API_KEY", "")
    if env != "sandbox" and not key:
        log("NHS: skipped - set NHS_API_KEY first (or use --nhs-env sandbox to test).")
        return
    base = NHS_BASES[env]
    s = requests.Session()
    s.headers.update({"Content-Type": "application/json"})
    if key:
        s.headers["apikey"] = key

    raw_dir = RAW / "nhs_json"
    rows, page_counts = [], {}
    for section in sections:
        log(f"NHS: listing {section} pages ({env}) ...")
        links, page = [], 1
        while True:
            data = nhs_get(s, f"{base}/{section}/", params={"page": page})
            items = (data or {}).get("significantLink", [])
            if not items:
                break
            links.extend(items)
            page += 1
            time.sleep(delay)
            if env == "sandbox":          # sandbox only mocks the first page
                break
        log(f"  found {len(links):,} {section} pages")
        page_counts[section] = len(links)

        for i, link in enumerate(links, 1):
            url = link.get("url", "")
            slug = url.rstrip("/").split("/")[-1]
            out_file = raw_dir / section / f"{slug}.json"
            if out_file.exists():          # resume support
                page_json = json.loads(out_file.read_text())
            else:
                page_json = nhs_get(s, url, params={"modules": "true"})
                if page_json is None:
                    continue
                out_file.parent.mkdir(parents=True, exist_ok=True)
                out_file.write_text(json.dumps(page_json))
                time.sleep(delay)
            parts = []
            walk_text(page_json, page_json.get("name", slug), parts)
            for heading, text in parts:
                rows.append({
                    "section": section,
                    "slug": slug,
                    "title": page_json.get("name", slug),
                    "heading": heading,
                    "text": text,
                    "url": page_json.get("url", url),
                    "date_modified": page_json.get("dateModified", ""),
                })
            if i % 100 == 0:
                log(f"  {i:,}/{len(links):,} pages done")

    df = pd.DataFrame(rows).drop_duplicates(subset=["slug", "heading", "text"])
    save_csv(df, RAW / "nhs_pages.csv")
    update_log("nhs", {"source": base, "environment": env, "pages": page_counts, "text_rows": len(df),
                       "note": "Content frozen on this date; NHS website content is used under the NHS API terms."})


# --------------------------------------------------------------------------- main

STEPS = {
    "medquad": download_medquad,
    "medmcqa": download_medmcqa,
    "healthcaremagic": download_healthcaremagic,
    "icliniq": download_icliniq,
}


def main():
    p = argparse.ArgumentParser(description="Download the MedAssist AI datasets.")
    p.add_argument("--only", nargs="+", choices=list(STEPS) + ["nhs"],
                   help="download only these datasets (default: all except nhs)")
    p.add_argument("--nhs-env", choices=list(NHS_BASES), default="prod")
    p.add_argument("--nhs-sections", nargs="+", default=["conditions", "medicines"])
    p.add_argument("--nhs-delay", type=float, default=0.25, help="seconds between NHS API calls")
    args = p.parse_args()

    todo = args.only or list(STEPS)
    RAW.mkdir(parents=True, exist_ok=True)
    failed = []
    for name in todo:
        try:
            if name == "nhs":
                download_nhs(args.nhs_env, args.nhs_sections, args.nhs_delay)
            else:
                STEPS[name]()
        except Exception as e:  # keep going so one failure does not stop the rest
            log(f"!! {name} failed: {e}")
            failed.append(name)

    log("Done." if not failed else f"Finished with errors in: {', '.join(failed)}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
