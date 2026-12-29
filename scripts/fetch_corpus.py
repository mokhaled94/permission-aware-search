"""Download medical imaging abstracts from PubMed into data/corpus.jsonl."""

import argparse
import json
import time
from pathlib import Path

import httpx
from defusedxml import ElementTree

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TERM = (
    '("diagnostic imaging"[MeSH Terms]) AND hasabstract[text] AND english[lang] '
    'AND ("{start}"[dp] : "{end}"[dp])'
)


def get(client: httpx.Client, path: str, **params) -> httpx.Response:
    """NCBI allows three requests a second without a key, and sometimes fails briefly."""
    for attempt in range(6):
        time.sleep(0.4 if attempt == 0 else 2**attempt)
        try:
            r = client.get(f"{BASE}/{path}", params={"db": "pubmed", **params})
            if r.status_code == 200:
                return r
        except httpx.TransportError:
            pass
    raise SystemExit(f"PubMed did not answer {path}")


def parse(xml: bytes):
    for art in ElementTree.fromstring(xml).iter("PubmedArticle"):
        title = "".join(art.find(".//ArticleTitle").itertext()).strip()
        parts = art.findall(".//Abstract/AbstractText")
        abstract = " ".join("".join(p.itertext()).strip() for p in parts)
        year = art.findtext(".//PubDate/Year") or (art.findtext(".//PubDate/MedlineDate") or "")[:4]
        if title and abstract and year.isdigit():
            yield {
                "pmid": art.findtext(".//PMID"),
                "title": title,
                "abstract": abstract,
                "year": int(year),
                "journal": art.findtext(".//Journal/ISOAbbreviation") or "",
            }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--per-year", type=int, default=3000)
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2016, 2026)))
    ap.add_argument("--out", type=Path, default=Path("data/corpus.jsonl"))
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    seen = set()
    with httpx.Client(timeout=120) as client, args.out.open("w") as f:
        for year in args.years:
            term = TERM.format(start=year, end=year)
            r = get(client, "esearch.fcgi", term=term, retmax=args.per_year, retmode="json")
            ids = r.json()["esearchresult"]["idlist"]
            for i in range(0, len(ids), 200):
                r = get(client, "efetch.fcgi", id=",".join(ids[i : i + 200]), retmode="xml")
                for doc in parse(r.content):
                    if doc["pmid"] not in seen:
                        seen.add(doc["pmid"])
                        f.write(json.dumps(doc) + "\n")
            print(year, len(seen), flush=True)


if __name__ == "__main__":
    main()
