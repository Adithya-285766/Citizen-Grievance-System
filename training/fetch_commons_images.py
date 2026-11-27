"""Collect freely-licensed civic-issue photos from Wikimedia Commons for the image
categories that have no usable Hugging Face dataset (v2 extension of Objective O3):

    Streetlight, Drainage, Electrical Hazard, Fallen Tree, Water Leakage/Supply

* Sources: Commons categories (crawled to a small depth) + Commons file search.
* Licence filter: only CC0 / Public domain / CC BY / CC BY-SA (no NC, no ND, no
  fair-use).  Author, licence and source page of EVERY image are written to
  dataset/images/commons_attribution.csv (required for CC BY / BY-SA).
* Images are downloaded as 512-px thumbnails into dataset/images/raw/wikimedia-commons__<class>/.
* Polite crawling: identifying User-Agent, <= 1 API request/second, retries on HTTP 429.

These are public photos, NOT real citizen submissions.

Usage:  python training/fetch_commons_images.py      (then: python training/prepare_image_dataset.py)
"""
import csv
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "images" / "raw"
ATTRIB = ROOT / "dataset" / "images" / "commons_attribution.csv"
API = "https://commons.wikimedia.org/w/api.php"
UA = {"User-Agent": "CivicResolve-dataset-builder/1.0 (educational research script; python-urllib)"}
TARGET = 520        # images per class to collect (before dedup / capping)
THUMB = 512

PLAN = {
    "Streetlight": {
        "categories": ["Street lights in India", "Damaged street lights", "Street lights"],
        "search": ["street light pole road", "streetlight India", "broken street light", "street lamp night road",
                   "lamp post street", "street lights road night"]},
    "Fallen Tree": {
        "categories": ["Fallen trees", "Uprooted trees", "Windthrow", "Fallen trees in India"],
        "search": ["fallen tree road", "tree fell on car", "uprooted tree storm", "fallen tree street",
                   "tree blocking road storm", "storm damage fallen tree"]},
    "Drainage": {
        "categories": ["Storm drains", "Drains in India", "Flooded streets"],
        "search": ["storm drain grate street", "flooded street rain", "blocked drain street", "waterlogged road",
                   "open sewer street", "drain cover road", "street flooding rain water", "clogged storm drain"]},
    "Water Leakage/Supply": {
        "categories": ["Water leakage", "Pipe bursts", "Water main breaks"],
        "search": ["water pipe leak", "burst water pipe", "water main break street", "leaking water pipe",
                   "water leak road", "broken water pipe"]},
    "Electrical Hazard": {
        "categories": ["Downed power lines", "Damaged utility poles", "Overhead power lines in India",
                       "Utility poles in India"],
        "search": ["tangled electric wires pole", "electric wires India street", "downed power line",
                   "messy electrical wires", "broken electric pole", "overhead wires mess India"]},
}
LICENCE_OK = re.compile(r"^(cc0|public domain|pd|cc by(-sa)? ?[0-9.]*( [a-z]+)?$|cc-by(-sa)?-[0-9.]+)", re.I)
LICENCE_BAD = re.compile(r"nc|nd|fair use|non-commercial|noderiv", re.I)
# satellite / space / aerial / map imagery is never a citizen-style photo
TITLE_BAD = re.compile(r"\bISS\d|\bNOAA\b|\bNASA\b|Landsat|Sentinel|satellite|aerial|\bmap\b|diagram|\blogo\b|"
                       r"\bicon\b|\.svg|drawing|painting|illustration|\bstamp\b", re.I)

_last = [0.0]


def api(**params):
    params.update(format="json", formatversion="2")
    body = urllib.parse.urlencode(params).encode()   # POST: long title lists do not hit URI limits
    for attempt in range(6):
        wait = 1.0 - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait)
        _last[0] = time.time()
        try:
            req = urllib.request.Request(API, data=body, headers={**UA, "Content-Type": "application/x-www-form-urlencoded"})
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code in (429, 503):
                time.sleep(15 * (attempt + 1))
                continue
            raise
        except urllib.error.URLError:
            time.sleep(5)
    return {}


def category_files(cat, depth=1, seen=None, limit=400):
    seen = seen if seen is not None else set()
    if cat in seen or limit <= 0:
        return []
    seen.add(cat)
    files, subcats, cont = [], [], {}
    while True:
        r = api(action="query", list="categorymembers", cmtitle="Category:" + cat, cmtype="file|subcat",
                cmlimit="200", **cont)
        for m in r.get("query", {}).get("categorymembers", []):
            (subcats if m["ns"] == 14 else files).append(m["title"])
        if "continue" not in r or len(files) >= limit:
            break
        cont = r["continue"]
    if depth > 0:
        for sc in subcats:
            if len(files) >= limit:
                break
            files += category_files(sc.split(":", 1)[1], depth - 1, seen, limit - len(files))
    return files


def search_files(query, n=150):
    r = api(action="query", list="search", srsearch=f"{query} filetype:bitmap", srnamespace="6", srlimit=str(n))
    return [m["title"] for m in r.get("query", {}).get("search", [])]


def image_info(titles):
    out = {}
    for i in range(0, len(titles), 40):
        r = api(action="query", prop="imageinfo", titles="|".join(titles[i:i + 40]),
                iiprop="url|extmetadata|mime|size", iiurlwidth=str(THUMB))
        for p in r.get("query", {}).get("pages", []):
            ii = (p.get("imageinfo") or [None])[0]
            if ii:
                out[p["title"]] = ii
    return out


def clean(html):
    return re.sub(r"<[^>]+>", "", html or "").strip()[:150]


def download(url, dest):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as r:
                dest.write_bytes(r.read())
            return True
        except urllib.error.HTTPError as e:
            if e.code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            return False
        except Exception:
            time.sleep(2)
    return False


def main():
    from concurrent.futures import ThreadPoolExecutor
    RAW.mkdir(parents=True, exist_ok=True)
    rows = []
    for cls, plan in PLAN.items():
        slug = cls.split("/")[0].replace(" ", "_")
        out = RAW / f"wikimedia-commons__{slug}"
        out.mkdir(parents=True, exist_ok=True)
        done_csv = out / "_attribution.csv"
        if done_csv.exists():               # class already collected - reuse
            with open(done_csv, encoding="utf-8") as f:
                rows += list(csv.DictReader(f))
            print(f"[{cls}] reusing {done_csv.name}", flush=True)
            continue
        titles = []
        for c in plan["categories"]:
            titles += category_files(c)
        for q in plan["search"]:
            titles += search_files(q)
        titles = list(dict.fromkeys(t for t in titles if re.search(r"\.(jpe?g|png)$", t, re.I)))
        print(f"[{cls}] {len(titles)} candidate files", flush=True)
        info = image_info(titles)
        kept, todo, cls_rows = 0, [], []
        for t, ii in info.items():
            if kept >= TARGET:
                break
            meta = ii.get("extmetadata", {})
            lic = clean(meta.get("LicenseShortName", {}).get("value", ""))
            if not lic or LICENCE_BAD.search(lic) or not LICENCE_OK.search(lic):
                continue
            if TITLE_BAD.search(t):
                continue
            if ii.get("mime") not in ("image/jpeg", "image/png") or min(ii.get("width", 0), ii.get("height", 0)) < 200:
                continue
            fname = re.sub(r"[^A-Za-z0-9._-]+", "_", t.split(":", 1)[1])[:120]
            dest = out / (Path(fname).stem + ".jpg")
            todo.append((ii["thumburl"], dest))
            kept += 1
            cls_rows.append({"category": cls, "file": f"{out.name}/{dest.name}", "title": t, "licence": lic,
                             "author": clean(meta.get("Artist", {}).get("value", "")),
                             "source": ii.get("descriptionurl", "")})
        need = [(u, d) for u, d in todo if not d.exists()]
        with ThreadPoolExecutor(max_workers=6) as ex:
            ok = list(ex.map(lambda a: download(*a), need))
        failed = {d.name for (u, d), good in zip(need, ok) if not good}
        cls_rows = [r for r in cls_rows if Path(r["file"]).name not in failed]
        keep_names = {Path(r["file"]).name for r in cls_rows}
        for f in out.glob("*.jpg"):          # only images with recorded attribution are used
            if f.name not in keep_names:
                f.unlink()
        with open(done_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["category", "file", "title", "licence", "author", "source"])
            w.writeheader()
            w.writerows(cls_rows)
        rows += cls_rows
        print(f"[{cls}] kept {len(cls_rows)} freely-licensed images", flush=True)
    with open(ATTRIB, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["category", "file", "title", "licence", "author", "source"])
        w.writeheader()
        w.writerows(rows)
    print("attribution ->", ATTRIB)


if __name__ == "__main__":
    main()
