"""Download and prepare the civic-issue IMAGE dataset (Objective O3).

Only public datasets with an explicit licence are used. Each source is mapped to
one of our complaint categories. Categories without a usable public dataset
(Drainage, Water Leakage/Supply, Streetlight, Fallen Tree, Electrical Hazard,
Other) are NOT included in the image model; they are classified from text only
(design doc Section 21.3, fusion mode TEXT_ONLY_IMAGE_NA).

Pipeline
  1. download selected files from Hugging Face Hub (no login needed)
  2. decode-check every file with OpenCV (corrupted files dropped)
  3. exact + near-duplicate removal with a 64-bit difference hash (dHash)
  4. group near-identical photos / video frames / Roboflow augmentations together
  5. cap each class (CPU training budget), resize to 224x224, save JPEG
  6. stratified GROUP split 70/15/15 so near-identical photos never cross splits
  7. write dataset/images/manifest.csv and dataset/images/SOURCES.md

Usage:  python training/prepare_image_dataset.py
"""
import csv
import os
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "dataset" / "images" / "raw"
OUT = ROOT / "dataset" / "images" / "processed"
MANIFEST = ROOT / "dataset" / "images" / "manifest.csv"
SEED = 42
MAX_PER_CLASS = 600
IMG_SIZE = 224

# (repo_id, allow_patterns, category, licence, max images taken from this source)
SOURCES = [
    ("Arpitraj01/Pothole_classification", ["datasets/**/*.jp*g", "datasets/**/*.png"],
     "Road/Pothole", "MIT", 400),
    ("Ryukijano/Pothole-detection-Yolov8", ["*/images/*"],
     "Road/Pothole", "OpenRAIL", 300),
    ("Akhila-9849/Garbage_Bin_overflow_images", ["*.jpg"],
     "Garbage", "CC BY 4.0", 380),
    ("Shynuaa/Street-garbage", ["coco/*/images/*"],
     "Garbage", "MIT", 300),
    # Traffic signals: TLoNY (Unsplash photos, YOLO boxes) -> crops around each signal.
    # NOTE: yin30lei/day_and_night_traffic_lights was inspected and REJECTED - most
    # images are wide road scenes where no signal is visible (invalid labels).
    ("mehmetkeremturkcan/traffic-lights-of-new-york", ["tlony.zip"],
     "Traffic Signal", "MIT (TLoNY, Unsplash photos)", 600),
]
TLONY = "mehmetkeremturkcan/traffic-lights-of-new-york"
TLONY_CROPS_PER_PHOTO = 4

IMG_EXT = {".jpg", ".jpeg", ".png"}


def download():
    """Download a seeded random subset (1.4 x cap) of each source; already
    downloaded files are reused."""
    from fnmatch import fnmatch
    from huggingface_hub import HfApi, snapshot_download
    api = HfApi()
    rng = random.Random(SEED)
    for repo, patterns, _cat, _lic, cap in SOURCES:
        target = RAW / repo.replace("/", "__")
        if repo == TLONY:
            make_tlony_crops(target)
            continue
        files = sorted(f for f in api.list_repo_files(repo, repo_type="dataset")
                       if any(fnmatch(f, p) for p in patterns) and Path(f).suffix.lower() in IMG_EXT)
        rng.shuffle(files)
        wanted = files[: int(cap * 1.4)]
        print(f"[download] {repo}: {len(wanted)} of {len(files)} images -> {target}", flush=True)
        snapshot_download(repo_id=repo, repo_type="dataset", allow_patterns=wanted,
                          local_dir=str(target), max_workers=16)


def make_tlony_crops(target):
    """Download/extract TLoNY and cut a context crop around each annotated signal
    (box enlarged 4x, square, >= 128 px) plus the full photo."""
    import zipfile
    from huggingface_hub import hf_hub_download
    out = target / "crops"
    if out.exists() and any(out.glob("*__crop*.jpg")):
        return
    z = hf_hub_download(TLONY, "tlony.zip", repo_type="dataset", local_dir=str(target))
    ex = target / "extracted"
    if not ex.exists():
        zipfile.ZipFile(z).extractall(ex)
    out.mkdir(parents=True, exist_ok=True)
    n = 0
    for img_p in sorted(ex.rglob("images/*/*.jpg")):
        lab = img_p.parent.parent.parent / "labels" / img_p.parent.name / (img_p.stem + ".txt")
        img = cv2.imread(str(img_p))
        if img is None:
            continue
        H, W = img.shape[:2]
        cv2.imwrite(str(out / f"{img_p.stem}__full.jpg"), img)
        boxes = []
        if lab.exists():
            for line in lab.read_text().splitlines():
                parts = line.split()
                if len(parts) == 5:
                    _, cx, cy, bw, bh = map(float, parts)
                    boxes.append((cx * W, cy * H, bw * W, bh * H))
        boxes.sort(key=lambda b: b[2] * b[3], reverse=True)
        for k, (cx, cy, bw, bh) in enumerate(boxes[:TLONY_CROPS_PER_PHOTO]):
            side = max(128, 4 * max(bw, bh))
            x1, y1 = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
            x2, y2 = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
            if x2 - x1 < 64 or y2 - y1 < 64:
                continue
            cv2.imwrite(str(out / f"{img_p.stem}__crop{k}.jpg"), img[y1:y2, x1:x2])
            n += 1
    print(f"[tlony] wrote {n} crops", flush=True)


def dhash(img, size=8):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return int("".join("1" if b else "0" for b in bits), 2)


def group_key(path: Path) -> str:
    """Files that come from the same original photo / video share a key."""
    name = path.stem
    name = re.sub(r"__(crop\d+|full)$", "", name)           # TLoNY crops of one photo
    name = re.sub(r"\.rf\.[0-9a-f]+$", "", name)          # Roboflow augmentation suffix
    name = re.sub(r"_(jpg|jpeg|png)$", "", name)
    m = re.match(r"(.+?)_mp4-\d+", name)                   # frames of one video
    if m:
        return m.group(1)
    m = re.match(r"(.+?)_mov-\d+", name)
    if m:
        return m.group(1)
    return name


class UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def collect():
    rng = random.Random(SEED)
    items = []  # dicts
    stats = defaultdict(lambda: defaultdict(int))
    for repo, _, category, licence, cap in SOURCES:
        src_dir = RAW / repo.replace("/", "__")
        if repo == TLONY:
            src_dir = src_dir / "crops"
        files = sorted(p for p in src_dir.rglob("*") if p.suffix.lower() in IMG_EXT)
        rng.shuffle(files)
        taken = 0
        for f in files:
            if taken >= cap:
                break
            img = cv2.imread(str(f))
            if img is None or img.shape[0] < 64 or img.shape[1] < 64:
                stats[repo]["corrupt_or_tiny"] += 1
                continue
            items.append(dict(path=f, img=None, category=category, source=repo, licence=licence,
                              hash=dhash(img), group=f"{repo}:{group_key(f)}"))
            taken += 1
        stats[repo]["read_ok"] = taken
    return items, stats


def dedupe_and_group(items, stats):
    # exact/near duplicates: hamming distance <= 4 -> drop later copies
    # similar (<= 10) -> same group so they stay in the same split
    keep, hashes = [], []
    uf = UnionFind()
    for it in items:
        h = it["hash"]
        dup = False
        for j, (h2, g2) in enumerate(hashes):
            d = bin(h ^ h2).count("1")
            if d <= 4:
                dup = True
                break
            if d <= 10:
                uf.union(it["group"], g2)
        if dup:
            stats[it["source"]]["near_duplicate_removed"] += 1
            continue
        hashes.append((h, it["group"]))
        keep.append(it)
    for it in keep:
        it["group"] = uf.find(it["group"])
    return keep


def split_groups(items):
    rng = random.Random(SEED)
    by_cls = defaultdict(list)
    for it in items:
        by_cls[it["category"]].append(it)
    out = []
    for cls, lst in by_cls.items():
        # cap per class, sampling whole groups
        groups = defaultdict(list)
        for it in lst:
            groups[it["group"]].append(it)
        keys = sorted(groups)
        rng.shuffle(keys)
        chosen, n = [], 0
        for k in keys:
            if n >= MAX_PER_CLASS:
                break
            chosen.append(k)
            n += len(groups[k])
        total = sum(len(groups[k]) for k in chosen)
        acc = 0
        for k in chosen:
            frac = acc / total
            split = "train" if frac < 0.70 else ("val" if frac < 0.85 else "test")
            for it in groups[k]:
                it["split"] = split
                out.append(it)
            acc += len(groups[k])
    return out


def save(items):
    if OUT.exists():
        for p in OUT.rglob("*.jpg"):
            p.unlink()
    rows = []
    counters = defaultdict(int)
    for it in items:
        cls_dir = it["category"].replace("/", "_")
        d = OUT / it["split"] / cls_dir
        d.mkdir(parents=True, exist_ok=True)
        counters[cls_dir] += 1
        fname = f"{cls_dir.lower()}_{counters[cls_dir]:05d}.jpg"
        img = cv2.imread(str(it["path"]))
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(d / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append(dict(file=f"{it['split']}/{cls_dir}/{fname}", category=it["category"],
                         split=it["split"], source=it["source"], licence=it["licence"],
                         group=it["group"], original=str(it["path"].relative_to(RAW))))
    with open(MANIFEST, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def write_sources(rows, stats):
    counts = defaultdict(lambda: defaultdict(int))
    for r in rows:
        counts[r["category"]][r["split"]] += 1
    lines = ["# Image dataset sources and licences", "",
             "Images are public dataset images, **not real citizen submissions**.", "",
             "| Source (Hugging Face) | Category | Licence | Read OK | Corrupt/tiny | Near-duplicates removed |",
             "|---|---|---|---|---|---|"]
    for repo, _, cat, lic, _ in SOURCES:
        s = stats[repo]
        lines.append(f"| {repo} | {cat} | {lic} | {s['read_ok']} | {s['corrupt_or_tiny']} | {s['near_duplicate_removed']} |")
    lines += ["", "## Final class counts (after dedup, capping and group split)", "",
              "| Category | train | val | test | total |", "|---|---|---|---|---|"]
    for cat in sorted(counts):
        c = counts[cat]
        lines.append(f"| {cat} | {c['train']} | {c['val']} | {c['test']} | {sum(c.values())} |")
    lines += ["", "Categories without a licence-clear public image dataset (text-only): "
              "Drainage, Water Leakage/Supply, Streetlight, Fallen Tree, Electrical Hazard, Other."]
    (ROOT / "dataset" / "images" / "SOURCES.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    if "--skip-download" not in sys.argv:
        download()
    items, stats = collect()
    print(f"collected {len(items)} readable images")
    items = dedupe_and_group(items, stats)
    items = split_groups(items)
    rows = save(items)
    write_sources(rows, stats)
