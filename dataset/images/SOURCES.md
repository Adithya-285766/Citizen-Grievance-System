# Image dataset sources and licences

Images are public dataset images, **not real citizen submissions**.

| Source | Category | Licence | Read OK | Corrupt/tiny | Near-duplicates removed | Outliers removed |
|---|---|---|---|---|---|---|
| Arpitraj01/Pothole_classification | Road/Pothole | MIT | 386 | 0 | 0 | 0 |
| Ryukijano/Pothole-detection-Yolov8 | Road/Pothole | OpenRAIL | 300 | 0 | 16 | 0 |
| Akhila-9849/Garbage_Bin_overflow_images | Garbage | CC BY 4.0 | 380 | 0 | 7 | 0 |
| Shynuaa/Street-garbage | Garbage | MIT | 300 | 0 | 5 | 0 |
| mehmetkeremturkcan/traffic-lights-of-new-york | Traffic Signal | MIT (TLoNY, Unsplash photos) | 600 | 0 | 19 | 0 |
| wikimedia-commons/Streetlight | Streetlight | Wikimedia Commons, per-file free licence | 410 | 0 | 3 | 73 |
| wikimedia-commons/Fallen_Tree | Fallen Tree | Wikimedia Commons, per-file free licence | 403 | 0 | 1 | 72 |
| wikimedia-commons/Drainage | Drainage | Wikimedia Commons, per-file free licence | 337 | 0 | 1 | 60 |
| wikimedia-commons/Water_Leakage | Water Leakage/Supply | Wikimedia Commons, per-file free licence | 378 | 0 | 1 | 67 |
| wikimedia-commons/Electrical_Hazard | Electrical Hazard | Wikimedia Commons, per-file free licence | 394 | 0 | 17 | 70 |

## Final class counts (after dedup, capping and group split)

| Category | train | val | test | total |
|---|---|---|---|---|
| Drainage | 236 | 50 | 50 | 336 |
| Electrical Hazard | 264 | 57 | 56 | 377 |
| Fallen Tree | 282 | 60 | 60 | 402 |
| Garbage | 420 | 127 | 53 | 600 |
| Road/Pothole | 420 | 90 | 90 | 600 |
| Streetlight | 285 | 61 | 61 | 407 |
| Traffic Signal | 407 | 90 | 84 | 581 |
| Water Leakage/Supply | 264 | 57 | 56 | 377 |

Wikimedia Commons photos: only CC0 / public domain / CC BY / CC BY-SA files; author, licence and source page of every photo are listed in dataset/images/commons_attribution.csv. Commons sources are cleaned by a title filter (satellite/map/drawing) and an embedding outlier filter (least typical 15 % per class).

Text-only category (no image class): Other.