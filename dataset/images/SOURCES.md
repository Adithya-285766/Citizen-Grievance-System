# Image dataset sources and licences

Images are public dataset images, **not real citizen submissions**.

| Source (Hugging Face) | Category | Licence | Read OK | Corrupt/tiny | Near-duplicates removed |
|---|---|---|---|---|---|
| Arpitraj01/Pothole_classification | Road/Pothole | MIT | 386 | 0 | 0 |
| Ryukijano/Pothole-detection-Yolov8 | Road/Pothole | OpenRAIL | 300 | 0 | 16 |
| Akhila-9849/Garbage_Bin_overflow_images | Garbage | CC BY 4.0 | 380 | 0 | 7 |
| Shynuaa/Street-garbage | Garbage | MIT | 300 | 0 | 5 |
| mehmetkeremturkcan/traffic-lights-of-new-york | Traffic Signal | MIT (TLoNY, Unsplash photos) | 600 | 0 | 19 |

## Final class counts (after dedup, capping and group split)

| Category | train | val | test | total |
|---|---|---|---|---|
| Garbage | 420 | 90 | 90 | 600 |
| Road/Pothole | 420 | 90 | 90 | 600 |
| Traffic Signal | 408 | 86 | 87 | 581 |

Categories without a licence-clear public image dataset (text-only): Drainage, Water Leakage/Supply, Streetlight, Fallen Tree, Electrical Hazard, Other.