# AI-Powered Citizen Grievance Management System

**BMS College of Engineering, Bengaluru · Dept. of AIML · Mini Project (2 credits)**
Base paper: Snowfa et al., *"Smart Complaint Routing Systems for Public Issues Using Multimodal Artificial Intelligence"*, IEEE I3CTCON 2026.

A working local prototype in which citizens submit complaints (text, optional photo, location). A text model and an image model classify the complaint, **weighted late fusion** combines them, and then the system assigns a **priority**, flags **possible duplicates**, **routes** the complaint to a simulated department and officer, tracks the **lifecycle**, and **escalates** overdue complaints against simulated SLAs. There are citizen, officer and admin dashboards.

> This is a **simulated** municipal grievance prototype. It is **not** connected to BBMP, BESCOM or any government system. Departments, SLA hours and demo data are project-defined for demonstration.

---

## 1. Architecture

The code follows the design document (Review 1, Part C): three tiers in one modular Flask program.

```
Browser (Jinja2 + Bootstrap 5 + Chart.js)
   │  HTTP (forms, CSRF)            JSON (/api/stats, /api/ai/*)
   ▼
Flask app (app/)  ── auth.py (Flask-Login, RBAC) · routes_citizen/officer/admin/api.py
   │
   ├── M2 Multimodal AI   services/text_model.py   TF-IDF + Logistic Regression → pT (9 classes)
   │                       services/image_model.py  OpenCV/Pillow quality check → MobileNetV2 → pI (classes S)
   ├── M3 Fusion           services/fusion.py       pF = wT·pT + wI·pI, τ, conflict rule, review reasons
   ├── M4 Management       services/priority.py · duplicates.py · routing.py · workflow.py · sla.py
   │                       services/pipeline.py     Algorithm 1 (orchestrator), admin verification
   ├── M5 Dashboards       services/analytics.py    live JSON for Chart.js
   ▼
SQLite (instance/grievance.db) via SQLAlchemy · uploads/ (random names, served only after an access check) · models/
```

| Design-doc module | Code |
|---|---|
| M1 Citizen interface | `app/routes_citizen.py`, `templates/citizen/*` |
| M2 Multimodal AI processing | `app/services/text_model.py`, `image_model.py`, `text_preprocessing.py`, `image_preprocessing.py` |
| M3 Multimodal fusion (Algorithm 2) | `app/services/fusion.py` |
| M4 Priority (Alg. 3), duplicates (Alg. 4), routing (Alg. 5), workflow, SLA (Alg. 6) | `app/services/*.py` |
| Algorithm 1 – ProcessComplaint | `app/services/pipeline.py` |
| M5 Officer / admin dashboards | `app/routes_officer.py`, `app/routes_admin.py`, `templates/officer`, `templates/admin` |
| Data layer (8 tables) | `app/models.py` |

**Complaint pipeline (one submission):** save the complaint (status *Submitted*, code `CGR-YYYY-NNNNNN`) → text model → image quality check and image model (if a photo exists) → late fusion → *Under Verification* → duplicate check → priority and SLA deadline → if confident, route to the department and the least-loaded officer (*Assigned*); otherwise hold in the admin review queue. The complaint is committed **before** AI processing, so a model failure can never lose it (`MODEL_ERROR` → manual review).

## 2. Technology stack

Python 3.13 · Flask 3, Flask-SQLAlchemy, Flask-Login, Flask-WTF (CSRF), Werkzeug hashing, APScheduler · scikit-learn (TF-IDF, Logistic Regression, Naive Bayes) · TensorFlow/Keras (MobileNetV2, ImageNet weights) · OpenCV, Pillow · SQLite · HTML5, CSS3, JavaScript, Bootstrap 5, Bootstrap Icons, Chart.js (stored locally in `app/static/vendor`, so no internet is needed during a demo) · Matplotlib · pytest.

CPU only: no GPU, no paid API and no cloud service is needed.

## 3. Project structure

```
Citizen_Grievence/
├── app.py                  # run the web app
├── init_db.py              # create + seed database (demo accounts)
├── config.py               # all thresholds, SLA hours, priority rules, service area
├── requirements.txt
├── app/                    # Flask package (routes, services, models, templates, static)
├── training/
│   ├── generate_text_dataset.py   prepare_image_dataset.py
│   ├── train_text_model.py        train_image_model.py
│   ├── evaluate_text.py           evaluate_image.py     evaluate_fusion.py
│   └── common.py
├── dataset/
│   ├── text/   complaints_synthetic.csv, handwritten_complaints.csv, processed_text_splits.csv
│   └── images/ processed/{train,val,test}/<class>/, manifest.csv, SOURCES.md  (raw/ = downloads)
├── models/
│   ├── text_model/  text_model_v1.joblib, labels.json
│   ├── image_model/ cnn_mobilenetv2_v1.keras, labels.json, quality.json
│   └── fusion_config.json         # tuned wT, wI, τ, τm
├── reports/                # *_results.json, classification reports, figures/*.png
└── tests/                  # pytest suite
```

## 4. Installation (Windows)

Use **Python 3.13** (TensorFlow 2.20 does not support 3.14). Check with `py -0`.

```bat
cd Citizen_Grievence
py -3.13 -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

The trained models are already in `models/`, so you can go straight to **section 7** (database setup) and **section 8** (run the app). Sections 5–6 are needed only to rebuild the datasets and models from scratch.

## 5. Dataset preparation

### Text (all 9 categories)
```bat
python training\generate_text_dataset.py
```
No public, licence-clear dataset of free-text civic complaints with these 9 labels was found, so the text data is **synthetic** and labelled as such in the `source_type` column:

* `synthetic_template` (2,259 rows, 251 per class): generated from templates and phrase banks, with typos, informal language and casing noise. **Leakage control:** every template, problem phrase and impact phrase is assigned to exactly one split (train/val/test, about 70/15/15) *before* any sentence is generated, so validation and test sentences use wording never seen in training.
* `synthetic_handwritten` (108 rows, 12 per class, `dataset/text/handwritten_complaints.csv`): written by hand in different wording. Used **only** as an extra out-of-template test set.

### Images (only categories with licence-clear public data)
```bat
python training\prepare_image_dataset.py
```
The script downloads seeded random subsets of public Hugging Face datasets (no login needed) and then:
1. decode-checks every file (corrupted files are dropped);
2. removes exact and near duplicates with a 64-bit dHash;
3. groups near-identical photos, video frames, augmentations and crops of one photo, so a group never spans two splits;
4. resizes to 224 × 224 and makes a stratified **group** split of 70/15/15;
5. writes `dataset/images/manifest.csv` and `dataset/images/SOURCES.md` (sources, licences and counts).

| Category | Source | Licence |
|---|---|---|
| Road/Pothole | Arpitraj01/Pothole_classification, Ryukijano/Pothole-detection-Yolov8 | MIT, OpenRAIL |
| Garbage | Akhila-9849/Garbage_Bin_overflow_images, Shynuaa/Street-garbage | CC BY 4.0, MIT |
| Traffic Signal | mehmetkeremturkcan/traffic-lights-of-new-york (TLoNY, Unsplash photos), crops around annotated signals | MIT |

`yin30lei/day_and_night_traffic_lights` was inspected and **rejected**: most of its images are wide road scenes with no visible signal, which would have taught the model "clean road = traffic signal".
**Drainage, Water Leakage/Supply, Streetlight, Fallen Tree, Electrical Hazard and Other** have no usable licence-clear image data, so they are **text-only** (fusion mode `TEXT_ONLY_IMAGE_NA`). These images are public dataset images, **not** real citizen submissions.

## 6. Model training and evaluation

```bat
python training\train_text_model.py      :: TF-IDF + LR vs NB, GroupKFold grid search, saves best (≈1 min)
python training\train_image_model.py     :: MobileNetV2 stage 1 + fine-tuning on CPU (≈25-40 min)
python training\evaluate_fusion.py       :: tunes wI and τ on validation, ablation on test, writes fusion_config.json
python training\evaluate_text.py         :: re-evaluate saved text model
python training\evaluate_image.py        :: re-evaluate saved image model through the app's quality gate
```
Reports go to `reports/` (JSON, classification reports and confusion matrices in `reports/figures/`). They can also be viewed in the app under **Admin → Model evaluation**.

### Measured results (from `reports/*.json`, CPU laptop, seed 42)

**Text models.** The test split is phrase- and template-disjoint (n = 342, 9 classes); the hand-written set has n = 108.

| Model | Test acc | Test macro-P | Test macro-R | **Test macro-F1** | Hand-written acc | Hand-written macro-F1 | Train time | Predict |
|---|---|---|---|---|---|---|---|---|
| **TF-IDF + Logistic Regression** (deployed) | 0.842 | 0.849 | 0.842 | **0.833** | 0.898 | 0.897 | 1.2 s | 0.36 ms |
| TF-IDF + Naive Bayes (Complement NB, calibrated) | 0.734 | 0.659 | 0.734 | 0.685 | 0.861 | 0.858 | 1.2 s | 0.47 ms |

Logistic Regression was selected by **validation** macro-F1 (0.791 vs 0.732). Its weakest classes are *Other* and *Electrical Hazard* (see `reports/text_report_logreg.txt`).

**Image model (MobileNetV2, classes S = Garbage, Road/Pothole, Traffic Signal).** Held-out test split, n = 267:

| Accuracy | Macro-P | Macro-R | **Macro-F1** | Inference |
|---|---|---|---|---|
| 0.959 | 0.962 | 0.959 | **0.959** | ≈29 ms/image (batched, CPU) |

Fine-tuning the top 30 layers lowered validation loss from 0.069 to 0.046. Through the app's single-image path with the quality gate, 6 of 267 test photos are rejected as too dark or blurred, and macro-F1 on the remaining 261 is 0.963 (`training/evaluate_image.py`).

**Ablation: text-only vs image-only vs late fusion.** The same 267 paired test complaints; macro scores over S:

| Model | Accuracy | Macro-P | Macro-R | **Macro-F1** |
|---|---|---|---|---|
| Text only | 0.921 | 0.972 | 0.922 | 0.944 |
| Image only | 0.959 | 0.962 | 0.959 | 0.959 |
| **Late fusion** (w_T = 0.9, w_I = 0.1) | 0.951 | 1.000 | 0.952 | **0.975** |

* **Weights:** a grid search on validation gave macro-F1 0.788 at w_I = 0 (text only) and 0.795 at w_I = 0.1–0.3; on ties the smallest w_I is chosen.
* **Threshold τ:** the documented rule is "lowest τ with ≥ 0.90 precision on auto-routed validation complaints". Unconstrained, it gives τ = 0.30, but probing showed that would auto-route content-free complaints ("something is wrong near the park") at 0.40 confidence. A **majority floor τ ≥ 0.50** was therefore added, giving **τ = 0.50**.
* **System-level result on the test pairs:** 74.9% auto-routed at **97.0% accuracy**; 25.1% sent to manual review (64 LOW_CONFIDENCE, 3 MODALITY_CONFLICT).
* Plots: `reports/figures/fusion_tuning.png` and `fusion_cm_*.png`.

These numbers come from synthetic text and simulated text–image pairs; see *Known limitations*.

## 7. Database setup

```bat
python init_db.py            :: create tables + seed departments, categories and demo accounts
python init_db.py --demo     :: optional: also submit 11 [DEMO] complaints through the real AI pipeline
python init_db.py --reset --demo   :: start again from an empty database
```

## 8. Run the application

```bat
python app.py
```
Open **http://127.0.0.1:5000**. Loading TensorFlow and the models takes about 10–20 s at start-up.

**Live SLA escalation demo:** with a time scale of 60, one SLA hour passes in one real minute, and the SLA monitor runs every minute:
```bat
set SLA_TIME_SCALE=60          (cmd)      |   $env:SLA_TIME_SCALE=60   (PowerShell)
python app.py
```
A *Critical* complaint (24 h SLA) then becomes overdue (level 1) after 24 minutes and reaches level 2 after 36 minutes. The admin dashboard also has a **Run SLA check** button.

## 9. Demo login credentials (demonstration only)

| Role | Email | Password |
|---|---|---|
| Admin | `admin@cgms.example.com` | `Admin@123` |
| Citizen | `citizen@example.com` | `Citizen@123` |
| Citizen 2 | `citizen2@example.com` | `Citizen@123` |
| Officer – Roads & Infrastructure (RID) | `officer.rid@cgms.example.com` (and `officer.rid2@…`) | `Officer@123` |
| Officer – Solid Waste (SWM) / Drainage (SWD) / Water (WSD) / Streetlights (SLD) / Trees (HTC) / Power safety (PES) / Traffic (TEC) / General cell (GGC) | `officer.<code>@cgms.example.com`, e.g. `officer.pes@cgms.example.com` | `Officer@123` |

These accounts exist only for demonstration; change or deactivate them before any other use. Citizens can self-register only with the *citizen* role; officer accounts are created by an admin (**Admin → Officers**).

### Suggested demo script (viva)
1. **Citizen** → *Submit complaint*: "Exposed live wire hanging from the pole near the school gate" → **Critical** (hazard rule H1), routed to PES.
2. Submit a pothole complaint **with a pothole photo** (e.g. from `dataset/images/processed/test/Road_Pothole/`) → fusion mode *Text + image fusion*.
3. Submit a second, similar pothole complaint a few metres away → a **possible duplicate** appears for the RID officer.
4. Submit something vague ("Something is wrong near the park") → **manual review** (LOW_CONFIDENCE / OTHER_CATEGORY).
5. **Admin** → *Manual review* → correct the category and route it → *Dashboard* charts → *Model evaluation* → *AI playground*.
6. **Officer** (`officer.rid@…`) → open the complaint → confirm or dismiss the duplicate → *Start work* → *Mark resolved* with a remark.
7. **Citizen** → *Track complaint* → the full status timeline.

## 10. Key design details

| Item | Value (config) |
|---|---|
| Categories | Road/Pothole, Garbage, Drainage, Water Leakage/Supply, Streetlight, Fallen Tree, Electrical Hazard, Traffic Signal, Other |
| Fusion | `pF = wT·pT + wI·pI` with wT + wI = 1; pI zero-padded to 9 classes; fusion only if the text's top class is in S |
| Fusion modes | FUSED · TEXT_ONLY · TEXT_ONLY_LOW_QUALITY · TEXT_ONLY_IMAGE_NA · TEXT_ONLY_IMAGE_ERROR |
| Review reasons | OUT_OF_AREA · MODALITY_CONFLICT (both ≥ τm, different classes) · LOW_CONFIDENCE (< τ) · OTHER_CATEGORY · MODEL_ERROR · MISROUTED |
| Image quality gate | Laplacian-variance blur and HSV brightness thresholds derived from validation photos (`models/image_model/quality.json`) |
| Priority | base per category → urgency signals grouped by kind (duration e.g. "since 5 days", traffic, health/odour, vulnerable people, safety, blockage, explicit "urgent"): 1–2 kinds +1 level, ≥3 kinds +2 levels, max High → category hazard rules H1–H10 (take precedence; only these give Critical) → community impact (≥3 duplicates). Negation-aware ("no fire"), tolerant of small typos ("trafiic"), reason and rule stored. After changing rules: `python init_db.py --reprioritize` |
| Duplicates | same category, within the time window (7 days), Haversine ≤ D (100 m; 200 m for water/drainage), and (cosine ≥ 0.40 **or** ≤ 25 m); top 3 flags; never deletes |
| Routing | category → department map (editable) → active officer with the fewest Assigned/In Progress complaints |
| Lifecycle | Submitted → Under Verification → Assigned → In Progress → Resolved / Rejected (+ Assigned → Under Verification when misrouted); every change is written to the history table |
| SLA (simulated) | Critical 24 h · High 72 h · Medium 7 days · Low 14 days; level 2 at +50 % of the SLA period; APScheduler every 5 min; UNIQUE(complaint, level) prevents repeated escalations |
| Security | Werkzeug salted hashes, Flask-Login sessions (strong protection), CSRF on every form and API call, role decorators, record-level access checks, upload extension + MIME + magic bytes + decode + 5 MB checks, random file names outside `/static`, generic login errors, security headers |

## 11. Testing

```bat
python -m pytest -q
```
The suite uses the **real trained models** with an in-memory database. It covers: registration (role cannot be escalated), login/logout, role-based and record-level access, text predictions, image predictions and the quality gate, fusion maths and every fallback/review rule, priority rules and hazard overrides (including negation), duplicate detection (near/far/different category), department routing with least-loaded assignment, lifecycle transitions and mandatory remarks, SLA escalation (levels 1 and 2, no repeats), admin verification (confirm/correct/reject), misrouted returns, upload validation, model-failure fallback, and the complete citizen → AI → officer → citizen → admin workflow over HTTP.

## 12. Known limitations

* **Synthetic text data.** All text is synthetic (template + hand-written). Test scores measure generalisation to unseen *phrasing*, not to real citizen complaints. Real complaints will be messier, multilingual (Kannada/Hinglish) and longer.
* **Image classes S are limited** to Road/Pothole, Garbage and Traffic Signal. Six categories are text-only. The Traffic Signal images are New York street photos, not Bengaluru ones. An image classifier recognises visual patterns; it does not prove that a complaint is genuine.
* **Paired multimodal evaluation is simulated** by pairing dataset images with same-category text. No real paired citizen complaints exist, so the fusion gain should be read as indicative.
* **Priority is rule-based** (no reliable severity labels). SLA values, departments and the service-area polygon are simulations.
* Duplicate thresholds are the initial design values; they were not tuned on hand-labelled complaint pairs.
* Single-machine prototype: SQLite, in-process scheduler, no email/SMS notifications, English only.
* The results are not comparable one-to-one with the base paper's reported 92%.
