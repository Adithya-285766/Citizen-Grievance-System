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

* `synthetic_template` (5,032 rows): generated from templates and phrase banks — long complaints, very short ones ("Its a huge pothole"), Indian-English vocabulary (footpath, nala, bus stand…), neutral location words, vague complaints labelled *Other*, and casing/typo noise. **Leakage control:** every template, phrase and short phrase is assigned to exactly one split (train/val/test, about 70/15/15) *before* any sentence is generated, so validation and test sentences use wording never seen in training.
* `synthetic_typo_augmented` (1,248 rows, **train only**): copies of training sentences with random one-character typos ("pothole" → "pothnole") so the model tolerates misspellings.
* `synthetic_handwritten` (108 rows, `handwritten_complaints.csv`): hand-written in different wording; **used for training** since v2.
* `synthetic_handwritten_v2` (108 rows, 12 per class, `handwritten_complaints_v2.csv`): a **new** hand-written set in fresh wording, with typos and short forms. Used **only** as the external test set.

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
| Streetlight, Fallen Tree, Drainage, Water Leakage/Supply, Electrical Hazard | **Wikimedia Commons** photos collected by `training/fetch_commons_images.py` (categories such as *Fallen trees*, *Uprooted trees*, *Street lights in India*, *Storm drains*, *Flooded streets*, *Pipe bursts*, *Water main breaks*, *Downed power lines*, *Damaged utility poles*, plus targeted searches) | per file: CC0 / public domain / CC BY / CC BY-SA — author, licence and source of **every** photo in `dataset/images/commons_attribution.csv` |

`yin30lei/day_and_night_traffic_lights` was inspected and **rejected**: most of its images are wide road scenes with no visible signal, which would have taught the model "clean road = traffic signal".
No Hugging Face dataset had usable street-level photos for Streetlight, Fallen Tree, Drainage, Water Leakage or Electrical Hazard (only satellite/drone images, sewer-pipe CCTV or unlicensed sets), so v2 collects them from Wikimedia Commons:
```bat
python trainingetch_commons_images.py     :: ~45 min, polite 1 request/s; then run prepare_image_dataset.py
```
Commons photos pass a licence filter (no NC/ND), a title filter (satellite, maps, drawings) and an **embedding outlier filter** (MobileNetV2 features; the 15 % least typical photos of each class are dropped), then the same decode / dedup / group-split pipeline. Only **Other** is text-only now. All images are public photos, **not** real citizen submissions.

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

**Text models.** Test split = phrase/template-disjoint (n = 630, 9 classes); hand-written v2 = new external set (n = 108).

| Model | Test acc | Test macro-P | Test macro-R | **Test macro-F1** | Hand-written v2 acc | Hand-written v2 macro-F1 | Train | Predict |
|---|---|---|---|---|---|---|---|---|
| **TF-IDF (word 1–2-grams) + Logistic Regression, C = 30** (deployed) | 0.935 | 0.939 | 0.935 | **0.935** | 0.926 | 0.923 | 1.9 s | 0.20 ms |
| TF-IDF + Complement Naive Bayes (calibrated) | 0.867 | 0.891 | 0.867 | 0.867 | 0.917 | 0.917 | 1.9 s | 0.24 ms |

Selected by **validation** macro-F1 (0.951 vs 0.846). **Improvement over the first model (v1)** on the same new hand-written v2 set: macro-F1 **0.838 → 0.923**. Changes: 2.8× more and more varied training text, short complaints, typo augmentation, fuzzy spelling correction to a civic lexicon ("pothnole" → pothole), and neutral location words so that "street"/"road" alone no longer imply a category. Real complaints that v1 got wrong ("footpath which is broken…" → Other, "A pothnole near buststand" → Streetlight) are now correct and kept as regression tests. The grid search also tried character n-grams and a word + character union (5-fold GroupKFold); plain word 1–2-grams won on validation.

**Image model (MobileNetV2, 8 classes S = every category except Other).** Held-out test split, n = 510:

| Accuracy | Macro-P | Macro-R | **Macro-F1** | Inference |
|---|---|---|---|---|
| 0.810 | 0.801 | 0.798 | **0.797** | ≈20 ms/image (batched, CPU) |

Per-class F1: Traffic Signal 0.940 · Road/Pothole 0.891 · Garbage 0.824 · Fallen Tree 0.789 · Streetlight 0.780 · Electrical Hazard 0.766 · Water Leakage 0.720 · Drainage 0.667 (`reports/image_report.txt`). The earlier 3-class model scored 0.959 on its own (easier) 3-class test set; adding five visually diverse, noisier Commons classes lowers image-only accuracy, but every category now has photo evidence for fusion.

Fine-tuning the top 30 layers lowered validation loss from 0.699 to 0.626.

**Ablation: text-only vs image-only vs late fusion** on the same 510 test photos (macro scores over the 8 image classes):

| Text paired with the photos | Text only | Image only | **Late fusion** |
|---|---|---|---|
| synthetic test-split text | 0.965 | 0.797 | **0.978** |
| realistic hand-written v2 text | 0.953 | 0.797 | **0.980** |

* **Weights:** grid search on validation (macro-F1, ties broken by lowest log-loss) → **w_T = 0.6, w_I = 0.4** (validation macro-F1 0.991 vs 0.969 for text alone) — the values the design document proposed, now justified by data.
* **Uncertain text (v2):** if the text model is unsure (max p_T < τ) a good photo is always used, with its own tuned weight **w_I,uncertain = 0.7**. Safeguard: if the photo *changes* the category of an unsure text, the complaint shows the photo-based category but goes to review (`IMAGE_DECIDED`).
* **Threshold τ:** lowest τ with ≥ 0.90 precision on auto-routed validation complaints, with a majority floor τ ≥ 0.50 (unconstrained it would be 0.30, which auto-routed content-free complaints) → **τ = 0.50**.
* **System level on the test pairs:** 87.5 % auto-routed at **99.8 % accuracy**; 12.5 % sent to review (32 MODALITY_CONFLICT, 18 LOW_CONFIDENCE, 7 IMAGE_DECIDED, 7 OTHER_CATEGORY).
* Plots: `reports/figures/fusion_tuning.png`, `fusion_cm_*.png`.

These numbers come from synthetic text and simulated text–image pairs; see *Known limitations*.

## 6b. Interface features

* **Indian languages:** language menu on every page (top-right) — Hindi, Kannada, Tamil, Telugu, Malayalam, Marathi, Bengali, Gujarati, Punjabi, Odia, Assamese, Urdu, Maithili, Sanskrit, Konkani, Nepali, Sindhi, Dogri, Manipuri, Kashmiri, Santali, Bodo, Bhojpuri, Tulu, Mizo, Khasi. Loaded only when chosen; the choice is remembered across pages; complaint IDs stay in English.
* **Page transitions:** content fades out when you leave a page and rises in on the next one (respects the OS "reduce motion" setting).
* **Clear timelines:** every complaint shows its progress stages and an "expected to be addressed between … and …" window.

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
| SLA (simulated) | target windows Critical 24 h · High 3–4 days · Medium 8–10 days · Low 14–15 days (deadline = end of window: 24 h / 4 d / 10 d / 15 d); level 2 at +50 % of the SLA period; APScheduler every 5 min; UNIQUE(complaint, level) prevents repeated escalations |
| Security | Werkzeug salted hashes, Flask-Login sessions (strong protection), CSRF on every form and API call, role decorators, record-level access checks, upload extension + MIME + magic bytes + decode + 5 MB checks, random file names outside `/static`, generic login errors, security headers |

## 11. Testing

```bat
python -m pytest -q
```
The suite uses the **real trained models** with an in-memory database. It covers: registration (role cannot be escalated), login/logout, role-based and record-level access, text predictions, image predictions and the quality gate, fusion maths and every fallback/review rule, priority rules and hazard overrides (including negation), duplicate detection (near/far/different category), department routing with least-loaded assignment, lifecycle transitions and mandatory remarks, SLA escalation (levels 1 and 2, no repeats), admin verification (confirm/correct/reject), misrouted returns, upload validation, model-failure fallback, and the complete citizen → AI → officer → citizen → admin workflow over HTTP.

## 12. Known limitations

* **Synthetic text data.** All text is synthetic (template + hand-written). Test scores measure generalisation to unseen *phrasing*, not to real citizen complaints. Real complaints will be messier and longer.
* **Translation is for the interface.** The language menu translates the pages into 26 Indian languages with Google's free website translator (needs internet; machine translation quality). Complaint *descriptions* must still be written in English, because the text model is English-only.
* **Image data quality varies by class.** The five Wikimedia Commons classes contain some label noise even after filtering (Water Leakage and Drainage are weakest, F1 ≈ 0.67–0.72); Traffic Signal photos are from New York, many Commons photos are from Europe/USA rather than Bengaluru. An image classifier recognises visual patterns; it does not prove that a complaint is genuine.
* **Paired multimodal evaluation is simulated** by pairing dataset images with same-category text. No real paired citizen complaints exist, so the fusion gain should be read as indicative.
* **Priority is rule-based** (no reliable severity labels). SLA values, departments and the service-area polygon are simulations.
* Duplicate thresholds are the initial design values; they were not tuned on hand-labelled complaint pairs.
* Single-machine prototype: SQLite, in-process scheduler, no email/SMS notifications, English only.
* The results are not comparable one-to-one with the base paper's reported 92%.
