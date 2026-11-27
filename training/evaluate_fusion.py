"""Phase 5 - tune and evaluate multimodal late fusion (Objective O6, design doc 23.5-23.6).

Protocol
  * Paired multimodal complaints: every image of the image VAL / TEST split is
    paired with a text complaint of the same category drawn (seeded) from the text
    VAL / TEST split (phrase/template-disjoint).  Real paired citizen data does not
    exist, so this pairing is the documented substitute.
  * Tuning uses a text model fitted on the TRAIN split only (same hyper-parameters
    as the deployed model), so validation predictions are not optimistic.
  * w_I grid {0.0 ... 0.9}; w_I = 0 is text-only, so tuning can never choose
    weights worse than text alone on validation data.  Ties -> smaller w_I.
  * tau = lowest threshold >= TAU_FLOOR (0.50, majority rule) whose auto-routed
    validation complaints reach >= 0.90 precision (all 9 categories: paired +
    text-only complaints); coverage reported.  The unconstrained choice is reported too.
  * The untouched TEST pairs are used once for the text-only vs image-only vs
    fusion ablation with the DEPLOYED models.
Outputs: models/fusion_config.json, reports/fusion_results.json, reports/figures/fusion_*.png

Usage:  python training/evaluate_fusion.py   (after both models are trained)
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402

from common import FIGS, MODELS, REPORTS, ROOT, SEED, metrics, plot_confusion, save_json  # noqa: E402
from app.services.fusion import fuse  # noqa: E402
from app.services.image_model import ImageModel  # noqa: E402
from app.services.image_preprocessing import load_bgr  # noqa: E402
from app.services.text_model import TextModel  # noqa: E402
from app.services.text_preprocessing import CATEGORIES  # noqa: E402

IMG_DIR = ROOT / "dataset" / "images" / "processed"
TARGET_PRECISION = 0.90
TAU_M = 0.70
# Safety floor: auto-route only when the top class holds a MAJORITY of the fused
# probability.  Added after probing: with the unconstrained rule (tau = 0.30) a
# content-free complaint ("something is wrong near the park, please check") was
# auto-routed at 0.40 confidence - the synthetic validation set has no such cases.
TAU_FLOOR = 0.50


def image_probs(img_model, split):
    labels = img_model.labels
    rows = []
    for folder in sorted(p.name for p in (IMG_DIR / split).iterdir() if p.is_dir()):
        cat = folder.replace("_", "/")
        files = sorted((IMG_DIR / split / folder).glob("*.jpg"))
        bgrs = [load_bgr(f) for f in files]
        P = img_model.predict_array_batch(bgrs)
        for f, p in zip(files, P):
            rows.append({"file": f.name, "category": cat, "pI": dict(zip(labels, map(float, p)))})
    return rows


def text_probs(pipeline, texts):
    P = pipeline.predict_proba(list(texts))
    cls = list(pipeline.classes_)
    return [{c: float(p[cls.index(c)]) for c in CATEGORIES} for p in P]


def pair(img_rows, text_df, rng):
    out = []
    for r in img_rows:
        pool = text_df[text_df.category == r["category"]]
        t = pool.iloc[rng.randint(len(pool))]
        out.append({**r, "text": t.complaint_text})
    return out


def decide(pT, pI, wI, tau=0.0, wIu=None):
    return fuse(pT, pI, "OK" if pI is not None else None, True,
                {"w_text": 1 - wI, "w_image": wI, "tau": tau, "tau_m": TAU_M,
                 "w_image_uncertain": wI if wIu is None else wIu})


def main():
    rng = np.random.RandomState(SEED)
    text_df = pd.read_csv(ROOT / "dataset" / "text" / "processed_text_splits.csv")
    tm = TextModel(MODELS / "text_model" / "text_model_v1.joblib")
    im = ImageModel(MODELS / "image_model" / "cnn_mobilenetv2_v1.keras", MODELS / "image_model" / "labels.json")
    S = list(im.labels)
    print("image classes S =", S)

    # text model for tuning: same configuration, fitted on TRAIN only
    tr = text_df[text_df.split == "train"]
    tune_text = clone(tm.pipeline).fit(tr.complaint_text, tr.category)

    # ---------- validation (tuning) ----------
    val_pairs = pair(image_probs(im, "val"), text_df[text_df.split == "val"], rng)
    for r, p in zip(val_pairs, text_probs(tune_text, [r["text"] for r in val_pairs])):
        r["pT"] = p
    y_val = [r["category"] for r in val_pairs]
    grid = []
    for wI in np.round(np.arange(0, 1.0, 0.1), 2):
        ds = [decide(r["pT"], r["pI"], wI) for r in val_pairs]
        pred = [d.category for d in ds]
        nll = float(np.mean([-np.log(max(d.probs[yy], 1e-6)) for d, yy in zip(ds, y_val)]))
        grid.append({"w_image": float(wI), "val_f1_macro": metrics(y_val, pred, S)["f1_macro"],
                     "val_accuracy": metrics(y_val, pred, S)["accuracy"], "val_log_loss": round(nll, 4)})
    # highest macro-F1; ties broken by lowest log-loss (best calibrated fused probabilities)
    best = max(grid, key=lambda g: (round(g["val_f1_macro"], 4), -g["val_log_loss"]))
    wI = best["w_image"]
    print("weight grid (w_I, F1, logloss):", [(g["w_image"], g["val_f1_macro"], g["val_log_loss"]) for g in grid])
    print("selected w_I =", wI)

    # tau on ALL validation complaints: paired (S categories) + text-only (others)
    others = text_df[(text_df.split == "val") & (~text_df.category.isin(S))]
    val_all = [(r["category"], decide(r["pT"], r["pI"], wI)) for r in val_pairs]
    for cat, p in zip(others.category, text_probs(tune_text, others.complaint_text)):
        val_all.append((cat, decide(p, None, wI)))
    taus, curve = np.round(np.arange(0.30, 0.951, 0.05), 2), []
    for tau in taus:
        auto = [(y, d) for y, d in val_all if d.confidence >= tau and d.category != "Other"
                and not (d.conflict)]
        prec = np.mean([y == d.category for y, d in auto]) if auto else 0.0
        curve.append({"tau": float(tau), "precision_auto": round(float(prec), 4),
                      "coverage": round(len(auto) / len(val_all), 4), "n_auto": len(auto)})
    ok = [c for c in curve if c["precision_auto"] >= TARGET_PRECISION]
    tau_unconstrained = ok[0]["tau"] if ok else None
    ok = [c for c in ok if c["tau"] >= TAU_FLOOR]
    tau_sel = ok[0]["tau"] if ok else 0.60
    print("tau curve:", [(c["tau"], c["precision_auto"], c["coverage"]) for c in curve])
    print(f"selected tau = {tau_sel}  (unconstrained rule would give {tau_unconstrained}; floor {TAU_FLOOR})")

    # image weight when the TEXT model is uncertain (max pT < tau): tuned on validation
    n_unc = sum(1 for r in val_pairs if max(r["pT"].values()) < tau_sel)
    grid_u = []
    for wIu in np.round(np.arange(0.1, 1.0, 0.1), 2):
        ds = [decide(r["pT"], r["pI"], wI, tau_sel, wIu) for r in val_pairs]
        nll = float(np.mean([-np.log(max(d.probs[yy], 1e-6)) for d, yy in zip(ds, y_val)]))
        grid_u.append({"w_image_uncertain": float(wIu), "val_log_loss": round(nll, 4),
                       "val_f1_macro": metrics(y_val, [d.category for d in ds], S)["f1_macro"]})
    best_u = max(grid_u, key=lambda g: (round(g["val_f1_macro"], 4), -g["val_log_loss"]))
    wIu = best_u["w_image_uncertain"]
    print(f"uncertain-text validation pairs: {n_unc};  w_I(uncertain) grid:",
          [(g["w_image_uncertain"], g["val_f1_macro"]) for g in grid_u], "-> selected", wIu)

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot([g["w_image"] for g in grid], [g["val_f1_macro"] for g in grid], "o-")
    ax[0].axvline(wI, color="grey", ls="--")
    ax[0].set_xlabel("image weight w_I  (w_T = 1 - w_I)")
    ax[0].set_ylabel("validation macro-F1")
    ax[0].set_title("Fusion weight tuning (validation)")
    ax[1].plot(taus, [c["precision_auto"] for c in curve], "o-", label="precision of auto-routed")
    ax[1].plot(taus, [c["coverage"] for c in curve], "s-", label="share auto-routed")
    ax[1].axhline(TARGET_PRECISION, color="red", ls=":", lw=1)
    ax[1].axvline(tau_sel, color="grey", ls="--")
    ax[1].axvspan(taus[0], TAU_FLOOR, color="red", alpha=0.06, label="below majority floor")
    ax[1].set_xlabel("confidence threshold tau")
    ax[1].legend(fontsize=8)
    ax[1].set_title("Threshold selection (validation)")
    fig.tight_layout()
    fig.savefig(FIGS / "fusion_tuning.png", dpi=120)
    plt.close(fig)

    # ---------- test (ablation with DEPLOYED models) ----------
    test_pairs = pair(image_probs(im, "test"), text_df[text_df.split == "test"], np.random.RandomState(SEED + 1))
    for r, p in zip(test_pairs, text_probs(tm.pipeline, [r["text"] for r in test_pairs])):
        r["pT"] = p
    y = [r["category"] for r in test_pairs]
    p_text = [max(r["pT"], key=r["pT"].get) for r in test_pairs]
    p_img = [max(r["pI"], key=r["pI"].get) for r in test_pairs]
    decisions = [decide(r["pT"], r["pI"], wI, tau_sel, wIu) for r in test_pairs]
    p_fused = [d.category for d in decisions]
    res = {"text_only": metrics(y, p_text, S), "image_only": metrics(y, p_img, S), "fused": metrics(y, p_fused, S)}
    for name, pred in (("text_only", p_text), ("image_only", p_img), ("fused", p_fused)):
        labels = S + sorted(set(pred) - set(S))
        plot_confusion(y, pred, labels, f"{name.replace('_', '-')} - paired test complaints", FIGS / f"fusion_cm_{name}.png")
    # harder, more realistic text: same test images paired with HAND-WRITTEN v2 complaints
    hw = pd.read_csv(ROOT / "dataset" / "text" / "handwritten_complaints_v2.csv")
    hw_pairs = pair(image_probs(im, "test"), hw.assign(split="test"), np.random.RandomState(SEED + 2))
    for r, p in zip(hw_pairs, text_probs(tm.pipeline, [r["text"] for r in hw_pairs])):
        r["pT"] = p
    yh = [r["category"] for r in hw_pairs]
    res_hw = {"text_only": metrics(yh, [max(r["pT"], key=r["pT"].get) for r in hw_pairs], S),
              "image_only": metrics(yh, [max(r["pI"], key=r["pI"].get) for r in hw_pairs], S),
              "fused": metrics(yh, [decide(r["pT"], r["pI"], wI, tau_sel, wIu).category for r in hw_pairs], S)}
    modes = pd.Series([d.mode for d in decisions]).value_counts().to_dict()
    review = [d for d in decisions if d.needs_review]
    auto_correct = [yy == d.category for yy, d in zip(y, decisions) if not d.needs_review]
    system = {"review_rate": round(len(review) / len(decisions), 4),
              "auto_routed_accuracy": round(float(np.mean(auto_correct)), 4) if auto_correct else None,
              "review_reasons": pd.Series([d.reason for d in review]).value_counts().to_dict(), "fusion_modes": modes}

    cfg = {"w_text": round(1 - wI, 2), "w_image": wI, "tau": tau_sel, "tau_m": TAU_M, "w_image_uncertain": wIu,
           "tuned_on": f"validation pairs (n={len(val_pairs)}) + text-only val (n={len(others)})",
           "note": "Selected by training/evaluate_fusion.py; see reports/fusion_results.json"}
    (MODELS / "fusion_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    save_json({"image_classes": S, "selected": cfg, "weight_grid": grid, "tau_curve": curve,
               "uncertain_weight_grid": grid_u, "n_val_uncertain": n_unc,
               "test_handwritten_pairs": res_hw, "n_test_handwritten_pairs": len(hw_pairs),
               "target_precision": TARGET_PRECISION, "tau_floor": TAU_FLOOR,
               "tau_unconstrained": tau_unconstrained, "test": res, "test_system": system,
               "n_val_pairs": len(val_pairs), "n_test_pairs": len(test_pairs),
               "protocol": ("Each image of the image val/test split is paired with a same-category text complaint "
                            "from the phrase-disjoint text val/test split. Weights and tau tuned on validation with a "
                            "train-only text model; test evaluated once with the deployed models. Metrics are "
                            "macro-averaged over the image classes S; text predictions outside S count as errors.")},
              REPORTS / "fusion_results.json")
    print("\n=== Ablation on paired TEST complaints (n=%d, classes %s) ===" % (len(test_pairs), S))
    print(f"{'model':12s} {'acc':>6s} {'P':>6s} {'R':>6s} {'F1':>6s}")
    for k, m in res.items():
        print(f"{k:12s} {m['accuracy']:6.3f} {m['precision_macro']:6.3f} {m['recall_macro']:6.3f} {m['f1_macro']:6.3f}")
    print("\n=== Ablation with HAND-WRITTEN v2 text on the same test images (n=%d) ===" % len(hw_pairs))
    for k, m in res_hw.items():
        print(f"{k:12s} {m['accuracy']:6.3f} {m['precision_macro']:6.3f} {m['recall_macro']:6.3f} {m['f1_macro']:6.3f}")
    print("system:", system)
    print("fusion_config:", cfg)


if __name__ == "__main__":
    main()
