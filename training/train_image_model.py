"""Phase 4 - MobileNetV2 transfer learning for civic-issue images (Objective O5).

Stage 1: ImageNet MobileNetV2, base frozen; head = GAP -> Dense(128, relu) ->
         Dropout(0.3) -> Dense(|S|, softmax); Adam 1e-3; early stopping; class weights.
Stage 2: unfreeze the top 30 layers (BatchNorm stays frozen); Adam 1e-5; few epochs.
Augmentation (training only, built into the model): flip, rotation +/-15 deg,
zoom +/-10 %, brightness +/-20 %.
Evaluation on the held-out test split; quality-check thresholds are derived from
validation photos and saved with the model.

Usage:  python training/train_image_model.py   (requires prepare_image_dataset.py first)
"""
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from sklearn.utils.class_weight import compute_class_weight  # noqa: E402

from common import FIGS, MODELS, REPORTS, ROOT, SEED, metrics, plot_confusion, report_text, save_json  # noqa: E402
from app.services.image_preprocessing import load_bgr, preprocess, quality_metrics  # noqa: E402

DATA = ROOT / "dataset" / "images" / "processed"
OUT = MODELS / "image_model"
OUT.mkdir(parents=True, exist_ok=True)
BATCH = 32
EPOCHS_1, EPOCHS_2 = 15, 6
FOLDER_TO_CATEGORY = {"Road_Pothole": "Road/Pothole", "Garbage": "Garbage", "Traffic Signal": "Traffic Signal",
                      "Traffic_Signal": "Traffic Signal"}


def load_split(split, class_folders):
    xs, ys, qual = [], [], []
    for idx, folder in enumerate(class_folders):
        for p in sorted((DATA / split / folder).glob("*.jpg")):
            bgr = load_bgr(p)
            if bgr is None:
                continue
            xs.append(preprocess(bgr))
            ys.append(idx)
            qual.append(quality_metrics(bgr))
    return np.stack(xs), np.array(ys), qual


def build_model(n_classes):
    aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(15 / 360),
        tf.keras.layers.RandomZoom(0.10),
        tf.keras.layers.RandomBrightness(0.20, value_range=(0, 255)),
    ], name="augmentation")
    base = tf.keras.applications.MobileNetV2(input_shape=(224, 224, 3), include_top=False, weights="imagenet")
    base.trainable = False
    inp = tf.keras.Input((224, 224, 3), name="rgb_0_255")
    x = aug(inp)
    x = tf.keras.layers.Rescaling(1 / 127.5, offset=-1.0, name="mobilenet_preprocess")(x)  # == preprocess_input
    x = base(x, training=False)
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    out = tf.keras.layers.Dense(n_classes, activation="softmax")(x)
    return tf.keras.Model(inp, out), base


def main():
    tf.keras.utils.set_random_seed(SEED)
    class_folders = sorted(d.name for d in (DATA / "train").iterdir() if d.is_dir())
    labels = [FOLDER_TO_CATEGORY.get(f, f.replace("_", "/")) for f in class_folders]
    print("image classes S =", labels)
    t0 = time.perf_counter()
    xtr, ytr, _ = load_split("train", class_folders)
    xva, yva, qva = load_split("val", class_folders)
    xte, yte, _ = load_split("test", class_folders)
    print(f"train={len(xtr)} val={len(xva)} test={len(xte)}  (loaded in {time.perf_counter() - t0:.1f}s)")
    n = len(labels)
    to_cat = lambda y: tf.keras.utils.to_categorical(y, n)  # noqa: E731
    cw = compute_class_weight("balanced", classes=np.arange(n), y=ytr)
    class_weight = {i: float(w) for i, w in enumerate(cw)}

    model, base = build_model(n)
    ckpt = OUT / "cnn_best.keras"
    cbs = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True),
           tf.keras.callbacks.ModelCheckpoint(str(ckpt), monitor="val_loss", save_best_only=True)]
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    t0 = time.perf_counter()
    h1 = model.fit(xtr, to_cat(ytr), validation_data=(xva, to_cat(yva)), epochs=EPOCHS_1, batch_size=BATCH,
                   class_weight=class_weight, callbacks=cbs, verbose=2)
    t_stage1 = time.perf_counter() - t0
    val_loss_1 = min(h1.history["val_loss"])

    # Stage 2 - fine-tune upper layers
    base.trainable = True
    for layer in base.layers[:-30]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-5), loss="categorical_crossentropy", metrics=["accuracy"])
    t0 = time.perf_counter()
    h2 = model.fit(xtr, to_cat(ytr), validation_data=(xva, to_cat(yva)), epochs=EPOCHS_2, batch_size=BATCH,
                   class_weight=class_weight, callbacks=cbs, verbose=2)
    t_stage2 = time.perf_counter() - t0
    val_loss_2 = min(h2.history["val_loss"])
    used_stage2 = val_loss_2 < val_loss_1
    model = tf.keras.models.load_model(str(ckpt))  # best checkpoint over both stages
    print(f"stage1 best val_loss={val_loss_1:.4f}  stage2 best val_loss={val_loss_2:.4f}  fine-tune helped={used_stage2}")

    # evaluation on held-out test split
    t0 = time.perf_counter()
    pte = model.predict(xte, batch_size=BATCH, verbose=0)
    ms_per_img = (time.perf_counter() - t0) / len(xte) * 1000
    pva = model.predict(xva, batch_size=BATCH, verbose=0)
    ytrue = [labels[i] for i in yte]
    ypred = [labels[i] for i in pte.argmax(1)]
    m_test = metrics(ytrue, ypred, labels)
    m_val = metrics([labels[i] for i in yva], [labels[i] for i in pva.argmax(1)], labels)
    plot_confusion(ytrue, ypred, labels, "MobileNetV2 - image test set", FIGS / "image_cm_test.png")
    (REPORTS / "image_report.txt").write_text(report_text(ytrue, ypred, labels), encoding="utf-8")

    # training curves
    import matplotlib.pyplot as plt
    hist = {k: h1.history[k] + h2.history[k] for k in ("loss", "val_loss", "accuracy", "val_accuracy")}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for k in ("loss", "val_loss"):
        ax[0].plot(hist[k], label=k)
    for k in ("accuracy", "val_accuracy"):
        ax[1].plot(hist[k], label=k)
    for a in ax:
        a.axvline(len(h1.history["loss"]) - 0.5, color="grey", ls="--", lw=0.8)
        a.legend()
        a.set_xlabel("epoch")
    ax[0].set_title("Loss (dashed line = start of fine-tuning)")
    ax[1].set_title("Accuracy")
    fig.tight_layout()
    fig.savefig(FIGS / "image_training_curves.png", dpi=120)

    # quality thresholds from validation photos: 2nd percentile, with sane floors
    blur = np.array([q["blur_var"] for q in qva])
    bright = np.array([q["brightness"] for q in qva])
    quality = {"blur_min": float(max(10.0, min(60.0, np.percentile(blur, 2)))),
               "brightness_min": float(max(25.0, min(50.0, np.percentile(bright, 2)))),
               "derived_from": "2nd percentile of validation photos (clipped to sane bounds)",
               "val_blur_percentiles": {p: round(float(np.percentile(blur, p)), 1) for p in (1, 2, 5, 50)},
               "val_brightness_percentiles": {p: round(float(np.percentile(bright, p)), 1) for p in (1, 2, 5, 50)}}

    model.save(str(OUT / "cnn_mobilenetv2_v1.keras"))
    if ckpt.exists():
        ckpt.unlink()
    save_json({"labels": labels, "version": "cnn_mobilenetv2_v1", "input": "RGB 224x224 float [0,255], median 3x3"},
              OUT / "labels.json")
    save_json(quality, OUT / "quality.json")
    save_json({"classes": labels, "counts": {"train": len(xtr), "val": len(xva), "test": len(xte)},
               "stage1_time_s": round(t_stage1, 1), "stage2_time_s": round(t_stage2, 1),
               "stage1_epochs": len(h1.history["loss"]), "stage2_epochs": len(h2.history["loss"]),
               "fine_tune_improved_val_loss": bool(used_stage2),
               "inference_ms_per_image_batched": round(ms_per_img, 2),
               "val": m_val, "test": m_test, "quality_thresholds": quality}, REPORTS / "image_results.json")
    print(report_text(ytrue, ypred, labels))
    print(f"TEST acc={m_test['accuracy']:.4f} macroP={m_test['precision_macro']:.4f} "
          f"macroR={m_test['recall_macro']:.4f} macroF1={m_test['f1_macro']:.4f}  ({ms_per_img:.1f} ms/img)")


if __name__ == "__main__":
    main()
