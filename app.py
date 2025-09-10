# app.py — Face Classification (CNN + Traditional ML on embeddings)
# Run with:  python -m streamlit run app.py

import os
import pickle
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import tensorflow as tf

# ====== Config ======
IMAGE_SIZE = (160, 160)
CNN_PATH = "face_recognition_cnn_final.h5"
LABEL_ENCODER_PATH = "label_encoder.pkl"
COMPARISON_CSV = "model_comparison.csv"

# ====== UI helpers (compat with older Streamlit) ======
def show_image(img, caption=None):
    try:
        st.image(img, caption=caption, use_container_width=True)
    except TypeError:
        st.image(img, caption=caption, use_column_width=True)

def show_df(df):
    try:
        st.dataframe(df, use_container_width=True)
    except TypeError:
        st.dataframe(df)

# ====== Small utils ======
def _classes_from_encoder(enc):
    try:
        return enc.classes_
    except Exception:
        if isinstance(enc, (list, tuple, np.ndarray)):
            return np.array(enc)
        return None

def preprocess_pil(img: Image.Image) -> np.ndarray:
    """Resize to IMAGE_SIZE and scale to [0,1]."""
    img = img.convert("RGB").resize(IMAGE_SIZE)
    arr = np.asarray(img).astype("float32") / 255.0
    return arr

def softmax_from_scores(scores: np.ndarray) -> np.ndarray:
    """Stable softmax for decision_function fallback."""
    scores = scores.astype(np.float64)
    scores -= scores.max(axis=1, keepdims=True)
    exps = np.exp(scores)
    return exps / exps.sum(axis=1, keepdims=True)

def topk_table(classes: np.ndarray, probs: np.ndarray, k: int = 5) -> pd.DataFrame:
    k = min(k, len(classes))
    idxs = np.argsort(probs)[::-1][:k]
    return pd.DataFrame({"Class": classes[idxs], "Confidence": probs[idxs]})

# ====== Caching loaders ======
@st.cache_resource(show_spinner=True)
def load_models_and_encoder():
    models = {}
    # CNN
    try:
        models["CNN"] = tf.keras.models.load_model(CNN_PATH)
    except Exception as e:
        st.warning(f"Could not load CNN ({CNN_PATH}): {e}")

    # Traditional models (any subset is fine)
    for name, fname in [
        ("SVM", "model_svm.pkl"),
        ("KNN", "model_knn.pkl"),
        ("RandomForest", "model_rf.pkl"),
        ("LogReg", "model_logreg.pkl"),
    ]:
        if os.path.exists(fname):
            try:
                with open(fname, "rb") as f:
                    models[name] = pickle.load(f)
            except Exception as e:
                st.warning(f"Failed to load {name} from {fname}: {e}")

    # Label encoder
    classes = None
    try:
        with open(LABEL_ENCODER_PATH, "rb") as f:
            enc = pickle.load(f)
        classes = _classes_from_encoder(enc)
    except Exception as e:
        st.error(f"Missing/invalid label encoder ({LABEL_ENCODER_PATH}): {e}")

    return models, classes

@st.cache_resource(show_spinner=False)
def load_metrics():
    try:
        return pd.read_csv(COMPARISON_CSV)
    except Exception:
        return None

@st.cache_resource(show_spinner=False)
def load_backbone():
    """Embedding backbone for traditional models: 1280-D MobileNetV2 GAP."""
    return tf.keras.applications.MobileNetV2(
        input_shape=(*IMAGE_SIZE, 3), include_top=False, weights="imagenet", pooling="avg"
    )

# ====== Prediction helpers ======
def get_embedding(backbone, img_arr: np.ndarray) -> np.ndarray:
    # img_arr: (H,W,3) float32 in [0,1]
    emb = backbone.predict(np.expand_dims(img_arr, 0), verbose=0)
    return emb  # shape (1, 1280)

def predict_single(models, classes, backbone, model_name: str, img_arr: np.ndarray):
    """
    Returns: (pred_index, confidence, prob_vector)
    """
    if model_name == "CNN":
        if "CNN" not in models:
            raise RuntimeError("CNN model not loaded.")
        probs = models["CNN"].predict(np.expand_dims(img_arr, 0), verbose=0)[0]
        idx = int(np.argmax(probs))
        conf = float(np.max(probs))
        return idx, conf, probs

    # Traditional: compute embedding (1, 1280), then use sklearn pipeline
    if backbone is None:
        raise RuntimeError("Embedding backbone not available.")
    emb = get_embedding(backbone, img_arr)  # (1, 1280)
    clf = models[model_name]

    # Most pipelines provide predict_proba; if not, try decision_function; else fallback
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(emb)[0]
        idx = int(np.argmax(probs)); conf = float(np.max(probs))
        return idx, conf, probs
    elif hasattr(clf, "decision_function"):
        scores = clf.decision_function(emb)
        probs = softmax_from_scores(scores)[0]
        idx = int(np.argmax(probs)); conf = float(np.max(probs))
        return idx, conf, probs
    else:
        pred = int(clf.predict(emb)[0])
        probs = np.zeros(len(classes), dtype=np.float32)
        probs[pred] = 1.0
        return pred, 1.0, probs

# ====== UI ======
st.set_page_config(page_title="Face Classification — Model Comparison", layout="centered")
st.title("Face Classification — Model Comparison")

metrics_df = load_metrics()
if metrics_df is not None and not metrics_df.empty:
    st.subheader("Validation/Test metrics")
    show_df(metrics_df)
else:
    st.info("Place 'model_comparison.csv' next to app.py to display the metrics table.")

models, classes = load_models_and_encoder()
if not models:
    st.error("No models found. Put your .h5/.pkl files next to app.py and reload.")
    st.stop()
if classes is None:
    st.error("Label encoder/classes not available. Ensure 'label_encoder.pkl' is present.")
    st.stop()

available = list(models.keys())
model_name = st.selectbox("Choose a model", sorted(available))

uploaded = st.file_uploader("Upload a face image", type=["jpg", "jpeg", "png"])

# Only load the backbone if a traditional model is selected
backbone = None
if model_name != "CNN" and any(m != "CNN" for m in available):
    try:
        backbone = load_backbone()
    except Exception as e:
        st.error(f"Failed to load embedding backbone: {e}")

if uploaded is not None:
    img = Image.open(uploaded)
    show_image(img, caption="Input")
    img_arr = preprocess_pil(img)

    try:
        idx, conf, probs = predict_single(models, classes, backbone, model_name, img_arr)
        pred_label = classes[idx] if classes is not None else str(idx)
        st.metric("Predicted class", pred_label)
        st.write(f"Confidence: {conf:.4f}")

        st.subheader("Top-5 predictions")
        show_df(topk_table(classes, probs, k=5))

        # Show selected model's row, if present
        if metrics_df is not None and "Model" in metrics_df.columns:
            if model_name == "CNN":
                row = metrics_df[metrics_df["Model"].str.contains("CNN", na=False)]
            else:
                row = metrics_df[metrics_df["Model"] == model_name]
            if not row.empty:
                st.subheader("Metrics for selected model")
                show_df(row.reset_index(drop=True))

    except Exception as e:
        st.error(f"Prediction failed: {e}")

with st.expander("About this app"):
    st.write(
        "- Upload an image containing a single face.\n"
        "- **CNN** runs directly on pixels; traditional models use a MobileNetV2 embedding.\n"
        "- The table above is read from `model_comparison.csv`.\n"
        "- Required files next to `app.py`:\n"
        "  - `face_recognition_cnn_final.h5`\n"
        "  - `model_logreg.pkl`, `model_knn.pkl`, `model_rf.pkl` (and optional `model_svm.pkl`)\n"
        "  - `label_encoder.pkl`\n"
        "  - `model_comparison.csv`\n"
    )
