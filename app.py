"""app.py

Streamlit UI for AG News classification.

Important: This app loads a previously trained model + tokenizer from disk.
It does NOT retrain.

Run:
  streamlit run app.py

Make sure you've trained first:
  python train_model.py
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import streamlit as st


ARTIFACTS_DIR = Path("artifacts")
MODEL_PATH = ARTIFACTS_DIR / "model.keras"
TOKENIZER_PATH = ARTIFACTS_DIR / "tokenizer.pkl"
LABEL_MAP_PATH = ARTIFACTS_DIR / "label_map.json"
CONFIG_PATH = ARTIFACTS_DIR / "config.json"


@st.cache_resource
def load_artifacts():
    """Load the saved model + preprocessing artifacts.

    Streamlit caches these objects so the model is loaded only once.
    """
    if not MODEL_PATH.exists() or not TOKENIZER_PATH.exists() or not CONFIG_PATH.exists() or not LABEL_MAP_PATH.exists():
        missing = [
            str(p)
            for p in [MODEL_PATH, TOKENIZER_PATH, LABEL_MAP_PATH, CONFIG_PATH]
            if not p.exists()
        ]
        raise FileNotFoundError(
            "Missing required artifacts. Train the model first by running: python train_model.py\n\n"
            + "Missing files:\n- "
            + "\n- ".join(missing)
        )

    # Import TensorFlow/Keras lazily inside the cached function.
    # This avoids some edge cases with Streamlit's script runner and reload behavior.
    from tensorflow.keras.models import load_model

    model = load_model(MODEL_PATH)

    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)

    with open(LABEL_MAP_PATH, "r", encoding="utf-8") as f:
        label_map = json.load(f)

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    max_len = int(cfg["max_len"])

    # JSON keys are strings; normalize to int for sorting / indexing
    label_map_int = {int(k): v for k, v in label_map.items()}
    return model, tokenizer, label_map_int, max_len


def preprocess(text: str, tokenizer, max_len: int) -> np.ndarray:
    """Tokenize and pad a single text sample."""
    # Import lazily to keep module import light and robust under Streamlit.
    from tensorflow.keras.preprocessing.sequence import pad_sequences

    seq = tokenizer.texts_to_sequences([text])
    padded = pad_sequences(seq, maxlen=max_len, padding="post", truncating="post")
    return padded


def main() -> None:
    st.set_page_config(page_title="AG News Classifier (BiLSTM)")

    st.title("News Article Classification")
    st.write(
        "This app predicts the category of a news article using a BiLSTM model trained on AG News."
    )

    try:
        model, tokenizer, label_map, max_len = load_artifacts()
    except Exception as e:
        st.error(str(e))
        st.stop()

    user_text = st.text_area(
        "Paste a news article:",
        height=200,
        placeholder="Example: Apple announced record quarterly profits as iPhone sales...",
    )

    col1, col2 = st.columns([1, 2])
    with col1:
        predict_clicked = st.button("Predict")
    with col2:
        st.caption(f"Using max_len={max_len} padding")

    if predict_clicked:
        if not user_text.strip():
            st.warning("Please enter some text to classify.")
            st.stop()

        x = preprocess(user_text, tokenizer, max_len)

        # Model outputs probabilities over the 4 classes
        probs = model.predict(x, verbose=0)[0]
        pred_id = int(np.argmax(probs))
        pred_label = label_map.get(pred_id, f"Class {pred_id}")

        st.subheader("Prediction")
        st.write(f"Predicted category: **{pred_label}**")

        # Optional: show confidence breakdown (still within the same single-page UI)
        st.subheader("Class probabilities")
        ordered = sorted(label_map.items(), key=lambda kv: kv[0])
        prob_table = {label: float(probs[idx]) for idx, label in ordered}
        st.json(prob_table)


if __name__ == "__main__":
    main()
