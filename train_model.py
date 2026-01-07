"""train_model.py

End-to-end training pipeline for AG News text classification.

What this script does:
1) Loads the AG News dataset using Hugging Face `datasets`.
2) Performs text preprocessing (tokenization + padding).
3) Builds and trains a BiLSTM model using TensorFlow/Keras.
4) Evaluates the model with accuracy + sklearn `classification_report`.
5) Saves the trained model and tokenizer to disk for later inference.

Run:
  python train_model.py

Artifacts written to:
  artifacts/model.keras
  artifacts/tokenizer.pkl
  artifacts/label_map.json
  artifacts/config.json
"""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import tensorflow as tf
# Hugging Face Hub: disable XET/CAS download path (can fail on some networks).
# This must be set before `load_dataset()` triggers any hub downloads.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report
from tensorflow.keras import Model, optimizers
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.layers import Bidirectional, Dense, Dropout, Embedding, LSTM
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer


# -----------------------------
# Configuration
# -----------------------------

@dataclass(frozen=True)
class TrainConfig:
    # Tokenization
    vocab_size: int = 30000
    oov_token: str = "<OOV>"

    # Padding
    # We will auto-compute an effective max_len from the training set distribution.
    # (This keeps the model reasonably sized while still satisfying padding requirement.)
    max_len_cap: int = 200
    max_len_percentile: float = 0.95

    # Model
    embedding_dim: int = 128
    lstm_units: int = 128
    dropout: float = 0.3

    # Training
    batch_size: int = 128
    epochs: int = 6
    validation_split: float = 0.1
    random_seed: int = 42

    # Output
    artifacts_dir: str = "artifacts"


LABEL_MAP = {
    0: "World",
    1: "Sports",
    2: "Business",
    3: "Sci/Tech",
}


def set_seeds(seed: int) -> None:
    """Set random seeds for reproducibility."""
    np.random.seed(seed)
    tf.random.set_seed(seed)


def compute_max_len(tokenized_sequences: list[list[int]], percentile: float, cap: int) -> int:
    """Compute sequence length as a percentile of the training length distribution."""
    lengths = np.array([len(seq) for seq in tokenized_sequences], dtype=np.int32)
    if lengths.size == 0:
        return 50
    p = int(np.ceil(np.quantile(lengths, percentile)))
    return max(10, min(int(p), int(cap)))


def build_bilstm_model(vocab_size: int, max_len: int, cfg: TrainConfig) -> Model:
    """Build a BiLSTM text classifier."""
    model = Sequential(
        [
            Embedding(input_dim=vocab_size, output_dim=cfg.embedding_dim, input_length=max_len),
            Bidirectional(LSTM(cfg.lstm_units, return_sequences=False)),
            Dropout(cfg.dropout),
            Dense(64, activation="relu"),
            Dropout(cfg.dropout),
            Dense(len(LABEL_MAP), activation="softmax"),
        ]
    )

    model.compile(
        optimizer=optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    # -----------------------------
    # 1) Setup
    # -----------------------------
    cfg = TrainConfig()
    set_seeds(cfg.random_seed)

    artifacts_dir = Path(cfg.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    print("Loading AG News dataset via Hugging Face datasets...")
    # Reuse cached dataset if already downloaded.
    dataset = load_dataset("ag_news", download_mode="reuse_dataset_if_exists")

    # -----------------------------
    # 2) Prepare train/test data
    # -----------------------------
    # Dataset fields: "text" (article) and "label" (0..3)
    train_texts = dataset["train"]["text"]
    train_labels = np.array(dataset["train"]["label"], dtype=np.int32)

    test_texts = dataset["test"]["text"]
    test_labels = np.array(dataset["test"]["label"], dtype=np.int32)

    # -----------------------------
    # 3) Text preprocessing: tokenization + padding
    # -----------------------------
    # Tokenizer learns word->id mapping from training text only.
    print("Tokenizing text...")
    tokenizer = Tokenizer(num_words=cfg.vocab_size, oov_token=cfg.oov_token)
    tokenizer.fit_on_texts(train_texts)

    x_train_seq = tokenizer.texts_to_sequences(train_texts)
    x_test_seq = tokenizer.texts_to_sequences(test_texts)

    # Compute a reasonable max sequence length from training distribution
    max_len = compute_max_len(x_train_seq, cfg.max_len_percentile, cfg.max_len_cap)
    print(f"Using max_len={max_len} (percentile={cfg.max_len_percentile}, cap={cfg.max_len_cap})")

    # Pad sequences to a fixed length for the LSTM
    x_train = pad_sequences(x_train_seq, maxlen=max_len, padding="post", truncating="post")
    x_test = pad_sequences(x_test_seq, maxlen=max_len, padding="post", truncating="post")

    # -----------------------------
    # 4) Build model
    # -----------------------------
    effective_vocab_size = min(cfg.vocab_size, len(tokenizer.word_index) + 1)
    print(f"Building BiLSTM model (vocab_size={effective_vocab_size})...")
    model = build_bilstm_model(effective_vocab_size, max_len, cfg)
    model.summary()

    # -----------------------------
    # 5) Train model (shows progress)
    # -----------------------------
    print("Training...")
    callbacks = [
        EarlyStopping(monitor="val_accuracy", patience=2, restore_best_weights=True)
    ]

    history = model.fit(
        x_train,
        train_labels,
        validation_split=cfg.validation_split,
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        verbose=1,
        callbacks=callbacks,
    )

    # -----------------------------
    # 6) Evaluate: Accuracy + Precision/Recall/F1 via classification_report
    # -----------------------------
    print("Evaluating on test set...")
    y_proba = model.predict(x_test, batch_size=cfg.batch_size, verbose=1)
    y_pred = np.argmax(y_proba, axis=1)

    acc = accuracy_score(test_labels, y_pred)
    print(f"Test Accuracy: {acc:.4f}")

    target_names = [LABEL_MAP[i] for i in range(len(LABEL_MAP))]
    print("\nClassification report:\n")
    print(classification_report(test_labels, y_pred, target_names=target_names, digits=4))

    # -----------------------------
    # 7) Save artifacts (model + tokenizer + config)
    # -----------------------------
    model_path = artifacts_dir / "model.keras"
    tokenizer_path = artifacts_dir / "tokenizer.pkl"
    label_map_path = artifacts_dir / "label_map.json"
    config_path = artifacts_dir / "config.json"

    print("Saving model and preprocessing artifacts...")
    model.save(model_path)

    with open(tokenizer_path, "wb") as f:
        pickle.dump(tokenizer, f)

    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(LABEL_MAP, f, indent=2)

    # Save config used for inference (max_len is needed to pad correctly)
    config_dict = asdict(cfg)
    config_dict["effective_vocab_size"] = int(effective_vocab_size)
    config_dict["max_len"] = int(max_len)

    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config_dict, f, indent=2)

    print("\nDone.")
    print(f"Artifacts saved to: {artifacts_dir.resolve()}")
    print(f"- {model_path.name}")
    print(f"- {tokenizer_path.name}")
    print(f"- {label_map_path.name}")
    print(f"- {config_path.name}")


if __name__ == "__main__":
    # Prevent TensorFlow from reserving all GPU memory (if a GPU exists).
    # This is safe on CPU-only systems as well.
    os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")
    main()
