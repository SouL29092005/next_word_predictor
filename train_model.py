
"""
Next Word Prediction using SimpleRNN and LSTM
Dataset: quote_dataset.csv
"""

import os

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

from pathlib import Path
import json
import pickle

import numpy as np
import pandas as pd
import tensorflow as tf

from sklearn.model_selection import train_test_split
from custom_layers import MaskAwareSimpleRNN, MaskAwareLSTM

keras = tf.keras

Sequential = keras.Sequential
Embedding = keras.layers.Embedding
SimpleRNN = keras.layers.SimpleRNN
LSTM = keras.layers.LSTM
Dense = keras.layers.Dense
Tokenizer = keras.preprocessing.text.Tokenizer
pad_sequences = keras.preprocessing.sequence.pad_sequences
EarlyStopping = keras.callbacks.EarlyStopping


# --------------------------------------------------
# 1. Configuration
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "quote_dataset.csv"
LEGACY_DATASET_PATH = BASE_DIR / "qoute_dataset.csv"
ARTIFACT_DIR = BASE_DIR / "artifacts"

MAX_VOCAB_SIZE = 10000
EMBEDDING_DIM = 50
RNN_UNITS = 128
MAX_LEN = 20

EPOCHS = 10
BATCH_SIZE = 64
RANDOM_SEED = 42


# --------------------------------------------------
# 2. Load Dataset
# --------------------------------------------------

def load_quotes():

    if not DATASET_PATH.exists():
        if LEGACY_DATASET_PATH.exists():
            dataset_path = LEGACY_DATASET_PATH
        else:
            raise FileNotFoundError(
                f"Dataset not found. Place a CSV at {DATASET_PATH} "
                f"or {LEGACY_DATASET_PATH}"
            )
    else:
        dataset_path = DATASET_PATH

    df = pd.read_csv(dataset_path)

    if "quote" not in df.columns:
        raise ValueError(
            "Your CSV must contain a column named 'quote'."
        )

    quotes = (
        df["quote"]
        .dropna()
        .astype(str)
        .str.strip()
    )

    quotes = quotes[quotes.str.len() > 0].tolist()

    if not quotes:
        raise ValueError("No valid quotes found.")

    print(f"Total quotes loaded: {len(quotes)}")
    print(f"Dataset: {dataset_path.name}")

    return quotes


# --------------------------------------------------
# 3. Tokenization and Sequence Generation
# --------------------------------------------------

def prepare_training_data(quotes):

    tokenizer = Tokenizer(
        num_words=MAX_VOCAB_SIZE,
        oov_token="<OOV>"
    )

    tokenizer.fit_on_texts(quotes)

    sequences = tokenizer.texts_to_sequences(quotes)

    X = []
    y = []

    for seq in sequences:

        if len(seq) < 2:
            continue

        for i in range(1, len(seq)):

            input_seq = seq[:i]
            output_seq = seq[i]

            input_seq = pad_sequences(
                [input_seq],
                maxlen=MAX_LEN,
                padding="pre",
                truncating="pre"
            )[0]

            X.append(input_seq)
            y.append(output_seq)

    if not X:
        raise ValueError("No training sequences were generated.")

    X = np.array(X, dtype=np.int32)
    y = np.array(y, dtype=np.int32)

    vocab_size = min(
        MAX_VOCAB_SIZE,
        len(tokenizer.word_index) + 1
    )

    print("Vocabulary size:", vocab_size)
    print("X shape:", X.shape)
    print("y shape:", y.shape)

    return X, y, tokenizer, vocab_size


# --------------------------------------------------
# 4. Build Model
# --------------------------------------------------




def build_model(model_type, vocab_size):

    inputs = keras.Input(shape=(MAX_LEN,), dtype="int32")

    x = Embedding(
        input_dim=vocab_size,
        output_dim=EMBEDDING_DIM,
        mask_zero=False
    )(inputs)

    mask = keras.ops.not_equal(inputs, 0)

    if model_type == "SimpleRNN":
        x = MaskAwareSimpleRNN(
            units=RNN_UNITS
        )(x, mask=mask)

    elif model_type == "LSTM":
        x = MaskAwareLSTM(
            units=RNN_UNITS
        )(x, mask=mask)

    outputs = Dense(
        units=vocab_size,
        activation="softmax"
    )(x)

    model = keras.Model(
        inputs=inputs,
        outputs=outputs,
        name=f"{model_type}_model"
    )

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model

def predict_next_words(text, model, tokenizer, max_len, top_k=5):
    """Return ranked next-word predictions for a text prompt."""

    if not text or not text.strip():
        raise ValueError("Prompt text cannot be empty.")

    sequence = tokenizer.texts_to_sequences([text.lower()])[0]
    padded = pad_sequences(
        [sequence],
        maxlen=max_len,
        padding="pre",
        truncating="pre"
    )

    probabilities = model.predict(padded, verbose=0)[0]
    top_indices = probabilities.argsort()[-top_k:][::-1]
    index_to_word = tokenizer.index_word

    predictions = []
    for index in top_indices:
        word = index_to_word.get(int(index))
        if word and word != "<OOV>":
            predictions.append({
                "word": word,
                "confidence": float(probabilities[index])
            })

    return predictions


# --------------------------------------------------
# 5. Main Training Function
# --------------------------------------------------

def main():

    tf.keras.utils.set_random_seed(RANDOM_SEED)

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    # Load dataset
    quotes = load_quotes()

    # Prepare data
    X, y, tokenizer, vocab_size = prepare_training_data(quotes)

    # Train-validation split
    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=0.15,
        random_state=RANDOM_SEED
    )

    print("\nTraining samples:", len(X_train))
    print("Validation samples:", len(X_val))

    # Save tokenizer
    with open(ARTIFACT_DIR / "tokenizer.pkl", "wb") as f:
        pickle.dump(tokenizer, f)

    # Save configuration
    config = {
        "vocab_size": int(vocab_size),
        "max_len": MAX_LEN,
        "embedding_dim": EMBEDDING_DIM,
        "rnn_units": RNN_UNITS,
        "dataset": str((DATASET_PATH if DATASET_PATH.exists() else LEGACY_DATASET_PATH).name)
    }

    with open(ARTIFACT_DIR / "config.json", "w") as f:
        json.dump(config, f, indent=4)

    early_stopping = EarlyStopping(
        monitor="val_loss",
        patience=2,
        restore_best_weights=True
    )

    # Train both models
    models = [
        ("SimpleRNN", "simple_rnn_model.keras"),
        ("LSTM", "lstm_model.keras")
    ]
    training_summary = {
        "training_samples": len(X_train),
        "validation_samples": len(X_val),
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "results": {}
    }

    for model_type, filename in models:

        print("\n" + "=" * 50)
        print(f"Training {model_type}")
        print("=" * 50)

        model = build_model(model_type, vocab_size)

        model.summary()

        history = model.fit(
            X_train,
            y_train,
            validation_data=(X_val, y_val),
            epochs=EPOCHS,
            batch_size=BATCH_SIZE,
            callbacks=[early_stopping],
            verbose=1
        )

        # Evaluate model
        loss, accuracy = model.evaluate(
            X_val,
            y_val,
            verbose=0
        )

        print(f"\n{model_type} Results:")
        print("Validation Loss:", loss)
        print("Validation Accuracy:", accuracy)
        training_summary["results"][model_type] = {
            "loss": float(loss),
            "accuracy": float(accuracy)
        }

        # Save model
        model.save(ARTIFACT_DIR / filename)

        print(f"Model saved: {filename}")

    with open(ARTIFACT_DIR / "training_summary.json", "w") as f:
        json.dump(training_summary, f, indent=4)

    print("\nBoth models trained successfully!")


# --------------------------------------------------
# 6. Run
# --------------------------------------------------

if __name__ == "__main__":
    main()
