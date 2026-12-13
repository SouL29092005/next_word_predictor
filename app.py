import json
import pickle
from pathlib import Path

import os

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import numpy as np
from flask import Flask, jsonify, request, send_from_directory
from custom_layers import MaskAwareSimpleRNN
import tensorflow as tf

keras = tf.keras

load_model = tf.keras.models.load_model
pad_sequences = tf.keras.preprocessing.sequence.pad_sequences


BASE_DIR = Path(__file__).resolve().parent
ARTIFACT_DIR = BASE_DIR / "artifacts"
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"

app = Flask(__name__)

CUSTOM_OBJECTS = {
    "MaskAwareSimpleRNN": MaskAwareSimpleRNN,
    "NextWord>MaskAwareSimpleRNN": MaskAwareSimpleRNN
}

MODELS = {}

def initialize_models():
    MODELS["SimpleRNN"] = load_model(
        ARTIFACT_DIR / "simple_rnn_model.keras",
        custom_objects=CUSTOM_OBJECTS,
        compile=False
    )

    MODELS["LSTM"] = load_model(
        ARTIFACT_DIR / "lstm_model.keras",
        compile=False
    )


@app.after_request
def add_cors_headers(response):
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    return response


def load_artifacts():
    tokenizer_path = ARTIFACT_DIR / "tokenizer.pkl"
    config_path = ARTIFACT_DIR / "config.json"
    summary_path = ARTIFACT_DIR / "training_summary.json"

    missing = [
        path.name for path in (tokenizer_path, config_path)
        if not path.exists()
    ]
    if missing:
        raise FileNotFoundError(
            "Missing model artifacts: " + ", ".join(missing)
            + ". Run `python train_model.py` first."
        )

    with open(tokenizer_path, "rb") as file:
        tokenizer = pickle.load(file)
    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    summary = {}
    if summary_path.exists():
        with open(summary_path, "r", encoding="utf-8") as file:
            summary = json.load(file)

    return tokenizer, config, summary


def predict(text, model_name, top_k):
    tokenizer, config, _ = load_artifacts()
    model_filename = {
        "SimpleRNN": "simple_rnn_model.keras",
        "LSTM": "lstm_model.keras",
    }.get(model_name)

    if not model_filename:
        raise ValueError("Model must be SimpleRNN or LSTM.")

    model_path = ARTIFACT_DIR / model_filename
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model artifact not found: {model_filename}. "
            "Run `python train_model.py` first."
        )

    custom_objects = {
        "MaskAwareSimpleRNN": MaskAwareSimpleRNN,
        "NextWord>MaskAwareSimpleRNN": MaskAwareSimpleRNN
    }

    model = load_model(
        model_path,
        custom_objects=custom_objects,
        compile=False
    )
    sequence = tokenizer.texts_to_sequences([text.lower()])[0]
    padded = pad_sequences(
        [sequence],
        maxlen=int(config["max_len"]),
        padding="pre",
        truncating="pre",
    )
    probabilities = model.predict(padded, verbose=0)[0]

    top_indices = np.argsort(probabilities)[-top_k:][::-1]
    predictions = []
    for index in top_indices:
        word = tokenizer.index_word.get(int(index))
        if word and word != "<OOV>":
            predictions.append({
                "word": word,
                "confidence": round(float(probabilities[index]), 6),
            })

    return predictions


@app.get("/api/status")
def status():
    try:
        _, config, summary = load_artifacts()
        available_models = [
            model_name
            for model_name, filename in (
                ("SimpleRNN", "simple_rnn_model.keras"),
                ("LSTM", "lstm_model.keras"),
            )
            if (ARTIFACT_DIR / filename).exists()
        ]
        return jsonify({
            "ready": bool(available_models),
            "models": available_models,
            "config": config,
            "summary": summary,
        })
    except FileNotFoundError as error:
        return jsonify({"ready": False, "models": [], "error": str(error)}), 503


@app.post("/api/predict")
def predict_endpoint():
    body = request.get_json(silent=True) or {}
    text = str(body.get("text", "")).strip()
    model_name = str(body.get("model", "LSTM"))
    top_k = body.get("top_k", 5)

    if not text:
        return jsonify({"error": "Text is required."}), 400
    if not isinstance(top_k, int) or isinstance(top_k, bool):
        return jsonify({"error": "top_k must be an integer."}), 400

    top_k = min(max(top_k, 1), 10)

    try:
        predictions = predict(text, model_name, top_k)
        return jsonify({
            "prompt": text,
            "model": model_name,
            "predictions": predictions,
        })
    except (FileNotFoundError, ValueError) as error:
        return jsonify({"error": str(error)}), 400
    except Exception as error:
        app.logger.exception("Prediction failed")
        return jsonify({"error": f"Prediction failed: {error}"}), 500


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path):
    if FRONTEND_DIST.exists():
        requested_file = FRONTEND_DIST / path
        if path and requested_file.is_file():
            return send_from_directory(FRONTEND_DIST, path)
        return send_from_directory(FRONTEND_DIST, "index.html")
    return jsonify({
        "message": "Next Word Prediction API",
        "endpoints": ["/api/status", "/api/predict"],
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
