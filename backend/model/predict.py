import os
import joblib
import numpy as np

MODEL_PATH = os.path.join(os.path.dirname(__file__), "pipeline.pkl")

_pipeline = None


def load_model():
    global _pipeline
    if _pipeline is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. "
                "Please run your training script first and save the model."
            )
        _pipeline = joblib.load(MODEL_PATH)
    return _pipeline


def predict_single(features: list) -> dict:
    pipeline = load_model()
    X = np.array(features, dtype=float).reshape(1, -1)
    proba = pipeline.predict_proba(X)[0][1]
    label = int(proba > 0.35)
    return {
        "label": label,
        "probability": round(float(proba), 6),
        "is_attack": bool(label),
        "classification": "ATTACK" if label else "BENIGN",
    }


def predict_batch(samples: list) -> list:
    pipeline = load_model()
    X = np.array(samples, dtype=float)
    probas = pipeline.predict_proba(X)[:, 1]
    results = []
    for i, proba in enumerate(probas):
        label = int(proba > 0.35)
        results.append({
            "index": i,
            "label": label,
            "probability": round(float(proba), 6),
            "is_attack": bool(label),
            "classification": "ATTACK" if label else "BENIGN",
        })
    return results