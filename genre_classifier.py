
from pathlib import Path
import importlib.util
import json

import librosa
import torch

from huggingface_hub import hf_hub_download


REPO = "anmolsehgal/gtzan-genre-cnn"

_model = None
_predict_song = None
_preprocess = None


def load_genre_model():
    global _model, _predict_song, _preprocess

    if _model is not None:
        return

    print("Loading music genre model...")

    # Download the model's original architecture code.
    code_path = hf_hub_download(
        repo_id=REPO,
        filename="genre_cnn.py"
    )

    spec = importlib.util.spec_from_file_location(
        "genre_cnn",
        code_path
    )

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    # Load the pretrained model.
    _model = module.GenreCNN.from_pretrained(REPO)
    _model.eval()

    # Load audio preprocessing settings and genre labels.
    preprocess_path = hf_hub_download(
        repo_id=REPO,
        filename="preprocess.json"
    )

    with open(preprocess_path, "r", encoding="utf-8") as file:
        _preprocess = json.load(file)

    _predict_song = module.predict_song

    print("Genre model loaded successfully.")


def predict_genre(audio_path):
    load_genre_model()

    # Read audio as 16 kHz mono.
    audio, _ = librosa.load(
        str(audio_path),
        sr=16000,
        mono=True
    )

    if len(audio) < 16000:
        raise ValueError("Audio must be at least one second long.")

    probabilities = _predict_song(
        _model,
        audio,
        _preprocess["mean"],
        _preprocess["std"]
    )

    index = int(probabilities.argmax())

    return {
        "genre": _preprocess["labels"][str(index)],
        "confidence": round(float(probabilities[index]) * 100, 2)
    }
