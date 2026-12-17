
from pathlib import Path

import joblib
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

from audio_features import extract_features
from genre_classifier import predict_genre
from youtube_audio import is_youtube_url, download_youtube_audio

BASE = Path(__file__).resolve().parent
MODEL_PATH = BASE / "model" / "deam_mood_model.joblib"

UPLOADS = BASE / "data" / "uploads"
UPLOADS.mkdir(parents=True, exist_ok=True)

ALLOWED = {"mp3", "wav", "ogg", "flac", "m4a"}

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 25 * 1024 * 1024


def mood_name(v, a):
    if a >= 6.5 and v >= 5.0:
        return "Energetic"
    if v >= 5.5 and a >= 5.5:
        return "Happy"
    if v >= 5.5 and a < 5.5:
        return "Romantic"
    if v < 4.5 and a < 5.0:
        return "Nostalgic"
    if v < 5.0:
        return "Sad"
    return "Calm"


def analyze(path):
    if not MODEL_PATH.exists():
        raise RuntimeError("Mood model not found. Run python train_model.py first.")

    bundle = joblib.load(MODEL_PATH)
    features = extract_features(path, bundle["descriptors"])
    X = features.reindex(columns=bundle["feature_cols"])

    missing = X.isna().sum(axis=1).iloc[0]
    if missing > len(bundle["feature_cols"]) * 0.25:
        raise RuntimeError("Could not extract enough audio features. Try another song.")

    valence = float(bundle["models"]["valence_mean"].predict(X)[0])
    arousal = float(bundle["models"]["arousal_mean"].predict(X)[0])

    valence = max(1, min(9, valence))
    arousal = max(1, min(9, arousal))

    return {
        "mood": mood_name(valence, arousal),
        "valence": round(valence, 2),
        "arousal": round(arousal, 2)
    }


@app.get("/")
def home():
    return render_template("index.html")


@app.post("/analyze")
def analyze_route():
    path = None

    try:
        audio_file = request.files.get("audio")
        audio_url = (request.form.get("audio_url") or "").strip()

        if audio_file and audio_file.filename:
            filename = secure_filename(audio_file.filename)
            ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""

            if ext not in ALLOWED:
                return jsonify(error="Please upload MP3, WAV, OGG, FLAC or M4A."), 400

            path = UPLOADS / filename
            audio_file.save(path)

        elif audio_url:
            if is_youtube_url(audio_url):
                path, source_title = download_youtube_audio(audio_url, UPLOADS)
            else:
                return jsonify(
                    error="Please enter a valid YouTube video URL or upload an audio file."
                ), 400

        else:
            return jsonify(
                error="Please upload a song or paste a YouTube URL."
            ), 400

        prediction = analyze(path)

        genre_result = predict_genre(path)
        prediction["genre"] = genre_result["genre"]
        prediction["genre_confidence"] = genre_result["confidence"]

        if audio_url and is_youtube_url(audio_url):
            prediction["source_title"] = source_title

        return jsonify(result=prediction)

    except Exception as error:
        return jsonify(error=str(error)), 400

    finally:
        if path and path.exists():
            try:
                path.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    app.run(debug=True)
