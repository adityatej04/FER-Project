# app.py (or server.py)
# Flask backend for Emotion Analysis using DeepFace

import os
import time
import traceback
from collections import deque

import numpy as np
import cv2
from flask import Flask, request, jsonify, render_template, send_from_directory
from flask_cors import CORS
from deepface import DeepFace

app = Flask(__name__)
CORS(app)

# --------- Stability / smoothing config ---------
HISTORY_SIZE = 5               # number of frames in smoothing window
REQUIRED_STABLE_COUNT = 3      # minimum times same emotion must appear

# Global state for smoothing (single-user / single-stream OK)
PRED_HISTORY = deque(maxlen=HISTORY_SIZE)
STABLE_EMOTION = None
STABLE_CONFIDENCE = 0.0

# Canonical 7 emotions we care about
EMOTION_LABELS = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]


# --------- Helpers ---------
def _bytes_to_ndarray(image_bytes: bytes):
    """Decode image bytes into a numpy BGR array (OpenCV)."""
    nparr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    return img


def _select_best_face(result):
    """
    DeepFace.analyze may return:
      - dict  (single face), or
      - list of dicts (multiple faces).
    For multiple faces, prefer the one with highest 'face_confidence' if present.
    """
    if isinstance(result, list):
        if not result:
            return None

        def _fc(d):
            try:
                return float(d.get("face_confidence", 0.0))
            except Exception:
                return 0.0

        return max(result, key=_fc)

    elif isinstance(result, dict):
        return result

    return None


def _extract_emotions(result):
    """
    From DeepFace result, return:
      - dominant_emotion (str or None)
      - dominant_confidence (float, %)
      - emotions_dict: {angry, disgust, fear, happy, sad, surprise, neutral} in %

    If DeepFace gave nothing usable, returns (None, 0.0, {}).
    """
    data = _select_best_face(result)
    if not data:
        return None, 0.0, {}

    raw_emotions = data.get("emotion") or data.get("emotions") or {}
    if not raw_emotions:
        return None, 0.0, {}

    emotions_dict = {}
    for label in EMOTION_LABELS:
        val = float(raw_emotions.get(label, 0.0))
        # If DeepFace returns 0..1, scale to 0..100
        if val <= 1.0:
            val *= 100.0
        emotions_dict[label] = val

    dominant = data.get("dominant_emotion")
    if not dominant or dominant not in EMOTION_LABELS:
        dominant = max(emotions_dict, key=emotions_dict.get)

    conf = emotions_dict.get(dominant, 0.0)
    return dominant.lower(), conf, emotions_dict


def _update_stable_prediction(emotion, confidence):
    """
    Temporal smoothing of predictions.

    - Maintains a history of (emotion, confidence).
    - Stable emotion is updated only when the same emotion appears
      at least REQUIRED_STABLE_COUNT times in the recent window.

    If emotion is None (no-face / unusable), reset and return (None, 0.0).
    """
    global STABLE_EMOTION, STABLE_CONFIDENCE, PRED_HISTORY

    if emotion is None:
        # reset if no usable emotion
        PRED_HISTORY.clear()
        STABLE_EMOTION = None
        STABLE_CONFIDENCE = 0.0
        return None, 0.0

    # Add to history
    PRED_HISTORY.append((emotion, confidence))

    # Find most frequent emotion in history
    emotions_only = [e for (e, _) in PRED_HISTORY]
    candidate = max(set(emotions_only), key=emotions_only.count)
    count_candidate = emotions_only.count(candidate)

    if count_candidate >= REQUIRED_STABLE_COUNT:
        candidate_confs = [c for (e, c) in PRED_HISTORY if e == candidate]
        STABLE_EMOTION = candidate
        STABLE_CONFIDENCE = float(np.mean(candidate_confs))

    return STABLE_EMOTION, STABLE_CONFIDENCE


# --------- Routes ---------
@app.route("/", methods=["GET"])
def home():
    # Renders your uploaded index.html (place it under templates/)
    return render_template("index.html")


# Optional: serve static JS if needed (Flask's /static handles this already)
@app.route("/static/<path:filename>")
def static_files(filename):
    return send_from_directory("static", filename)


@app.route("/predict", methods=["POST"])
def predict():
    """
    Accepts: multipart/form-data with file field 'image'

    Returns:
      - On success (face present, even if uncertainty in emotion):
          {
            success: True,
            emotion: <string>,         # dominant, smoothed or raw
            confidence: <float %>,     # dominant, smoothed or raw
            emotions: {                # probs 0..100 per emotion
              angry: <float>,
              disgust: <float>,
              fear: <float>,
              happy: <float>,
              sad: <float>,
              surprise: <float>,
              neutral: <float>
            },
            time_ms: <float>
          }

      - On real no-face:
          {
            success: False,
            reason: "no_face",
            error: "No face detected."
          }
    """
    try:
        # Validate file
        if "image" not in request.files or request.files["image"].filename == "":
            return jsonify({
                "success": False,
                "reason": "no_image",
                "error": "No image uploaded."
            }), 400

        file_storage = request.files["image"]
        image_bytes = file_storage.read()
        img = _bytes_to_ndarray(image_bytes)

        if img is None:
            return jsonify({
                "success": False,
                "reason": "invalid_image",
                "error": "Invalid image data."
            }), 400

        detector_backend = request.args.get("detector_backend", "opencv")

        started = time.time()
        try:
            # We keep enforce_detection=True to catch real no-face cases
            result = DeepFace.analyze(
                img_path=img,
                actions=["emotion"],
                enforce_detection=True,
                align=True,
                detector_backend=detector_backend
            )
        except Exception as df_err:
            msg = str(df_err)
            print("DeepFace error:", msg)
            msg_lower = msg.lower()

            # Only true no-face errors should return no_face
            hard_no_face_keywords = [
                "face could not be detected",
                "face not found",
                "could not be located",
                "detected face is too small",
                "there is no face"
            ]

            if any(k in msg_lower for k in hard_no_face_keywords):
                _update_stable_prediction(None, 0.0)
                return jsonify({
                    "success": False,
                    "reason": "no_face",
                    "error": "No face detected."
                }), 200

            # Otherwise, treat as unknown emotion (face likely present but DeepFace unsure)
            print("Non-no-face DeepFace error, treating as unknown emotion.")
            raw_emotion, raw_confidence = "unknown", 0.0
            emotions_dict = {e: 0.0 for e in EMOTION_LABELS}
        else:
            # No exception → extract emotions safely
            raw_emotion, raw_confidence, emotions_dict = _extract_emotions(result)

            # If DeepFace gave no usable emotions, still treat as face present
            if not emotions_dict or raw_emotion is None:
                raw_emotion = "unknown"
                raw_confidence = 0.0
                emotions_dict = {e: 0.0 for e in EMOTION_LABELS}

        elapsed_ms = round((time.time() - started) * 1000, 2)

        # Apply smoothing
        emotion, confidence = _update_stable_prediction(raw_emotion, raw_confidence)

        # If smoothing hasn't stabilized yet → return raw emotion
        if emotion is None:
            emotion = raw_emotion
            confidence = raw_confidence

        return jsonify({
            "success": True,
            "emotion": emotion,
            "confidence": round(confidence, 2),
            "emotions": emotions_dict,
            "time_ms": elapsed_ms
        }), 200

    except Exception as e:
        print("Server error:", e)
        traceback.print_exc()
        _update_stable_prediction(None, 0.0)

        return jsonify({
            "success": False,
            "reason": "server_error",
            "error": str(e)
        }), 500


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "5000"))
    app.run(host=host, port=port, debug=True)   