import cv2
import numpy as np
from flask import Flask, render_template, Response
import os
import tensorflow as tf   # using tf.keras from TensorFlow 2.10.1
import sounddevice as sd
import wave
import librosa
import joblib

app = Flask(__name__)

# Paths
MODEL_PATH = os.path.join("model", "model.hdf5")
HAAR_PATH = "haarcascade_frontalface_default.xml"
CONF_MODEL_PATH = os.path.join("model", "confidence_model.pkl")

# Load models
emotion_model = tf.keras.models.load_model(MODEL_PATH)
confidence_model = joblib.load(CONF_MODEL_PATH)

# Load face detector
face_cascade = cv2.CascadeClassifier(HAAR_PATH)

# Emotion labels
emotion_labels = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

# Input size
input_shape = emotion_model.input_shape
img_size = input_shape[1]
print("✅ Emotion model expects size:", img_size)


# ------------------ Emotion Detection ------------------
def generate_frames():
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            roi = gray[y:y+h, x:x+w]

            try:
                roi = cv2.resize(roi, (img_size, img_size))
                roi = roi / 255.0
                roi = roi.reshape(1, img_size, img_size, 1)

                pred = emotion_model.predict(roi, verbose=0)
                emotion = emotion_labels[np.argmax(pred)]
                print("🎯 Emotion:", emotion)

            except Exception as e:
                emotion = "Error"
                print("⚠️ Prediction error:", e)

            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, emotion, (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2,
                        (255, 255, 255), 3)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# ------------------ Audio Recording ------------------
def record_audio(filename="speech.wav", duration=5, fs=16000):
    print("🎙️ Recording...")
    audio = sd.rec(int(duration * fs), samplerate=fs, channels=1)
    sd.wait()
    print("✅ Recording finished")
    with wave.open(filename, 'wb') as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(fs)
        wf.writeframes(audio.tobytes())


def extract_features(filename="speech.wav"):
    y, sr = librosa.load(filename)
    features = []
    rms = np.mean(librosa.feature.rms(y=y))
    features.append(rms)
    pitches, magnitudes = librosa.piptrack(y=y, sr=sr)
    pitch = np.mean(pitches[pitches > 0]) if np.any(pitches > 0) else 0
    features.append(pitch)
    zcr = np.mean(librosa.feature.zero_crossing_rate(y))
    features.append(zcr)
    return np.array(features).reshape(1, -1)


def predict_confidence(features):
    score = confidence_model.predict_proba(features)[0][1]
    return round(score * 100, 2)


# ------------------ Flask Routes ------------------
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/video')
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/audio')
def audio():
    record_audio("speech.wav", duration=5)
    features = extract_features("speech.wav")
    confidence = predict_confidence(features)
    return f"🎤 Confidence Level: {confidence}%"


if __name__ == "__main__":
    app.run(debug=True)
