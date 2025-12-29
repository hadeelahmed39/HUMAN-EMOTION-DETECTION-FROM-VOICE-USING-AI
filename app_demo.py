# app_demo_tf.py
# ديمو بواجهة Gradio Blocks لتحليل المشاعر من الصوت باستخدام TensorFlow (emotion_model.h5)
# يعمل على Python 3.11 بدون audioop-lts

import os
import numpy as np
import tensorflow as tf
import librosa
import gradio as gr

CFG = {
    "sr": 16000,
    "duration": 3.0,
    "n_mels": 64,
    "n_fft": 512,
    "hop_length": 160,
    "win_length": 400,
    "labels": ["Happy", "Sad", "Angry", "Neutral"],
    "model_path": os.path.join(os.path.dirname(__file__), "emotion_model.h5"),
}

assert os.path.exists(CFG["model_path"]), (
    f"Model file not found at {CFG['model_path']} — ضعي emotion_model.h5 في نفس مجلد هذا الملف."
)
MODEL = tf.keras.models.load_model(CFG["model_path"], compile=False)

def load_and_fix(path, sr_target, duration):
    y, sr = librosa.load(path, sr=sr_target, mono=True)
    target_len = int(sr_target * duration)
    if len(y) < target_len:
        y = np.pad(y, (0, target_len - len(y)), mode="constant")
    else:
        y = y[:target_len]
    return y

def wav_to_logmel(y, sr, n_mels, n_fft, hop_length, win_length):
    S = librosa.feature.melspectrogram(
        y=y, sr=sr, n_mels=n_mels, n_fft=n_fft,
        hop_length=hop_length, win_length=win_length, power=2.0
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    S_norm = (S_db - S_db.min()) / (S_db.max() - S_db.min() + 1e-8)
    S_norm = np.expand_dims(S_norm, axis=-1).astype("float32")
    return S_norm

def preprocess_file(path):
    y = load_and_fix(path, CFG["sr"], CFG["duration"])
    feat = wav_to_logmel(
        y, CFG["sr"], CFG["n_mels"], CFG["n_fft"], CFG["hop_length"], CFG["win_length"]
    )
    return np.expand_dims(feat, axis=0)

def predict_audio(file_path):
    if file_path is None or not os.path.exists(file_path):
        return {"Error": 1.0}
    try:
        x = preprocess_file(file_path)
        logits = MODEL.predict(x, verbose=0)[0]

        # تعديل مؤقت للتوازن
        logits[0] -= 0.7   # خصم من "Happy"
        logits[2] += 0.5   # تعزيز "Angry"
        logits[1] += 0.2   # تعزيز "Sad"
        logits[3] += 0.1   # تعزيز "Neutral"

        probs = tf.nn.softmax(logits).numpy()
        return {CFG["labels"][i]: float(probs[i]) for i in range(len(CFG["labels"]))}
    except Exception as e:
        print("ERROR:", e)
        return {"Error": 1.0}


with gr.Blocks(title="VocalMind (TF) — Emotion from Voice") as demo:
    gr.Markdown(
        """
# 🎧 VocalMind — Emotion Detection (TensorFlow)
ارفع/اختَر ملف صوتي قصير (≤ 3 ثوانٍ) وسيعرض النموذج احتمالات المشاعر.
        """
    )
    with gr.Row():
        inp = gr.Audio(
            sources=["upload", "microphone"],
            type="filepath",
            label="ملف صوتي أو تسجيل",
        )
        out = gr.Label(label="التنبؤات (Probabilities)", num_top_classes=4)
    btn = gr.Button("تحليل المقطع 🎯")
    btn.click(fn=predict_audio, inputs=inp, outputs=out)

if __name__ == "__main__":
    port = int(os.environ.get("GRADIO_SERVER_PORT", "7885"))
    try:
        demo.launch(
            server_name="127.0.0.1",
            server_port=port,
            share=False,
            show_api=False  # لتفادي مشكلة json schema اللي ظهرت سابقاً
        )
    except OSError:
        demo.launch(
            server_name="127.0.0.1",
            server_port=port + 1,
            share=False,
            show_api=False
        )
