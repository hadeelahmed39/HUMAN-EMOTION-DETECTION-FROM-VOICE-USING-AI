# app_demo_tf.py — VocalMind TF demo (original, stable)
import os
import numpy as np
import tensorflow as tf
import wave
import audioop
import gradio as gr

# ---- Configuration ----
CFG = {
    "sr": 16000,
    "duration": 3.0,
    "n_mels": 64,
    "n_fft": 512,
    "hop": 160,
    "win": 400,
    "labels": ["Happy", "Sad", "Angry", "Neutral"],
    "model_path": "emotion_model.h5"
}

# ---- Load model ----
assert os.path.exists(CFG["model_path"]), f"Model not found at {CFG['model_path']}"
MODEL = tf.keras.models.load_model(CFG["model_path"], compile=False)

# ---- Helper functions ----
def read_wav_safe(path, target_sr=16000):
    """Read WAV robustly, mono, float32 normalized [-1,1]"""
    with wave.open(path, "rb") as wf:
        frames = wf.readframes(wf.getnframes())
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        sr = wf.getframerate()

    if sampwidth != 2:
        frames = audioop.lin2lin(frames, sampwidth, 2)
    if channels > 1:
        frames = audioop.tomono(frames, 2, 0.5, 0.5)
    if sr != target_sr:
        frames = audioop.ratecv(frames, 2, 1, sr, target_sr, None)[0]

    audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
    return audio

def logmel_tf(y):
    y = tf.convert_to_tensor(y, dtype=tf.float32)
    stft = tf.signal.stft(y, frame_length=CFG["win"], frame_step=CFG["hop"], fft_length=CFG["n_fft"])
    power = tf.square(tf.abs(stft))
    mel_fb = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=CFG["n_mels"],
        num_spectrogram_bins=CFG["n_fft"] // 2 + 1,
        sample_rate=CFG["sr"],
        lower_edge_hertz=20.0,
        upper_edge_hertz=CFG["sr"] / 2.0
    )
    mel = tf.matmul(power, mel_fb)
    mel = tf.math.log(mel + 1e-6)
    mel = tf.transpose(mel)
    return mel[tf.newaxis, ..., tf.newaxis]

def preprocess_file(path):
    audio = read_wav_safe(path, target_sr=CFG["sr"])
    T = int(CFG["sr"] * CFG["duration"])
    if len(audio) < T:
        audio = np.pad(audio, (0, T - len(audio)))
    else:
        audio = audio[:T]
    maxv = np.max(np.abs(audio))
    if maxv > 0:
        audio = audio / maxv
    return logmel_tf(audio)

EMOJIS = {
    "Happy": "😊",
    "Sad": "😢",
    "Angry": "😠",
    "Neutral": "😐"
}

def predict_audio(file_path):
    if file_path is None or not os.path.exists(file_path):
        return {"Error": 1.0}
    try:
        x = preprocess_file(file_path)
        probs = MODEL(x, training=False)[0].numpy()
        # نرجع القيم مع الإيموجي
        return {f"{EMOJIS[label]} {label}": float(probs[i]) for i, label in enumerate(CFG["labels"])}
    except Exception:
        return {"Error": 1.0}

# ---- Gradio UI ----
with gr.Blocks(title="VocalMind — Speech Emotion Recognition") as demo:
    gr.Markdown("### 🎧 VocalMind — Emotion Detection (TensorFlow)")
    with gr.Row():
        inp = gr.Audio(label="Upload WAV (~3s)", type="filepath")
        out = gr.Label(label="Predicted emotion", num_top_classes=4)
    btn = gr.Button("Analyze")
    btn.click(fn=predict_audio, inputs=inp, outputs=out)

if __name__ == "__main__":

    demo.launch(server_name="127.0.0.1", server_port=4564, share=False)