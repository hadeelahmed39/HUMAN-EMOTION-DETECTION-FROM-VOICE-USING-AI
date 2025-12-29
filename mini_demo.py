import os, numpy as np, librosa, tensorflow as tf, gradio as gr

# قلّلي ضجيج Gradio
os.environ["GRADIO_ANALYTICS_ENABLED"] = "0"

CFG = {
    "sr": 16000,
    "duration": 3.0,
    "n_mels": 64,
    "n_fft": 512,
    "hop_length": 160,
    "win_length": 400,
    "labels": ["Happy","Sad","Angry","Neutral"],
    "model_path": "emotion_model.h5"
}

assert os.path.exists(CFG["model_path"]), "Model file not found (emotion_model.h5)."

model = tf.keras.models.load_model(CFG["model_path"])

def preprocess(path):
    # نقرأ ونحوّل 16k أحادي القناة
    y, sr = librosa.load(path, sr=CFG["sr"], mono=True)
    T = int(CFG["sr"]*CFG["duration"])
    if len(y) < T:
        y = np.pad(y, (0, T-len(y)))
    else:
        y = y[:T]
   
    S = librosa.feature.melspectrogram(
        y=y, sr=CFG["sr"],
        n_fft=CFG["n_fft"],
        hop_length=CFG["hop_length"],
        win_length=CFG["win_length"],
        n_mels=CFG["n_mels"],
        power=2.0
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    # توحيد بسيط
    mu, sigma = S_db.mean(), S_db.std() + 1e-6
    X = (S_db - mu) / sigma
    # (1, H, W, 1) للكونف
    X = np.expand_dims(np.expand_dims(X, -1), 0).astype("float32")
    return X

def predict_balanced(audio_filepath):
    if audio_filepath is None or not os.path.exists(audio_filepath):
        return {"Error": 1.0}
    try:
        # 1. استدعاء الدالة اللي تعمل preprocess
        X = preprocess_file(audio_filepath)  # أو preprocess(audio_filepath) حسب الملف
        probs = MODEL.predict(X, verbose=0)[0]  # logits مخرجات النموذج
        
        # 2. تصحيح التوازن (Bias correction) مؤقت
        # نطرح قيمة صغيرة من الفئة الأكثر تكرارًا (مثلاً Happy) لتقليل dominance
        logits_adj = probs.copy()
        logits_adj[0] -= 0.5  # 0 = Happy، غيّري الرقم حسب ترتيب الـ labels عندك
        
        # 3. تحويل إلى احتمالات بعد التعديل
        probs_adj = tf.nn.softmax(logits_adj).numpy()
        
        # 4. رجّع النتائج مع أسماء الفئات
        return {CFG["labels"][i]: float(probs_adj[i]) for i in range(len(CFG["labels"]))}
    
    except Exception as e:
        print("ERROR:", e)
        return {"Error": 1.0}

with gr.Blocks(title="VocalMind • Mini Demo") as demo:
    gr.Markdown("## 🎙️ VocalMind — Emotion from Voice (Mini Demo)\nحمّلي ملف WAV/MP3 مدته ~3 ثواني.")
    inp = gr.Audio(sources=["upload"], type="filepath", label="Upload audio")
    out = gr.Label(num_top_classes=4, label="Predicted probabilities")
    inp.change(fn=predict, inputs=inp, outputs=out)

demo.launch(server_name="127.0.0.1", server_port=7871, share=False, show_api=False)

