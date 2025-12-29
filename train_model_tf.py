# train_model_tf.py — robust logging + NumPy resample + guaranteed save
import os, glob, traceback
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import soundfile as sf

CFG = {
    "sr": 16000, "duration": 3.0,
    "n_mels": 64, "n_fft": 512, "hop": 160, "win": 400,
    "labels": ["Happy", "Sad", "Angry", "Neutral"],
    "data_dir": "data",
    "epochs": 12, "bs": 32,
    "model_path": "emotion_model.h5",
}

def load_wav_safe(path, sr_target=CFG["sr"], dur=CFG["duration"]):
    # skip tiny/corrupt files
    try:
        if os.path.getsize(path) < 2048:
            return None
    except:
        return None

    try:
        y, sr = sf.read(path, dtype="float32", always_2d=False)
    except Exception:
        return None
    if y is None or (hasattr(y, "size") and y.size == 0):
        return None
    if getattr(y, "ndim", 1) == 2:
        y = y.mean(axis=1)

    y = np.asarray(y, dtype=np.float32)
    if y.size == 0:
        return None

    # Resample by linear interpolation to fixed length T = sr_target * dur
    T = int(sr_target * dur)
    x_old = np.linspace(0.0, 1.0, num=y.shape[0], endpoint=False)
    x_new = np.linspace(0.0, 1.0, num=T, endpoint=False)
    y_rs = np.interp(x_new, x_old, y).astype(np.float32)

    m = np.max(np.abs(y_rs))
    if m > 0:
        y_rs = y_rs / m
    return y_rs  # shape (T,)

def logmel_tf_np(y_1d):
    # y_1d: np.float32 (T,)
    y = tf.convert_to_tensor(y_1d, dtype=tf.float32)
    stft = tf.signal.stft(y, frame_length=CFG["win"], frame_step=CFG["hop"], fft_length=CFG["n_fft"])
    power = tf.square(tf.abs(stft))
    mel_fb = tf.signal.linear_to_mel_weight_matrix(
        num_mel_bins=CFG["n_mels"],
        num_spectrogram_bins=CFG["n_fft"] // 2 + 1,
        sample_rate=CFG["sr"],
        lower_edge_hertz=0.0,
        upper_edge_hertz=CFG["sr"] / 2,
    )
    mel = tf.matmul(power, mel_fb)
    mel = tf.math.log(mel + 1e-10)
    mel = tf.transpose(mel)  # (mel, frames)
    return mel.numpy()

def build_model(input_shape, n_classes):
    inp = layers.Input(shape=input_shape)  # (mel, frames, 1)
    x = layers.Conv2D(64, (3,3), padding='same', activation='relu')(inp); x = layers.MaxPool2D((2,2))(x)
    x = layers.Conv2D(128,(3,3), padding='same', activation='relu')(x); x = layers.MaxPool2D((2,2))(x)
    x = layers.Dropout(0.35)(x)
    x = layers.GlobalAveragePooling2D()(x)
    out = layers.Dense(n_classes, activation='softmax')(x)
    m = models.Model(inp, out)
    m.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    return m

def main():
    cwd = os.getcwd()
    save_path = os.path.abspath(CFG["model_path"])
    print("📌 CWD:", cwd)
    print("🧩 Will save model to:", save_path)
    print("⚙️  Starting dataset loading...")
    print("📂 Data dir:", os.path.abspath(CFG["data_dir"]))

    # Count files per class (WAV only)
    counts_fs = {}
    for lab in CFG["labels"]:
        files = glob.glob(os.path.join(CFG["data_dir"], lab, "*.wav"))
        counts_fs[lab] = len(files)
        print(f"📁 {lab}: {len(files)} wav files")
    total_files = sum(counts_fs.values())
    if total_files == 0:
        raise RuntimeError("No WAV files found at all under data/<class>/.")

    # Load features
    X, Y = [], []
    lab2i = {l:i for i,l in enumerate(CFG["labels"])}
    skipped, errors_logged = 0, 0

    for lab in CFG["labels"]:
        files = glob.glob(os.path.join(CFG["data_dir"], lab, "*.wav"))
        for fp in files:
            try:
                y = load_wav_safe(fp)
                if y is None:
                    skipped += 1
                    continue
                mel = logmel_tf_np(y)  # (mel, frames)
                X.append(mel)
                Y.append(lab2i[lab])
            except Exception as e:
                skipped += 1
                if errors_logged < 5:
                    print(f"⚠️  Skip {os.path.basename(fp)} due to error: {e}")
                    errors_logged += 1

    print("✅ Usable counts:",
          {k: sum(1 for i,l in enumerate(Y) if l == lab2i[k]) for k in CFG["labels"]},
          "| Skipped bad files:", skipped)

    if not X:
        raise RuntimeError("No valid WAV files after filtering. Please add clean WAVs.")

    # Shape & split
    X = np.array(X)[..., np.newaxis]  # (N, mel, frames, 1)
    Y = tf.keras.utils.to_categorical(np.array(Y), num_classes=len(CFG["labels"]))
    print("🔹 X shape:", X.shape, "| Y shape:", Y.shape)

    Xtr, Xval, ytr, yval = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)
    print("🔸 Train:", Xtr.shape, " Val:", Xval.shape)

    # Train
    model = build_model(Xtr.shape[1:], len(CFG["labels"]))
    hist = model.fit(Xtr, ytr, validation_data=(Xval, yval),
                     epochs=CFG["epochs"], batch_size=CFG["bs"])
    # Evaluate (optional)
    y_pred = model.predict(Xval, verbose=0)
    print(classification_report(np.argmax(yval,1), np.argmax(y_pred,1), target_names=CFG["labels"]))
    print(confusion_matrix(np.argmax(yval,1), np.argmax(y_pred,1)))

    # Save
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    model.save(save_path)
    print("🎯 SAVED:", save_path)
    print("📦 File size (bytes):", os.path.getsize(save_path))

if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("❌ FATAL:", repr(e))
        print(traceback.format_exc())
        raise
