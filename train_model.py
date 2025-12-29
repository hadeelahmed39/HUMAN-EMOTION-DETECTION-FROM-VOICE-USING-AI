# fast_train_tf.py — إعادة تدريب سريع مع بيانات قليلة
import os, glob, numpy as np, librosa, tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.model_selection import train_test_split

CFG = {
    "sr":16000, "duration":3.0, "n_mels":64, "n_fft":512, "hop":160, "win":400,
    "labels":["Happy","Sad","Angry","Neutral"], "data_dir":"data",
    "epochs":6, "bs":8, "model_path":"emotion_model.h5"  # سريع للتجربة
}

def load_audio(path):
    y,_ = librosa.load(path, sr=CFG["sr"], mono=True)
    T = int(CFG["sr"]*CFG["duration"])
    if len(y)<T:
        y = np.pad(y,(0,T-len(y)))
    else:
        y = y[:T]
    # normalize
    if np.max(np.abs(y))>0: y = y/np.max(np.abs(y))
    return y

def augment_audio(y):
    # تغيير سرعة الصوت قليلا ±10%
    speed_factor = np.random.uniform(0.9, 1.1)
    return librosa.effects.time_stretch(y, speed_factor)

def logmel(y):
    S = librosa.feature.melspectrogram(
        y=y, sr=CFG["sr"], n_mels=CFG["n_mels"], n_fft=CFG["n_fft"],
        hop_length=CFG["hop"], win_length=CFG["win"], power=2.0
    )
    S_db = librosa.power_to_db(S, ref=np.max)
    # توحيد بسيط
    mu, sigma = S_db.mean(), S_db.std()+1e-6
    X = (S_db-mu)/sigma
    return X

def load_dataset():
    X, Y = [], []
    lab2i = {l:i for i,l in enumerate(CFG["labels"])}
    for lab in CFG["labels"]:
        files = glob.glob(os.path.join(CFG["data_dir"], lab, "*.wav"))
        # ناخذ فقط أول 5 ملفات للتجربة السريعة
        files = files[:5]
        for fp in files:
            y = load_audio(fp)
            X.append(logmel(y))
            # إضافة نسخة Augmented
            y_aug = augment_audio(y)
            X.append(logmel(y_aug))
            Y.append(lab2i[lab])
            Y.append(lab2i[lab])
    X = np.array(X)[...,np.newaxis]
    Y = tf.keras.utils.to_categorical(np.array(Y), num_classes=len(CFG["labels"]))
    return X, Y

if __name__ == "__main__":
    X, Y = load_dataset()
    Xtr, Xval, ytr, yval = train_test_split(X,Y,test_size=0.2,random_state=42,stratify=Y)

    inp = layers.Input(shape=Xtr.shape[1:])
    x = layers.Conv2D(32,(3,3),activation='relu',padding='same')(inp)
    x = layers.MaxPool2D((2,2))(x)
    x = layers.Conv2D(64,(3,3),activation='relu',padding='same')(x)
    x = layers.MaxPool2D((2,2))(x)
    x = layers.GlobalAveragePooling2D()(x)
    out = layers.Dense(len(CFG["labels"]),activation='softmax')(x)
    model = models.Model(inp,out)
    model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
    model.fit(Xtr,ytr,validation_data=(Xval,yval),epochs=CFG["epochs"],batch_size=CFG["bs"])

    model.save(CFG["model_path"])
    print("✅ نموذج جديد تم حفظه:", CFG["model_path"])
