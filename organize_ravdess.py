import os, glob, shutil, sys

# RAW_DIR: مجلد RAVDESS المفكوك
RAW_DIR = sys.argv[1] if len(sys.argv) > 1 else r"C:\Users\user\Downloads\Audio_Speech_Actors_01-24"
BASE = os.getcwd()
DST = os.path.join(BASE, "data")
os.makedirs(DST, exist_ok=True)
for lab in ["Happy","Sad","Angry","Neutral"]:
    os.makedirs(os.path.join(DST, lab), exist_ok=True)

def emotion_from_filename(fn):
    # مثال: 03-01-05-01-01-01-01.wav → الجزء الثالث (index 2) هو كود المشاعر
    parts = os.path.basename(fn).split('-')
    if len(parts) < 3:
        return None
    code = parts[2]
    return {"01":"Neutral","03":"Happy","04":"Sad","05":"Angry"}.get(code)

moved = {"Happy":0,"Sad":0,"Angry":0,"Neutral":0,"skip":0}
for fp in glob.glob(os.path.join(RAW_DIR, "**", "*.wav"), recursive=True):
    emo = emotion_from_filename(fp)
    if emo:
        dst = os.path.join(DST, emo, os.path.basename(fp))
        if not os.path.exists(dst):
            shutil.copy2(fp, dst)
            moved[emo]+=1
    else:
        moved["skip"] += 1

print("✅ Done distributing:")
for k,v in moved.items():
    print(f"{k}: {v}")
print("Data dir:", DST)
