# VocalMind – AI Speech Emotion Recognition (VS Code Project)

This project detects emotions (Happy, Sad, Angry, Neutral) from short voice clips (~3 seconds) using Log-Mel spectrograms and a CNN model.

## Quick Start

1. **Install Python** (3.10+ recommended) and **VS Code**.
2. Unzip this project. Open the folder in VS Code.
3. Create a virtual environment (recommended):

   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   ```

4. Install requirements:

   ```bash
   pip install -r requirements.txt
   ```

5. Put training audio into `data/Happy`, `data/Sad`, `data/Angry`, `data/Neutral`
   (WAV recommended; MP3 works too). ~3s per clip is ideal.

6. Train the model:

   ```bash
   python train_model.py
   ```

   This will create `emotion_model.h5` at the project root.

7. Run the demo app (Gradio UI):

   ```bash
   python app_demo.py
   ```

   Open http://127.0.0.1:7860 and upload a short voice clip.

## Notes

- You can start with the RAVDESS dataset (copy the relevant WAV files into the class folders).
- If you have few samples, consider data augmentation (future work).
- For best results, ensure balanced classes and multiple speakers.
