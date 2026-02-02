# 🤚 Sign Language Detector

A real-time sign language recognition system using MediaPipe hand landmarks and an LSTM neural network. Detects hand gestures via webcam and translates them into text, building sentences in real time.

---

## 📁 Project Structure

```
sign_language_project/
├── 1_collect_data.py      →  Collects hand landmark data via webcam
├── 2_train_model.py       →  Trains an LSTM model on collected data
├── 3_run_detector.py      →  Real-time detection (standalone OpenCV window)
├── 4_app.py               →  Streamlit web app (browser-based)
├── requirements.txt       →  All Python dependencies
├── README.md              →  This file
└── dataset/               →  Created automatically when you collect data
    ├── hello/             →  Contains .npy files (landmark sequences)
    ├── thank_you/
    └── ...
```

---

## ⚙️ Setup

**1. Create and activate a virtual environment:**
```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac/Linux
```

**2. Install dependencies (install in this exact order):**
```bash
pip install numpy==1.26.4
pip install opencv-python==4.9.0.80
pip install mediapipe==0.10.14
pip install tensorflow scikit-learn
pip install streamlit streamlit-webrtc av
```

> ⚠️ **Important:** NumPy must stay at 1.26.4. Do NOT upgrade it — MediaPipe 0.10.14 breaks with NumPy 2.x.

---

## 🚀 How To Run (Step by Step)

### Phase 1 — Collect Data
```bash
python 1_collect_data.py
```
- A webcam window opens
- You'll record **100 samples** for each of the **20 signs**
- For each sample, a 3-second countdown appears, then you perform the sign
- Progress is saved automatically — you can stop and resume anytime
- Data is saved in `dataset/<sign_name>/*.npy`

### Phase 2 — Train Model
```bash
python 2_train_model.py
```
- Loads all data from `dataset/`
- Trains an LSTM neural network
- Prints accuracy and a classification report
- Saves `model.keras` and `label_encoder.json`

### Phase 3 — Run Detector (OpenCV)
```bash
python 3_run_detector.py
```
- Opens a webcam window with real-time detection
- Shows detected sign, confidence score, and accumulated sentence
- Controls: `q` to quit, `c` to clear sentence

### Phase 4 — Run Web App (Streamlit)
```bash
streamlit run 4_app.py
```
- Opens in your browser (usually http://localhost:8501)
- Polished dark UI with webcam, detection display, and sentence builder
- Requires `model.keras` and `label_encoder.json` to be in the same folder

---

## 🖐️ Supported Signs (20)

| Sign | Sign | Sign | Sign |
|------|------|------|------|
| Hello | Thank You | Please | Sorry |
| Yes | No | Good | Bad |
| Help | Water | Food | Name |
| How | What | Where | Love |
| Family | Student | Teacher | Pakistan |

---

## 🧠 How It Works

```
Webcam  →  MediaPipe  →  Hand Landmarks  →  LSTM Model  →  Sign Label
  📷         🤚              126 values         🧠            📝
             (21 per hand × 3 coords × 2 hands)
```

1. **MediaPipe** detects your hands and extracts **21 landmarks per hand** (fingertips, knuckles, palm, wrist) — each with x, y, z coordinates.
2. Both hands are captured simultaneously (126 values per frame).
3. **30 consecutive frames** of landmarks form one "sequence" — this captures the motion of the gesture over time.
4. The **LSTM model** analyzes the sequence and predicts which sign is being performed.
5. Predictions above a **70% confidence threshold** are accepted and added to the sentence.

---

## 📊 Tips for Best Results

- **Lighting:** Use good, even lighting. Avoid harsh shadows on your hands.
- **Distance:** Keep your hands about 1-2 feet from the camera.
- **Hold signs steady:** Hold each sign for about 1 second.
- **Clean background:** A plain background helps MediaPipe detect hands more reliably.
- **Recording quality:** When collecting data, record from different angles and positions for better generalization.

---

## 🔧 Troubleshooting

| Problem | Solution |
|--------|----------|
| NumPy version error | Run `pip install numpy==1.26.4 --force-reinstall --no-deps` |
| `cv2` has no `__version__` | Uninstall all opencv packages, reinstall only `opencv-python==4.9.0.80` |
| MediaPipe `solutions` not found | Use `mediapipe==0.10.14` specifically |
| Low accuracy | Collect more samples, ensure good lighting, try different angles |
| Streamlit webcam not working | Check browser permissions, try Chrome |

---

## 📈 Improving the Project

- **Add more signs:** Edit the `SIGNS` list in `1_collect_data.py` and collect new data
- **Increase samples:** Change `SAMPLES_PER_SIGN` for more training data
- **Tune confidence:** Adjust `CONFIDENCE_THRESHOLD` in the detector scripts
- **Deploy online:** Push to GitHub and deploy on Streamlit Cloud (free tier available)
