# 🎙️ Speech Emotion Recognition using CNN-BiLSTM

**[Live Demo](https://ishank-speech-lab.vercel.app/)** | [Health](https://ishank-speech-lab.vercel.app/api/health) | [Metrics](https://ishank-speech-lab.vercel.app/api/metrics)

The hosted application runs the trained CNN-BiLSTM with attention using LiteRT. The public health check executes a zero tensor. SQLite stores per-epoch training and validation accuracy, the eight labels and fitted scaling statistics. Owner-authorized inference sends the first three seconds of mono audio at 22,050 Hz to the server, where librosa extracts the same 262 features across 130 frames as the local training pipeline.

## Prepare a private deployment

Use a trusted local training environment containing the original H5, fitted scaler, label encoder and training log. The converter checks three inputs against Keras before writing the LiteRT file.

```sh
python inference/convert.py models/ser_model.h5 ../speech.tflite
python inference/prepare.py . ../speech-release ../speech.tflite
```

Deploy only the new release directory to Vercel. Keep the sibling `.key` file private and outside source control. The server checks a digest of its random key before accepting any input. To rotate it, prepare a new release and retire the previous deployment. For local testing, install the release's requirements in a Python 3.12 virtual environment and run `python -m uvicorn main:app` from the release directory.

Inputs are processed in memory without application storage. Use only non-sensitive material you have permission to process. Class scores describe dataset labels and cannot determine how someone feels.

## Offline companion

**[Static demo](https://ishank2301.github.io/CodeAlpha_EmotionRecognitionFromSpeech/)**

## Browser feature lab

Explore RMS amplitude and zero-crossing rate on a synthetic noise signal or a local WAV. The browser demo previews preprocessing only. It does not classify emotions or upload audio. Choose a 16-bit PCM WAV up to 8 MiB, mono or stereo, sampled at 8–96 kHz.

The ES modules use the Web Audio API to resample to 22,050 Hz. The lab averages channels, trims or zero-pads to three seconds, then computes 130 centered frames with 2,048 samples per frame and a 512-sample hop. The RMS window uses zero padding and the zero-crossing window repeats boundary samples. Browser resampling can differ slightly from librosa.

Serve the static files with `python -m http.server 8000 --bind 127.0.0.1 --directory web` and visit [localhost](http://127.0.0.1:8000). No API keys, environment variables, training data or Python dependencies are needed for this demo. Run `node --test features.test.mjs` with Node 22 or newer. Publish only the contents of `web/` to the `gh-pages` branch.

## Local model application

The separate Streamlit application requires the training data, Keras model and fitted preprocessing artifacts. Install the dependencies in a virtual environment with `python -m pip install -r requirements.txt`, follow the RAVDESS setup below, run `python train.py` and start `streamlit run app.py`. No external API key is needed.

A Deep Learning based Speech Emotion Recognition (SER) system that classifies human emotions from speech audio using acoustic feature extraction and a CNN-BiLSTM neural network architecture.

---

## Project Overview

This project recognizes emotions from speech recordings by extracting:

- MFCC Features
- Chroma Features
- Mel Spectrogram Features

The extracted features are processed using a hybrid:

**CNN + Bidirectional LSTM**

architecture to capture both local acoustic patterns and temporal dependencies in speech signals.

The model is trained on the RAVDESS emotional speech dataset and runs locally through Streamlit after training.

---

## Features

- Speech Emotion Classification
- Audio Feature Extraction using Librosa
- CNN-BiLSTM Deep Learning Model
- Confusion Matrix Generation
- Classification Report
- Training Accuracy & Loss Curves
- Interactive Streamlit UI
- Real-time Emotion Prediction

---

## Supported Emotions

| Emotion | Label |
|----------|----------|
| Neutral | 01 |
| Calm | 02 |
| Happy | 03 |
| Sad | 04 |
| Angry | 05 |
| Fearful | 06 |
| Disgust | 07 |
| Surprised | 08 |

---

## Dataset

RAVDESS

**Ryerson Audio-Visual Database of Emotional Speech and Song**

Dataset contains:

- 24 Professional Actors
- 8 Emotions
- High Quality Speech Recordings

---

## Tech Stack

### Machine Learning

- TensorFlow / Keras
- CNN
- Bidirectional LSTM

### Audio Processing

- Librosa
- NumPy

### Evaluation

- Scikit-Learn
- Matplotlib
- Seaborn

### Deployment

- Streamlit

---

## Project Structure

```text
Speech-Emotion-Recognition/

├── notebooks/
│   └── SER_Training.ipynb

├── src/
│   ├── config.py
│   ├── feature_extraction.py
│   ├── augment.py
│   ├── model.py
│   ├── evaluate.py
│   └── predict.py

├── models/
│   ├── ser_model.keras
│   └── label_encoder.pkl

├── reports/
│   ├── accuracy_curve.png
│   ├── loss_curve.png
│   ├── confusion_matrix.png
│   └── classification_report.txt

├── app.py

├── requirements.txt
├── README.md
└── .gitignore
```

---

## Installation

Clone the repository

```bash
git clone https://github.com/yourusername/Speech-Emotion-Recognition.git

cd Speech-Emotion-Recognition
```

Create Virtual Environment

```bash
python -m venv venv
```

Activate Environment

Windows

```bash
venv\Scripts\activate
```

Linux / Mac

```bash
source venv/bin/activate
```

Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Training

Run your training notebook or training script.

Model artifacts will be saved in:

```text
models/
```

Generated reports will be saved in:

```text
reports/
```

---

## Run Streamlit Application

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

---

## Model Architecture

```text
Audio
  │
  ▼

Feature Extraction
(MFCC + Chroma + Mel)

  │
  ▼

CNN Layers

  │
  ▼

BiLSTM Layer

  │
  ▼

Dense Layers

  │
  ▼

Softmax

  │
  ▼

Emotion Prediction
```

---

## Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

---

## Future Improvements

- Real-Time Microphone Input
- Transformer-Based SER Models
- Hugging Face Deployment
- Docker Support
- Model Quantization
- Multi-Language Emotion Detection

---

## Author

Ishank Mishra

B.Tech Computer Science Engineering

Machine Learning | Deep Learning | AI Development