# 🎙️ Speech Emotion Recognition using CNN-BiLSTM

**[Live Demo](https://ishank-speech-lab.vercel.app/)** | [Health](https://ishank-speech-lab.vercel.app/api/health) | [Metrics](https://ishank-speech-lab.vercel.app/api/metrics)

The hosted application runs the trained CNN-BiLSTM with attention using LiteRT. The public health check executes a zero tensor. SQLite stores per-epoch training and validation accuracy, the eight labels and fitted scaling statistics. Owner-authorized inference sends the first three seconds of mono audio at 22,050 Hz to the server, where librosa extracts the same 262 features across 130 frames as the local training pipeline.

## Next-stage engineering plan

[Engineering roadmap](ROADMAP.md) · Planned work in delivery order

1. Check the audio contract and model conversion end to end.
2. Build a private LiteRT image with matched preprocessing artifacts.
3. Measure cold starts, feature extraction and speaker-held-out quality.
4. Offer a local check for silence, clipping and truncation.

## Validate a release

After preparing the release, install its requirements and `httpx`. From this checkout run `python inference/check_release.py ../speech-release` to exercise the packaged model, reference preprocessing, SQLite scaler, label order, and API error paths. The browser sends 66,150 little-endian float32 samples. Empty or silent audio is rejected before expensive extraction. With Chrome and Python Playwright installed, set SPEECH_LAB_OWNER_KEY privately and run python inference/check_browser.py against the deployment. It checks the exact sample count and byte order using generated noise.

## Prepare a private deployment

Use a trusted local training environment containing the original H5, fitted scaler, label encoder and training log. The converter checks three seeded tensors and three synthetic waveform fixtures against Keras before writing the LiteRT file.

```sh
python inference/convert.py models/ser_model.h5 ../speech.tflite
python inference/prepare.py . ../speech-release ../speech.tflite
```

Deploy only the new release directory to Vercel. Keep the sibling `.key` file private and outside source control. The server checks a digest of its random key before accepting any input. To rotate it, prepare a new release and retire the previous deployment. For local testing, install the release's requirements in a Python 3.12 virtual environment and run `python -m uvicorn main:app` from the release directory.

Inputs are processed in memory without application storage. Use only non-sensitive material you have permission to process. Class scores describe dataset labels and cannot determine how someone feels.

## Offline companion

**Local offline edition**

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

- `src/features/feature_extractor.py` and `src/utils/config.py` define local feature extraction and paths.
- `train.py` trains the network. `app.py` runs the local Streamlit interface.
- `inference/` contains the converter, release builder, API and private client.
- `web/` contains the separate offline feature explorer.

## Installation

Clone the repository

```bash
git clone https://github.com/Ishank2301/CodeAlpha_EmotionRecognitionFromSpeech.git

cd CodeAlpha_EmotionRecognitionFromSpeech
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

Place the authorized RAVDESS speech data in `RAVDESS/audio_speech_actors_01-24/`. Run `python train.py` from the repository root. Check for `models/ser_model.h5` and the files `scaler.pkl`, `label_encoder.pkl` and `training_log.csv` under `RAVDESS/processed/` before preparing a private release. A fresh clone does not include these artifacts.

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

## Container release

Build the dependency image with `docker compose build`. Set RELEASE_DIR to the absolute directory prepared by `inference/prepare.py` outside the checkout, then run `docker compose up --wait`. UID 10001 needs read access to the prepared directory. Only /tmp is writable. Never mount the parent or its sibling key. Check http://localhost:8000/api/health and /api/metrics.

Push and pull requests check the public packaging without private inputs. Manual dispatch on the default branch requires protected training and inference environments, each with ARTIFACTS pointing to trusted material on separate ephemeral Linux x64 runners labelled `private-ml`. Restrict the runner group to these reviewed workflow jobs. Preinstall the training environment, HTTPX, the pinned inference dependencies, Docker and Vercel CLI. Use an authorized training dataset only. Never upload recordings, crops, training artifacts or keys as workflow artifacts.

The inference runner needs project-scoped Vercel authentication, VERCEL_PROJECT_ID, VERCEL_ORG_ID and separate PREVIEW_KEY_FILE and PRODUCTION_KEY_FILE paths outside the checkout. The publisher replaces only the SQLite credential digest, verifies the preview with synthetic input, then releases the same model to production. Keep the previous deployment and credential available for coordinated rollback. Confirm the key still has authorization before restoring it.
