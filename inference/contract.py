"""Release contract shared by the packager and the inference process."""
import numpy as np

LABELS = ("angry", "calm", "disgust", "fearful", "happy", "neutral", "sad", "surprised")
INPUT_SHAPE = (1, 130, 262)
SIZE = 66150 * 4


def validate_artifact(labels, means, scales):
    means = np.asarray(means, dtype=float)
    scales = np.asarray(scales, dtype=float)
    if (tuple(labels) != LABELS or means.shape != (262,) or scales.shape != (262,)
            or not np.isfinite(means).all() or not np.isfinite(scales).all()
            or not (scales > 0).all()):
        raise ValueError("Invalid speech labels or scaler")
    return means, scales


def features(y, means, scales):
    import librosa
    kwargs = dict(y=y, sr=22050, hop_length=512)
    mfcc = librosa.feature.mfcc(**kwargs, n_mfcc=40, n_fft=2048)
    mel = librosa.feature.melspectrogram(**kwargs, n_mels=128)
    features = np.vstack([
        mfcc, librosa.feature.delta(mfcc), librosa.feature.delta(mfcc, order=2),
        librosa.power_to_db(mel, ref=np.max), librosa.feature.chroma_stft(**kwargs),
        librosa.feature.zero_crossing_rate(y, hop_length=512),
        librosa.feature.rms(y=y, hop_length=512),
    ]).T
    return ((features - means) / scales).astype("float32")[None, :, :]
