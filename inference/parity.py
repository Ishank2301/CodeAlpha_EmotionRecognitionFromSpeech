"""Exercise reference trimming, padding, feature order and scaling without personal audio."""
from io import BytesIO

import numpy as np
import soundfile as sf

from contract import features, INPUT_SHAPE
from src.features.feature_extractor import extract_features, load_audio_bytes


def fixtures(means, scales):
    for length, frequency in [(8000, 440), (66150, 0), (70000, 220)]:
        raw = np.sin(2 * np.pi * np.arange(length) * frequency / 22050).astype("<f4")
        clip = BytesIO()
        sf.write(clip, raw, 22050, format="WAV", subtype="FLOAT")
        reference = load_audio_bytes(clip.getvalue())
        signal = np.pad(raw[:66150], (0, max(0, 66150 - length)))
        np.testing.assert_array_equal(reference, signal)
        expected = ((extract_features(reference) - means) / scales).astype("float32")[None]
        actual = features(signal, means, scales)
        assert actual.shape == INPUT_SHAPE
        np.testing.assert_allclose(actual, expected, atol=1e-4, rtol=0)
        yield actual
