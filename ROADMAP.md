# Speech Lab engineering roadmap

[Application and setup](README.md)

## Current scope

The authorized FastAPI path takes a three-second mono waveform sampled at 22,050 Hz. It computes 130 frames of 262 features, scales them from SQLite and invokes LiteRT. The offline Web Audio lab has a smaller feature set.

The phases below are planned. Each exit check must pass before the next phase. Performance thresholds are proposed release criteria.

## Phase 1 · Immediate hardening and technical debt

**Preserve audio and preprocessing parity**

- [x] Extend `inference/convert.py` beyond three seeded tensors. Compare full waveform preprocessing in `inference/main.py` with `src/features/feature_extractor.py` using tones, silence and an authorized short clip. Confirm trimming, padding and frame alignment.
- [x] Check the eight labels and all 262 finite means and positive scales at startup. Reject malformed lengths and nonfinite floats before feature extraction. Give a clear retry message for an unavailable model and an explanation for silent input.

**Exit check** — Prove the browser sends 66,150 little-endian float32 samples per request. For deterministic feature fixtures require the existing conversion tolerance of 0.0001 and matching top labels. Confirm 401 without a key and 422 for malformed input.

**Phase 1 verification** — Generated short and long WAV tones and silence verify alignment, framing and feature scaling. Mobile and desktop Chrome sent 66,150 little-endian floats to the deployed model. The maximum transport error was 1.52e-8. Six Keras and LiteRT comparisons matched top labels, with a maximum absolute error of 0.00001026 against a tolerance of 0.0001. No personal recordings were used.

## Phase 2 · Production infrastructure and CI/CD

**Ship one reproducible audio stack**

- [x] Use a multi-stage Python 3.12 Dockerfile with a wheel builder for the pinned audio packages, a non-root runtime and a writable temporary cache for Numba. Docker Compose should mount a prepared release read-only. Exclude recordings, training pickles and owner keys.
- [x] In GitHub Actions run Ruff, `node --test features.test.mjs` and tests for the HTTP waveform contract. Run TensorFlow conversion and `inference/prepare.py` only in a protected training environment with trusted artifacts.

**Exit check** — Test Vercel preview on a cold process and a second warm request. Verify `/api/metrics`, eight finite scores and independent owner keys. Restore the last compatible model, labels and scaler as a unit on failure.

**Phase 2 delivery** — See [container release](README.md#container-release) for reproducible checks, deployment gates and rollback.

## Phase 3 · Observability and benchmarking

**Track latency and generalization**

- [ ] Add structured events for release ID, response status, initialization, resampling, feature extraction, lock wait and model execution. Exclude waveforms, transcripts, keys and speaker identifiers.
- [ ] Build a speaker-disjoint evaluation split and publish an aggregate confusion matrix, macro F1 and recall by class. Keep a separate comparison against the original split to explain differences.

**Exit check** — Check a fixed benchmark suite on each release. Flag a warm p95 increase above 20% or a one-point drop in macro F1. Track cold-start time separately so JIT startup does not mask steady-state regressions.

## Phase 4 · Advanced feature expansion

**Explain input quality before classification**

- [ ] Use the existing Web Audio path to preview the exact interval to be submitted. Show duration, clipping fraction and low-energy warnings before a user explicitly requests inference.
- [ ] Offer a local crop selector and a text alternative to the waveform. Clear the prior result when the interval changes. Explain that output labels describe training categories.

**Exit check** — Use deterministic silence, clipped-tone and long-clip tests. Confirm the selected interval is reproduced, cancel sends no waveform and switching clips removes stale results.
