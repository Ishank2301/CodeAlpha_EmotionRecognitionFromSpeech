"""Run python inference/check_release.py PATH_TO_PREPARED_RELEASE with httpx installed."""
from pathlib import Path
import sys
from unittest.mock import patch
import tempfile

import numpy as np
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
try:
    import ai_edge_litert.interpreter
except ImportError:  # Windows reference runtime for the same flatbuffer
    import tensorflow as tf
    sys.modules["ai_edge_litert.interpreter"] = tf.lite

import main
import contract

api = TestClient(main.app)
payload = bytes(contract.SIZE)
headers = {"content-type": "application/octet-stream", "authorization": "Bearer unit-test"}
assert api.get("/api/health").status_code == 200
with patch.object(main, "lock") as lock:
    assert api.post("/api/predict", content=payload).status_code == 401
    with patch.object(main, "query", return_value=[{"digest": main.sha256(b"unit-test").hexdigest()}]):
        def post(body, extra=None):
            return api.post("/api/predict", content=body, headers={**headers, **(extra or {})})

        assert post(payload, {"sec-fetch-site": "cross-site"}).status_code == 401
        for bad in [payload[:-1], payload + b"x"]:
            assert post(bad).status_code == 422
            assert post(bad, {"content-length": str(contract.SIZE)}).status_code == 422
        with patch.object(main, "features") as extract:
            assert post(payload).json()["detail"] == "Silent input"
            for value in (float("nan"), float("inf"), -5.0):
                assert post(np.full(66150, value, dtype="<f4").tobytes()).status_code == 422
            extract.assert_not_called()
    lock.__enter__.assert_not_called()

with patch.object(main.model, "invoke", side_effect=RuntimeError("private")):
    assert api.get("/api/health").status_code == 503
with patch.object(main.model, "get_tensor", return_value=np.full((1, len(contract.LABELS)), np.nan)):
    assert api.get("/api/health").status_code == 503
np.testing.assert_equal(main.model.get_tensor(main.source["index"]), 0)
assert api.get("/api/health").status_code == 200

sys.path.insert(1, str(Path(__file__).resolve().parents[1]))
for bad in (main.scales[:-1], np.zeros(262), np.full(262, np.nan)):
    with np.testing.assert_raises(ValueError):
        contract.validate_artifact(main.labels, main.means, bad)
with np.testing.assert_raises(ValueError):
    contract.validate_artifact(main.labels[::-1], main.means, main.scales)

from parity import fixtures
for tensor in fixtures(main.means, main.scales):
    assert tuple(main.infer(tensor)) == contract.LABELS
