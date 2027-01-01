"""Protected release runner. Keep keys off the command line and outside the bundle."""
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing

import numpy as np

ROOT = Path(sys.argv[1]).resolve()
AUDIO = True


def deploy(*options):
    result = subprocess.check_output(["vercel", "deploy", "--yes", *options], cwd=ROOT).decode().strip()
    return json.loads(result)["deployment"]["url"] if result.startswith("{") else result


def bind(key):
    with closing(sqlite3.connect(ROOT / "report.sqlite")) as db, db:
        assert db.execute("UPDATE owner SET digest=?", (hashlib.sha256(key.encode()).hexdigest(),)).rowcount == 1


def verify(url, key):
    with tempfile.TemporaryDirectory() as tmp:
        headers, payload = Path(tmp) / "headers", Path(tmp) / "payload"
        headers.write_text("Authorization: Bearer " + key)
        if AUDIO:
            wave = np.sin(np.arange(66150) * (2 * np.pi * 440 / 22050)) * .4
            payload.write_bytes(wave.astype("<f4").tobytes())
        else:
            payload.write_bytes(bytes(range(256))*100)

        def get(route, *args):
            data = subprocess.check_output(["vercel", "curl", "/api/" + route, "--deployment", url,
                                            "--", "-fsS", *args], cwd=ROOT)
            return json.loads(data)

        get("health")
        get("metrics")
        for _ in range(2):
            scores = get("predict", "-H", "@" + str(headers), "-H", "Content-Type: application/octet-stream",
                         "--data-binary", "@" + str(payload))
            if len(scores) != (8 if AUDIO else 7) or not np.isfinite(list(scores.values())).all():
                raise ValueError("Invalid model response")


if __name__ == "__main__":
    keys = [Path(os.environ[s + "_KEY_FILE"]).read_text().strip() for s in ("PREVIEW", "PRODUCTION")]
    if min(map(len, keys)) < 32 or keys[0] == keys[1]:
        raise ValueError("Separate credentials required")
    if not os.environ.get("VERCEL_ORG_ID") or not os.environ.get("VERCEL_PROJECT_ID"):
        raise ValueError("Missing deployment scope")
    bind(keys[0])
    verify(deploy(), keys[0])
    bind(keys[1])
    deploy("--prod")
