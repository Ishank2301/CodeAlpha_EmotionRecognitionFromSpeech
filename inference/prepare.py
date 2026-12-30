"""Create a minimal server directory and a separate owner key outside this checkout."""
import hashlib
import json
from pathlib import Path
import secrets
import shutil
import sqlite3
import sys

src = Path(__file__).resolve().parent
checkout = src.parent
artifacts = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
key = out.with_suffix(".key")
if out.is_relative_to(checkout) or key.exists():
    raise ValueError("Use a new destination outside the checkout.")
out.mkdir(parents=True, exist_ok=False)
for name in ["main.py", "index.html", "vercel.json", "requirements.txt", ".python-version"]:
    shutil.copyfile(src / name, out / name)
token = secrets.token_urlsafe(36)
db = sqlite3.connect(out / "report.sqlite")
db.execute("CREATE TABLE owner(digest TEXT NOT NULL)")
db.execute("INSERT INTO owner VALUES (?)", (hashlib.sha256(token.encode()).hexdigest(),))
db.execute("CREATE TABLE classes(idx INTEGER PRIMARY KEY, label TEXT UNIQUE NOT NULL)")
# Use only trusted, locally trained artifacts. No pickle is shipped to the server.
import csv
import pickle
import numpy as np

processed = artifacts / "RAVDESS" / "processed"
with (processed / "label_encoder.pkl").open("rb") as f:
    labels = list(map(str, pickle.load(f).classes_))
with (processed / "scaler.pkl").open("rb") as f:
    scaler = pickle.load(f)
if len(labels) != 8 or len(scaler.mean_) != 262 or not np.all(scaler.scale_ > 0):
    raise ValueError("Incompatible preprocessing artifacts")
db.execute("CREATE TABLE metrics(id INTEGER PRIMARY KEY, accuracy REAL, validation REAL)")
with (processed / "training_log.csv").open() as f:
    for row in csv.DictReader(f):
        db.execute("INSERT INTO metrics VALUES (?, ?, ?)",
                   (int(row["epoch"]), float(row["accuracy"]), float(row["val_accuracy"])))
db.execute("CREATE TABLE scaler(idx INTEGER PRIMARY KEY, mean REAL, scale REAL)")
db.executemany("INSERT INTO scaler VALUES(?,?,?)",
               ((idx, float(m), float(s)) for idx, (m, s) in enumerate(zip(scaler.mean_, scaler.scale_))))
shutil.copyfile(sys.argv[3], out / "classifier.tflite")
db.executemany("INSERT INTO classes VALUES (?, ?)", enumerate(labels))
db.commit()
db.close()
with key.open("x", encoding="ascii") as f:
    f.write(token)
