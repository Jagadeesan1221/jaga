"""
utils.py
--------
Shared configuration and helper functions used across the Face Recognition
Attendance System pipeline (capture -> train -> recognize).

Author: Data Science Course Project
"""

import os
import csv
import datetime as dt

# ---------------------------------------------------------------------------
# Project paths (relative to project root, works regardless of cwd)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR = os.path.join(BASE_DIR, "dataset")
MODEL_DIR = os.path.join(BASE_DIR, "trained_model")
ATTENDANCE_DIR = os.path.join(BASE_DIR, "attendance")
CASCADE_PATH = os.path.join(BASE_DIR, "haarcascade", "haarcascade_frontalface_default.xml")

MODEL_PATH = os.path.join(MODEL_DIR, "lbph_model.yml")
LABELS_PATH = os.path.join(MODEL_DIR, "labels.csv")

# Recognition confidence threshold (LBPH: LOWER distance = MORE confident).
# Empirically tuned; adjust based on classroom lighting / camera quality.
CONFIDENCE_THRESHOLD = 70

# Image size faces are normalized to before training/recognition
FACE_SIZE = (200, 200)

# Minimum number of face samples to capture per student
SAMPLES_PER_PERSON = 60


def ensure_dirs():
    """Create all required project directories if they do not already exist."""
    for d in (DATASET_DIR, MODEL_DIR, ATTENDANCE_DIR):
        os.makedirs(d, exist_ok=True)


def get_today_attendance_file():
    """Return path to today's attendance CSV, creating it with a header if
    it's missing OR if it exists but is empty/corrupted (e.g. a 0-byte file
    left behind after a manual delete)."""
    ensure_dirs()
    today_str = dt.date.today().isoformat()
    path = os.path.join(ATTENDANCE_DIR, f"attendance_{today_str}.csv")
    needs_header = (not os.path.exists(path)) or os.path.getsize(path) == 0
    if needs_header:
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Roll_No", "Name", "Date", "Time", "Status"])
    return path


def already_marked_today(roll_no):
    """Check if a given roll number has already been marked present today."""
    path = get_today_attendance_file()
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row["Roll_No"] == str(roll_no):
                return True
    return False


def mark_attendance(roll_no, name):
    """Append an attendance record for (roll_no, name) if not already marked today."""
    if already_marked_today(roll_no):
        return False
    path = get_today_attendance_file()
    now = dt.datetime.now()
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([roll_no, name, now.date().isoformat(),
                          now.strftime("%H:%M:%S"), "Present"])
    return True


def get_marked_today():
    """Return a list of (roll_no, name, time_str) for every record already
    marked present today — used by the GUI to show existing marks on
    startup, not just ones marked during the current session."""
    path = get_today_attendance_file()
    records = []
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            records.append((row["Roll_No"], row["Name"], row["Time"]))
    return records


def load_label_map():
    """Load {numeric_label: (roll_no, name)} mapping used by the recognizer."""
    label_map = {}
    if not os.path.exists(LABELS_PATH):
        return label_map
    with open(LABELS_PATH, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            label_map[int(row["label"])] = (row["roll_no"], row["name"])
    return label_map


def save_label_map(label_map):
    """Persist {numeric_label: (roll_no, name)} mapping to disk."""
    ensure_dirs()
    with open(LABELS_PATH, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "roll_no", "name"])
        for label, (roll_no, name) in label_map.items():
            writer.writerow([label, roll_no, name])