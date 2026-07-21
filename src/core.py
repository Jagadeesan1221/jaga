"""
core.py
-------
Shared, GUI/CLI-agnostic logic for the Face Recognition Attendance System.
Both the command-line scripts (01-04) and gui.py import from this module
so there is a single source of truth for detection, training, and
recognition logic.
"""

import os
import glob
import cv2
import numpy as np
import pandas as pd

from utils import (DATASET_DIR, CASCADE_PATH, MODEL_PATH, FACE_SIZE,
                    SAMPLES_PER_PERSON, CONFIDENCE_THRESHOLD, ATTENDANCE_DIR,
                    ensure_dirs, load_label_map, save_label_map,
                    mark_attendance)


def load_cascade():
    cascade = cv2.CascadeClassifier(CASCADE_PATH)
    if cascade.empty():
        raise RuntimeError(f"Could not load Haar Cascade at {CASCADE_PATH}")
    return cascade


class EnrollmentSession:
    """Handles webcam capture + saving of face samples for one student.
    Call .step() repeatedly (e.g. in a GUI loop or a plain while-loop);
    each call grabs one frame, detects a face, and saves a sample."""

    def __init__(self, roll_no, name, target_samples=SAMPLES_PER_PERSON):
        ensure_dirs()
        self.roll_no = str(roll_no).strip()
        self.name = str(name).strip()
        if not self.roll_no or not self.name:
            raise ValueError("Roll number and name are required.")

        self.person_dir = os.path.join(DATASET_DIR, f"{self.roll_no}_{self.name}")
        os.makedirs(self.person_dir, exist_ok=True)

        self.cascade = load_cascade()
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Could not access webcam (index 0).")

        self.target_samples = target_samples
        self.count = 0

    def is_done(self):
        return self.count >= self.target_samples

    def step(self):
        """Grab one frame, detect a face, save a sample if found.
        Returns (annotated_bgr_frame, count, done)."""
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError("Failed to read from webcam.")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.2,
                                               minNeighbors=5, minSize=(80, 80))
        for (x, y, w, h) in faces:
            if not self.is_done():
                self.count += 1
                face_img = cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE)
                cv2.imwrite(os.path.join(self.person_dir, f"{self.count}.jpg"), face_img)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            break  # one face per frame

        cv2.putText(frame, f"Samples: {self.count}/{self.target_samples}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        return frame, self.count, self.is_done()

    def release(self):
        self.cap.release()


def train_model(log=print):
    """Train the LBPH recognizer on everything in dataset/. `log` is a
    callback used to report progress (defaults to print; the GUI passes
    a function that appends to a text widget instead)."""
    ensure_dirs()
    if not os.path.isdir(DATASET_DIR) or not os.listdir(DATASET_DIR):
        raise RuntimeError("No data found in dataset/. Enroll a student first.")

    faces, labels, label_map = [], [], {}
    next_label = 0

    for folder_name in sorted(os.listdir(DATASET_DIR)):
        person_dir = os.path.join(DATASET_DIR, folder_name)
        if not os.path.isdir(person_dir) or "_" not in folder_name:
            continue
        roll_no, name = folder_name.split("_", 1)
        label_map[next_label] = (roll_no, name)

        img_count = 0
        for img_file in sorted(os.listdir(person_dir)):
            img = cv2.imread(os.path.join(person_dir, img_file), cv2.IMREAD_GRAYSCALE)
            if img is None:
                continue
            faces.append(img)
            labels.append(next_label)
            img_count += 1
        log(f"Loaded {img_count} images for {name} (Roll No: {roll_no})")
        next_label += 1

    if not faces:
        raise RuntimeError("No usable face images found in dataset/.")

    log(f"Training LBPH recognizer on {len(faces)} images across {len(label_map)} people...")
    recognizer = cv2.face.LBPHFaceRecognizer_create(radius=1, neighbors=8, grid_x=8, grid_y=8)
    recognizer.train(faces, np.array(labels))
    recognizer.save(MODEL_PATH)
    save_label_map(label_map)
    log(f"Model saved to {MODEL_PATH}")
    return label_map


class AttendanceSession:
    """Handles live webcam recognition + attendance marking. Call .step()
    repeatedly; each call grabs one frame, recognizes any face(s), marks
    attendance for known matches, and returns the annotated frame."""

    def __init__(self, on_mark=None):
        if not os.path.exists(MODEL_PATH):
            raise RuntimeError("No trained model found. Train the model first.")
        self.label_map = load_label_map()
        if not self.label_map:
            raise RuntimeError("No labels found. Train the model first.")

        self.cascade = load_cascade()
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer.read(MODEL_PATH)

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Could not access webcam (index 0).")

        # on_mark(roll_no, name, is_newly_marked) called on every recognized face
        self.on_mark = on_mark or (lambda roll_no, name, is_new: None)
        self.marked_this_session = set()

    def step(self):
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError("Failed to read from webcam.")

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.2,
                                               minNeighbors=5, minSize=(80, 80))

        for (x, y, w, h) in faces:
            face_img = cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE)
            label, confidence = self.recognizer.predict(face_img)

            if confidence <= CONFIDENCE_THRESHOLD and label in self.label_map:
                roll_no, name = self.label_map[label]
                text, color = f"{name} ({confidence:.0f})", (0, 255, 0)
                if roll_no not in self.marked_this_session:
                    was_marked = mark_attendance(roll_no, name)
                    self.marked_this_session.add(roll_no)
                    self.on_mark(roll_no, name, was_marked)
            else:
                text, color = "Unknown", (0, 0, 255)

            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, text, (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        return frame

    def release(self):
        self.cap.release()


def generate_report():
    """Aggregate all daily attendance CSVs into a summary DataFrame and
    save it to attendance/summary_report.csv. Returns the DataFrame."""
    ensure_dirs()
    files = glob.glob(os.path.join(ATTENDANCE_DIR, "attendance_*.csv"))
    if not files:
        raise RuntimeError("No attendance records found yet.")

    all_days = {os.path.basename(f).replace("attendance_", "").replace(".csv", "")
                for f in files}
    combined = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    summary = (
        combined.groupby(["Roll_No", "Name"])
        .agg(Days_Present=("Date", "nunique"))
        .reset_index()
    )
    summary["Total_Days"] = len(all_days)
    summary["Attendance_Percent"] = (
        summary["Days_Present"] / summary["Total_Days"] * 100
    ).round(2)
    summary = summary.sort_values("Attendance_Percent", ascending=False)

    out_path = os.path.join(ATTENDANCE_DIR, "summary_report.csv")
    summary.to_csv(out_path, index=False)
    return summary