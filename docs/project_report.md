# Project Report: Face Recognition Based Attendance System

**Course:** Data Science
**Project Type:** Applied Computer Vision / Mini Project

---

## 1. Abstract

Manual attendance tracking in classrooms is time-consuming and prone to
proxy attendance. This project implements an automated attendance system
that uses a webcam to detect and recognize students' faces in real time
and logs attendance to a CSV file. The system is built entirely in
Python using OpenCV for image processing and the Local Binary Patterns
Histograms (LBPH) algorithm for face recognition, framed as a small
end-to-end data pipeline: data collection, preprocessing, model
training, inference, and reporting/analytics.

## 2. Problem Statement

Traditional attendance methods (roll call, sign-in sheets, RFID cards)
are slow, easy to manipulate, and add administrative overhead. The goal
of this project is to design a system that:

1. Captures and stores biometric (facial) data for each student.
2. Learns to distinguish between different students' faces.
3. Automatically identifies students from a live video feed.
4. Records attendance with a timestamp, preventing duplicate entries on
   the same day.
5. Produces summary analytics (attendance percentage per student).

## 3. Dataset

The "dataset" here is self-generated rather than pre-existing: each
enrolled student contributes roughly 60 grayscale face images captured
via `01_capture_faces.py`, normalized to 200×200 pixels. This is a
common approach in small-scale face recognition systems, since public
face datasets (e.g. LFW) are not representative of the specific
individuals the system needs to recognize.

| Property | Value |
|---|---|
| Image format | Grayscale JPEG |
| Image size | 200 x 200 px |
| Samples per class (student) | ~60 |
| Data source | Live webcam capture |
| Labeling scheme | Folder name `<roll_no>_<name>` |

## 4. Methodology / Pipeline

The system follows a standard applied ML pipeline:

**Step 1 — Data Collection.** Haar Cascade face detection locates a
face in each webcam frame; the region is cropped and resized to build
the training set for one student per session.

**Step 2 — Preprocessing.** All face crops are converted to grayscale
and resized to a fixed resolution to normalize scale and reduce feature
dimensionality before recognition.

**Step 3 — Feature Extraction / Model Training.** The LBPH algorithm is
used:
- The image is divided into a grid of local regions (default 8×8).
- For each pixel, a Local Binary Pattern is computed by thresholding
  its neighborhood — this encodes local texture information robust to
  monotonic lighting changes.
- A histogram of these patterns is built per region and concatenated
  into a single feature vector representing the face.
- The model stores these histograms per labeled identity.

**Step 4 — Inference.** At recognition time, the same feature-extraction
process is applied to a detected face and compared against all stored
histograms using a distance metric (chi-square by default in OpenCV's
implementation). The closest match is returned along with a confidence
(distance) score — a **lower** score indicates higher similarity.

**Step 5 — Decision & Logging.** A configurable distance threshold
(default 70) determines whether a prediction is accepted as a known
student or rejected as "Unknown." Accepted matches are logged to a
per-day CSV file, with a duplicate check to ensure only one attendance
entry per student per day.

**Step 6 — Reporting.** A separate analytics script uses pandas to
aggregate all daily logs into a per-student attendance count and
percentage, exported as `summary_report.csv`.

## 5. Why LBPH (Algorithm Choice & Trade-offs)

| Approach | Pros | Cons |
|---|---|---|
| **LBPH (used here)** | Lightweight, CPU-only, no GPU/internet required, fast to train on small datasets, easy to explain mathematically | Lower accuracy than deep learning on large/varied datasets, sensitive to pose/occlusion |
| Deep learning embeddings (FaceNet, ArcFace, dlib ResNet) | State-of-the-art accuracy, robust to pose/lighting variation | Requires larger dependencies (dlib/TensorFlow), GPU recommended, harder to set up in constrained environments |

For a classroom-scale course project (tens of students, controlled
lighting, standard laptop hardware), LBPH offers a strong
accuracy-to-simplicity trade-off and keeps the entire system dependency
light (`opencv-contrib-python`, `numpy`, `pandas` only).

## 6. System Architecture

```
 Webcam Feed
     │
     ▼
 Haar Cascade Face Detector  ──►  Crop + Grayscale + Resize (200x200)
     │                                        │
     │ (Enrollment mode)                      │ (Recognition mode)
     ▼                                        ▼
 dataset/<roll_no>_<name>/*.jpg      LBPH Recognizer (trained_model/lbph_model.yml)
     │                                        │
     ▼                                        ▼
 02_train_model.py  ───────────────►  Predicted Label + Confidence
                                                │
                                                ▼
                                 Threshold Check → Mark Attendance (CSV)
                                                │
                                                ▼
                                 04_attendance_report.py (pandas analytics)
```

## 7. Evaluation Approach

Because this system is trained per-deployment (per classroom roster)
rather than on a fixed benchmark dataset, evaluation should be done
empirically:

1. **Enrollment quality check** — after Step 1, visually confirm
   captured samples are well-lit and centered.
2. **Hold-out test** — capture a few additional images per student that
   are *not* used in training, and measure how often
   `03_recognize_attendance.py` correctly identifies them (accuracy)
   versus mislabels them (false match) or rejects them as Unknown
   (false reject).
3. **Threshold tuning** — sweep `CONFIDENCE_THRESHOLD` and observe the
   trade-off between false accepts (lower threshold reduces this) and
   false rejects (higher threshold reduces this); pick the value that
   balances both for the deployment's lighting conditions.
4. **Attendance log audit** — spot-check `attendance/attendance_<date>.csv`
   against a manual roll call to compute overall system accuracy in a
   real classroom run.

## 8. Results (Template — fill in with your own experiment numbers)

| Metric | Value |
|---|---|
| Number of students enrolled | _fill in_ |
| Training images per student | ~60 |
| Recognition accuracy (hold-out test) | _fill in_ % |
| Average recognition time per frame | _fill in_ ms |
| False accept rate | _fill in_ % |
| False reject rate | _fill in_ % |

## 9. Limitations

- Sensitive to significant pose variation, occlusion (masks/glasses in
  poor lighting), and extreme lighting changes.
- Not liveness-checked — a printed photo could potentially spoof the
  system (noted as a future extension).
- Accuracy degrades as the number of enrolled students grows very
  large, since LBPH scales less gracefully than deep embedding
  approaches for large galleries.

## 10. Conclusion

This project demonstrates a complete, practical pipeline — from raw
data capture through model training, real-time inference, and
analytics reporting — applied to a real-world data science problem.
While LBPH is a classical (non-deep-learning) technique, the project
structure mirrors a standard ML system design: data collection,
preprocessing, model training, inference with a decision threshold, and
downstream analytics, making it a solid demonstration of applied data
science and computer vision concepts.

## 11. Future Work

- Replace LBPH with a deep learning face embedding model for higher
  accuracy at scale.
- Add liveness/anti-spoofing detection.
- Move attendance storage from CSV to a relational database.
- Build a dashboard (e.g., Streamlit) to visualize attendance trends
  over time.
