# Face Recognition Attendance System
### Data Science Course Project

An end-to-end attendance system that uses computer vision to detect and
recognize faces from a live webcam feed and automatically log attendance
to a CSV file — no manual roll call needed.

---

## 1. Project Overview

| Item | Detail |
|---|---|
| Domain | Computer Vision / Data Science |
| Detection algorithm | Haar Cascade Classifier (`haarcascade_frontalface_default.xml`) |
| Recognition algorithm | Local Binary Patterns Histograms (LBPH) |
| Language | Python 3 |
| Core libraries | OpenCV (`opencv-contrib-python`), NumPy, Pandas |
| Output | Daily CSV attendance logs + aggregated summary report |

## 2. Folder Structure

```
face_recognition_attendance_system/
│
├── src/
│   ├── utils.py                     # shared config & helper functions
│   ├── core.py                      # shared detection/training/recognition logic
│   ├── gui.py                       # desktop GUI (Tkinter) — recommended entry point
│   ├── 01_capture_faces.py          # CLI Step 1: collect face samples via webcam
│   ├── 02_train_model.py            # CLI Step 2: train LBPH recognizer
│   ├── 03_recognize_attendance.py   # CLI Step 3: live recognition + attendance logging
│   └── 04_attendance_report.py      # CLI Step 4 (optional): pandas analytics summary
│
├── dataset/            # captured face images, one folder per student (auto-created)
├── trained_model/      # lbph_model.yml + labels.csv (auto-created after training)
├── attendance/         # daily attendance_<date>.csv files (auto-created)
├── haarcascade/
│   └── haarcascade_frontalface_default.xml
├── docs/
│   └── project_report.md   # full written report (problem statement, methodology,
│                            # algorithm details, evaluation, conclusion)
├── requirements.txt
└── README.md
```

## 3. Setup

Requires Python 3.8+ and a webcam.

```bash
pip install -r requirements.txt
```

## 4. Run the GUI (recommended)

The project includes a desktop GUI built with Tkinter (ships with
Python) + Pillow. It wraps the exact same logic as the CLI scripts
behind buttons and a live video panel — no terminal typing required
once it's running.

```bash
cd src
python gui.py
```

This opens a window with four tabs, used in order:

| Tab | What it does |
|---|---|
| **1. Enroll Student** | Enter Roll No + Name, click **Start Capture** — webcam preview appears in-app and auto-saves face samples with a live progress counter. |
| **2. Train Model** | Click **Train Model** — runs training in the background with a live log, doesn't freeze the window. |
| **3. Take Attendance** | Click **Start Attendance** — live recognition feed with bounding boxes, plus a running list of everyone marked present so far. |
| **4. Reports** | Click **Generate / Refresh Report** — shows a sortable table of attendance % per student. |

**Note (Linux users):** if `python gui.py` fails with
`ModuleNotFoundError: No module named 'tkinter'`, install it via your
package manager (it's a system package, not a pip package):
```bash
sudo apt-get install python3-tk        # Debian/Ubuntu
sudo dnf install python3-tkinter       # Fedora
```
Windows and macOS installers of Python normally include Tkinter
already.

## 5. Run via Command Line (alternative)

If you prefer the terminal, or your course wants to see the pipeline
run step-by-step, the same functionality is available as four
standalone scripts (they call the same `core.py` logic as the GUI):

**Step 1 — Enroll a student (register face data)**
```bash
cd src
python 01_capture_faces.py
```
Enter the student's roll number and name when prompted. The webcam opens
and captures ~60 face images automatically. Repeat this step once per
student.

**Step 2 — Train the recognizer**
```bash
python 02_train_model.py
```
Re-run this any time new students are added to `dataset/`.

**Step 3 — Take attendance**
```bash
python 03_recognize_attendance.py
```
Opens the webcam, recognizes enrolled faces in real time, draws a green
box + name for known faces (red box + "Unknown" otherwise), and writes
one attendance record per student per day to
`attendance/attendance_<YYYY-MM-DD>.csv`. Press `q` to stop.

**Step 4 — Generate analytics report (optional)**
```bash
python 04_attendance_report.py
```
Aggregates all daily CSVs into `attendance/summary_report.csv`, showing
each student's total days present and attendance percentage.

## 6. How It Works (Pipeline)

1. **Face Detection** — Each webcam frame is converted to grayscale and
   scanned with a Haar Cascade classifier to locate face bounding boxes.
2. **Preprocessing** — Detected face regions are cropped and resized to
   a fixed `200x200` size for consistency.
3. **Feature Extraction & Recognition** — The LBPH algorithm encodes
   local texture patterns around each pixel into a histogram-based
   feature vector, then compares it against the trained model using a
   distance metric. A lower distance ("confidence" in OpenCV's API)
   means a closer match.
4. **Decision Threshold** — If the distance is below
   `CONFIDENCE_THRESHOLD` (default 70, tunable in `utils.py`), the face
   is accepted as a match; otherwise it's labeled "Unknown".
5. **Attendance Logging** — On a successful match, the system checks
   whether that student has already been marked present today (to avoid
   duplicate entries) and appends a timestamped row to the day's CSV if
   not.

## 7. Notes & Tuning

- **Lighting matters.** Capture enrollment images (Step 1) in lighting
  similar to where attendance will be taken.
- **`CONFIDENCE_THRESHOLD`** in `src/utils.py` controls the
  strictness of matching. Lower = stricter (fewer false positives, more
  false negatives); raise it if real students are being marked
  "Unknown".
- **`SAMPLES_PER_PERSON`** in `src/utils.py` controls how many training
  images are captured per student (default 60). More samples generally
  improve accuracy.
- This project uses the classical LBPH approach (via
  `opencv-contrib-python`) rather than a deep-learning embedding model
  (e.g. FaceNet/dlib) so it runs on CPU-only laptops with zero extra
  setup — a good fit for a course project. `docs/project_report.md`
  discusses this trade-off and suggests deep-learning extensions.

## 8. Possible Extensions (for bonus marks)

- Swap LBPH for a deep-learning embedding model (FaceNet / dlib / ArcFace).
- Port the Tkinter GUI to a web app (Streamlit/Flask) for remote/browser access.
- Store attendance in a database (SQLite/MySQL) instead of CSV.
- Add email/SMS alerts for low attendance.
- Add liveness detection to prevent photo spoofing.
