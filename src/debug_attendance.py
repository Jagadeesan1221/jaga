"""
debug_attendance.py
--------------------
Diagnostic script — runs the same recognition logic as gui.py / 
03_recognize_attendance.py but prints EVERYTHING to the terminal so we
can see exactly what's happening: is a face detected? what label/name
does it predict? what's the confidence number? is mark_attendance()
actually being called and succeeding?

Run this from the src/ folder:
    python debug_attendance.py

Press Ctrl+C in the terminal (or close the OpenCV window and press 'q')
to stop.
"""

import os
import cv2
from utils import (CASCADE_PATH, MODEL_PATH, FACE_SIZE, CONFIDENCE_THRESHOLD,
                    load_label_map, mark_attendance, get_today_attendance_file,
                    already_marked_today)

print("=" * 60)
print("ATTENDANCE DIAGNOSTIC")
print("=" * 60)

print(f"\n[1] Checking model file...")
if not os.path.exists(MODEL_PATH):
    print(f"    ✗ MISSING: {MODEL_PATH}")
    print("    -> You need to train the model first (Train Model tab / 02_train_model.py)")
    raise SystemExit(1)
print(f"    ✓ Found: {MODEL_PATH}")

print(f"\n[2] Checking labels...")
label_map = load_label_map()
if not label_map:
    print("    ✗ No labels found in trained_model/labels.csv")
    raise SystemExit(1)
print(f"    ✓ {len(label_map)} people enrolled:")
for label, (roll_no, name) in label_map.items():
    print(f"        label={label}  roll_no={roll_no}  name={name}")

print(f"\n[3] Checking cascade file...")
cascade = cv2.CascadeClassifier(CASCADE_PATH)
if cascade.empty():
    print(f"    ✗ Could not load cascade at {CASCADE_PATH}")
    raise SystemExit(1)
print(f"    ✓ Cascade loaded")

print(f"\n[4] Loading recognizer...")
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODEL_PATH)
print(f"    ✓ Recognizer loaded")

print(f"\n[5] CONFIDENCE_THRESHOLD = {CONFIDENCE_THRESHOLD}  (lower distance = better match)")

print(f"\n[6] Today's attendance file: {get_today_attendance_file()}")

print(f"\n[7] Opening webcam...")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    print("    ✗ Could not open webcam (index 0). Try changing to 1 in this script.")
    raise SystemExit(1)
print("    ✓ Webcam opened")

print("\n" + "=" * 60)
print("LIVE — look at the camera. Press 'q' in the video window to quit.")
print("=" * 60 + "\n")

frame_num = 0
try:
    while True:
        ret, frame = cap.read()
        if not ret:
            print("!! Failed to read frame from webcam.")
            break
        frame_num += 1

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5,
                                          minSize=(80, 80))

        if len(faces) == 0:
            if frame_num % 30 == 0:  # don't spam every single frame
                print(f"[frame {frame_num}] no face detected")
        for (x, y, w, h) in faces:
            face_img = cv2.resize(gray[y:y + h, x:x + w], FACE_SIZE)
            label, confidence = recognizer.predict(face_img)

            known = label in label_map
            roll_no, name = label_map[label] if known else ("?", "?")
            accepted = known and confidence <= CONFIDENCE_THRESHOLD

            print(f"[frame {frame_num}] face detected | label={label} "
                  f"name={name} roll_no={roll_no} confidence={confidence:.1f} "
                  f"| accepted={accepted}", end="")

            if accepted:
                was_new = not already_marked_today(roll_no)
                if was_new:
                    result = mark_attendance(roll_no, name)
                    print(f"  -> MARKING NOW... mark_attendance() returned: {result}")
                else:
                    print(f"  -> already marked earlier today, skipping")
            else:
                print(f"  -> NOT accepted (either unknown label or confidence "
                      f"{confidence:.1f} > threshold {CONFIDENCE_THRESHOLD})")

            color = (0, 255, 0) if accepted else (0, 0, 255)
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
            cv2.putText(frame, f"{name} ({confidence:.0f})", (x, y - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

        cv2.imshow("DEBUG - Attendance (press q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
except KeyboardInterrupt:
    pass
finally:
    cap.release()
    cv2.destroyAllWindows()

print("\n" + "=" * 60)
print("Session ended. Contents of today's attendance file:")
print("=" * 60)
with open(get_today_attendance_file(), "r") as f:
    print(f.read())