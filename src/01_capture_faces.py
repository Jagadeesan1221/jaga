"""
01_capture_faces.py
--------------------
CLI version of Step 1: capture face samples for a new student/person
using the webcam and store them under dataset/<roll_no>_<name>/.
(For a graphical version, run `python gui.py` instead — Enroll tab.)

Usage:
    python 01_capture_faces.py
"""

import cv2
import core


def capture_faces():
    roll_no = input("Enter Roll Number: ").strip()
    name = input("Enter Name: ").strip()

    try:
        session = core.EnrollmentSession(roll_no, name)
    except Exception as e:
        print(f"ERROR: {e}")
        return

    print(f"\nCapturing face samples for {session.name} (Roll No: {session.roll_no})")
    print("Look at the camera. Press 'q' to stop early.\n")

    try:
        while not session.is_done():
            frame, count, done = session.step()
            cv2.imshow("Capturing Faces - press q to stop", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        session.release()
        cv2.destroyAllWindows()

    if session.count > 0:
        print(f"\nDone. Captured {session.count} face samples -> {session.person_dir}")
        print("Next step: run 02_train_model.py to (re)train the recognizer.")
    else:
        print("\nNo face samples captured. Try again with better lighting/camera angle.")


if __name__ == "__main__":
    capture_faces()
