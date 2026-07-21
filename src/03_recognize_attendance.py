"""
03_recognize_attendance.py
---------------------------
CLI version of Step 3: live face recognition + automatic attendance
marking (once per person per day) logged to attendance/. (For a
graphical version, run `python gui.py` instead — Take Attendance tab.)

Usage:
    python 03_recognize_attendance.py

Press 'q' to quit.
"""

import cv2
import core
from utils import get_today_attendance_file


def _on_mark(roll_no, name, is_new):
    if is_new:
        print(f"Attendance marked: {name} (Roll No: {roll_no})")
    else:
        print(f"{name} (Roll No: {roll_no}) already marked today.")


def recognize_and_mark():
    try:
        session = core.AttendanceSession(on_mark=_on_mark)
    except Exception as e:
        print(f"ERROR: {e}")
        return

    print("Starting live recognition. Press 'q' to quit.\n")
    try:
        while True:
            frame = session.step()
            cv2.imshow("Face Recognition Attendance - press q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
    finally:
        session.release()
        cv2.destroyAllWindows()

    print(f"\nSession ended. Attendance file: {get_today_attendance_file()}")


if __name__ == "__main__":
    recognize_and_mark()
