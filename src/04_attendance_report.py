"""
04_attendance_report.py
------------------------
CLI version of Step 4: aggregate all daily attendance CSVs into a
summary report (attendance count/percentage per student), saved to
attendance/summary_report.csv. (For a graphical version, run
`python gui.py` instead — Reports tab.)

Usage:
    python 04_attendance_report.py
"""

import core


def generate_report():
    try:
        summary = core.generate_report()
    except Exception as e:
        print(f"ERROR: {e}")
        return
    print("Summary report generated: attendance/summary_report.csv\n")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    generate_report()
