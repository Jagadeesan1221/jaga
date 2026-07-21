"""
02_train_model.py
------------------
CLI version of Step 2: train the LBPH face recognizer on all face
samples collected in dataset/. (For a graphical version, run
`python gui.py` instead — Train Model tab.)

Usage:
    python 02_train_model.py
"""

import core


def train():
    print("Building training dataset from images in dataset/ ...\n")
    try:
        label_map = core.train_model(log=print)
    except Exception as e:
        print(f"ERROR: {e}")
        return
    print(f"\nModel trained on {len(label_map)} people.")
    print("Labels saved to: trained_model/labels.csv")
    print("Next step: run 03_recognize_attendance.py to mark attendance.")


if __name__ == "__main__":
    train()
