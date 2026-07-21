"""
gui.py
------
Desktop GUI for the Face Recognition Attendance System, built with
Tkinter (ships with Python) + Pillow (for displaying webcam frames).
Dark "AI system" aesthetic — navy background, blue/purple accents,
glowing status pills, viewfinder-style corner brackets on the camera
feed. Wraps the exact same logic used by the CLI scripts (see core.py).

Run:
    python gui.py

Sections (left sidebar):
    Enroll Student   - register a new face
    Train Model      - (re)train the recognizer
    Take Attendance  - live recognition + auto attendance marking
    Reports          - view attendance summary table
"""

import tkinter as tk
from tkinter import ttk, messagebox
import threading
import queue
import datetime as dt
import cv2
from PIL import Image, ImageTk

import core
from utils import get_marked_today

# ---------------------------------------------------------------------------
# Design tokens — dark navy / blue / purple "AI system" theme.
# Change these to re-theme the whole app.
# ---------------------------------------------------------------------------
COLORS = {
    "app_bg":        "#0a0e27",   # deepest navy — outer window
    "sidebar_bg":    "#0d1128",
    "sidebar_hover": "#161b3d",
    "sidebar_active": "#4361ee",
    "content_bg":    "#0a0e27",
    "card_bg":       "#131834",
    "card_border":   "#22284f",
    "card_border_glow": "#4361ee",
    "text_bright":   "#f4f6ff",
    "text_dark":     "#f4f6ff",   # kept for API compatibility with prior theme
    "text_muted":    "#8a90b8",
    "text_light":    "#f4f6ff",
    "accent":        "#4361ee",   # blue
    "accent_hover":  "#3450d6",
    "accent2":       "#7209b7",   # purple
    "success":       "#2ecc9a",
    "success_bg":    "#0f2e2a",
    "danger":        "#ff4d6d",
    "danger_bg":     "#33121c",
    "warn":          "#f5a524",
    "border":        "#22284f",
}

FONT_FAMILY = "Segoe UI"
FONT_MONO = "Consolas"

F_TITLE = (FONT_FAMILY, 24, "bold")
F_TITLE_SUB = (FONT_FAMILY, 24, "bold")
F_SUBTITLE = (FONT_FAMILY, 10)
F_SECTION = (FONT_FAMILY, 16, "bold")
F_LABEL = (FONT_FAMILY, 10)
F_LABEL_BOLD = (FONT_FAMILY, 10, "bold")
F_BUTTON = (FONT_FAMILY, 10, "bold")
F_NAV = (FONT_FAMILY, 11)
F_NAV_ICON = (FONT_FAMILY, 13)
F_LOG = (FONT_MONO, 10)
F_STAT_NUM = (FONT_FAMILY, 22, "bold")
F_STAT_LABEL = (FONT_FAMILY, 9)
F_CHIP = (FONT_FAMILY, 9, "bold")


def apply_global_style(root):
    """Configure ttk styles once, globally, for a consistent dark look."""
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    style.configure(".", font=F_LABEL, background=COLORS["content_bg"],
                     foreground=COLORS["text_bright"])

    style.configure("Card.TFrame", background=COLORS["card_bg"])
    style.configure("Content.TFrame", background=COLORS["content_bg"])
    style.configure("Sidebar.TFrame", background=COLORS["sidebar_bg"])

    style.configure("Card.TLabel", background=COLORS["card_bg"],
                     foreground=COLORS["text_bright"], font=F_LABEL)
    style.configure("Content.TLabel", background=COLORS["content_bg"],
                     foreground=COLORS["text_bright"], font=F_LABEL)
    style.configure("Muted.TLabel", background=COLORS["card_bg"],
                     foreground=COLORS["text_muted"], font=F_LABEL)
    style.configure("Section.TLabel", background=COLORS["content_bg"],
                     foreground=COLORS["text_bright"], font=F_SECTION)
    style.configure("StatNum.TLabel", background=COLORS["card_bg"],
                     foreground=COLORS["accent"], font=F_STAT_NUM)
    style.configure("StatLabel.TLabel", background=COLORS["card_bg"],
                     foreground=COLORS["text_muted"], font=F_STAT_LABEL)

    style.configure("Accent.TButton", font=F_BUTTON, padding=(16, 10),
                     background=COLORS["accent"], foreground="white",
                     borderwidth=0, focuscolor=COLORS["accent"])
    style.map("Accent.TButton",
              background=[("active", COLORS["accent_hover"]),
                          ("disabled", "#2a2f57")])

    style.configure("Danger.TButton", font=F_BUTTON, padding=(16, 10),
                     background=COLORS["danger"], foreground="white",
                     borderwidth=0, focuscolor=COLORS["danger"])
    style.map("Danger.TButton",
              background=[("active", "#d43a58"), ("disabled", "#4a2530")])

    style.configure("Ghost.TButton", font=F_BUTTON, padding=(14, 9),
                     background=COLORS["card_bg"], foreground=COLORS["text_bright"],
                     borderwidth=1, relief="solid", focuscolor=COLORS["card_bg"])
    style.map("Ghost.TButton", background=[("active", COLORS["sidebar_hover"])])

    style.configure("Field.TEntry", padding=8, fieldbackground="#0d1128",
                     foreground=COLORS["text_bright"],
                     bordercolor=COLORS["border"], lightcolor=COLORS["border"],
                     darkcolor=COLORS["border"], insertcolor=COLORS["text_bright"])
    style.map("Field.TEntry", fieldbackground=[("readonly", "#0d1128")])

    style.configure("TProgressbar", background=COLORS["accent"],
                     troughcolor="#1a1f42", borderwidth=0)

    style.configure("Treeview", font=F_LABEL, rowheight=30,
                     background=COLORS["card_bg"], fieldbackground=COLORS["card_bg"],
                     foreground=COLORS["text_bright"], borderwidth=0)
    style.configure("Treeview.Heading", font=F_LABEL_BOLD,
                     background=COLORS["sidebar_bg"], foreground=COLORS["text_muted"],
                     borderwidth=0)
    style.map("Treeview", background=[("selected", COLORS["accent"])],
              foreground=[("selected", "white")])
    style.map("Treeview.Heading", background=[("active", COLORS["sidebar_bg"])])


def make_card(parent, glow=False, **pack_opts):
    """A dark 'card' panel with a subtle blue-tinted border, used throughout
    the app. Pass glow=True for an accent-colored border (e.g. active states)."""
    border_color = COLORS["card_border_glow"] if glow else COLORS["card_border"]
    outer = tk.Frame(parent, bg=border_color)
    inner = tk.Frame(outer, bg=COLORS["card_bg"])
    inner.pack(fill="both", expand=True, padx=1, pady=1)
    if pack_opts:
        outer.pack(**pack_opts)
    return outer, inner


class Badge(tk.Label):
    """Small glowing pill-style status label, e.g. 'CAMERA OFF' / 'SCANNING ACTIVE'."""

    def __init__(self, parent, text, kind="muted"):
        palette = {
            "muted":   (COLORS["sidebar_hover"], COLORS["text_muted"]),
            "success": (COLORS["success_bg"], COLORS["success"]),
            "danger":  (COLORS["danger_bg"], COLORS["danger"]),
        }
        bg, fg = palette.get(kind, palette["muted"])
        self._dot = "●  "
        super().__init__(parent, text=self._dot + text, bg=bg, fg=fg,
                          font=(FONT_FAMILY, 9, "bold"), padx=10, pady=5)

    def set_kind(self, text, kind):
        palette = {
            "muted":   (COLORS["sidebar_hover"], COLORS["text_muted"]),
            "success": (COLORS["success_bg"], COLORS["success"]),
            "danger":  (COLORS["danger_bg"], COLORS["danger"]),
        }
        bg, fg = palette.get(kind, palette["muted"])
        self.configure(text=self._dot + text, bg=bg, fg=fg)


class Chip(tk.Frame):
    """Small checkmark + label chip, like 'Real-time Detection' in a hero banner."""

    def __init__(self, parent, text, bg=None):
        bg = bg or COLORS["content_bg"]
        super().__init__(parent, bg=bg)
        tk.Label(self, text="✓", bg=COLORS["success_bg"], fg=COLORS["success"],
                  font=(FONT_FAMILY, 9, "bold"), width=2, height=1).pack(side="left")
        tk.Label(self, text=" " + text, bg=bg, fg=COLORS["text_muted"],
                  font=F_CHIP).pack(side="left", padx=(4, 0))


class VideoPanel(tk.Frame):
    """Reusable panel that displays a live BGR (OpenCV) frame inside a card,
    with viewfinder-style corner brackets drawn onto each frame for the
    'AI scanner' look (drawn with cv2, not a Tkinter overlay, since Tkinter
    canvases aren't transparent and would otherwise hide the video)."""

    BRACKET = 26   # bracket arm length in px
    MARGIN = 10    # inset from panel edge
    BRACKET_BGR = (238, 97, 67)  # matches COLORS["accent"] #4361ee in BGR

    def __init__(self, parent, width=640, height=440):
        super().__init__(parent, bg="#060815")
        self.width, self.height = width, height
        self.video_label = tk.Label(self, bg="#060815", fg="#5b6199",
                                     text="◎  Camera preview will appear here",
                                     font=(FONT_FAMILY, 11))
        self.video_label.pack(fill="both", expand=True)
        self._imgtk = None

    def _draw_brackets(self, frame):
        h, w = frame.shape[:2]
        m, b = self.MARGIN, self.BRACKET
        color = self.BRACKET_BGR
        thickness = 3
        corners = [
            [(m, m + b), (m, m), (m + b, m)],
            [(w - m - b, m), (w - m, m), (w - m, m + b)],
            [(m, h - m - b), (m, h - m), (m + b, h - m)],
            [(w - m - b, h - m), (w - m, h - m), (w - m, h - m - b)],
        ]
        for pts in corners:
            for i in range(len(pts) - 1):
                cv2.line(frame, pts[i], pts[i + 1], color, thickness, cv2.LINE_AA)
        return frame

    def show_frame(self, bgr_frame):
        annotated = self._draw_brackets(bgr_frame.copy())
        rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((self.width, self.height))
        self._imgtk = ImageTk.PhotoImage(image=img)
        self.video_label.configure(image=self._imgtk, text="")

    def clear(self, msg="Camera stopped"):
        self.video_label.configure(image="", text=f"◎  {msg}")
        self._imgtk = None


# ---------------------------------------------------------------------------
# Sections (one per sidebar item)
# ---------------------------------------------------------------------------

class BaseSection(ttk.Frame):
    """Common scaffold: a page title + subtitle header on the dark background."""

    def __init__(self, parent, title, subtitle):
        super().__init__(parent, style="Content.TFrame")
        header = tk.Frame(self, bg=COLORS["content_bg"])
        header.pack(fill="x", padx=30, pady=(26, 10))
        tk.Label(header, text=title, font=F_SECTION, bg=COLORS["content_bg"],
                 fg=COLORS["text_bright"]).pack(anchor="w")
        tk.Label(header, text=subtitle, font=F_SUBTITLE, bg=COLORS["content_bg"],
                 fg=COLORS["text_muted"]).pack(anchor="w", pady=(2, 0))

        self.body = tk.Frame(self, bg=COLORS["content_bg"])
        self.body.pack(fill="both", expand=True, padx=30, pady=(0, 20))


class EnrollSection(BaseSection):
    def __init__(self, parent):
        super().__init__(parent, "Enroll Student", "Register a new face for recognition")
        self.session = None
        self.running = False

        row = tk.Frame(self.body, bg=COLORS["content_bg"])
        row.pack(fill="both", expand=True)

        # --- left: video card ---
        video_outer, video_inner = make_card(row)
        video_outer.pack(side="left", fill="both", expand=True, padx=(0, 16))
        self.video = VideoPanel(video_inner)
        self.video.pack(fill="both", expand=True, padx=16, pady=16)

        # --- right: form card ---
        form_outer, form_inner = make_card(row, side="left", fill="y")
        content = tk.Frame(form_inner, bg=COLORS["card_bg"], width=280)
        content.pack(fill="both", expand=True, padx=20, pady=20)
        content.pack_propagate(False)

        tk.Label(content, text="Student details", font=F_LABEL_BOLD,
                 bg=COLORS["card_bg"], fg=COLORS["text_bright"]).pack(anchor="w", pady=(0, 14))

        tk.Label(content, text="Roll No.", font=F_LABEL, bg=COLORS["card_bg"],
                 fg=COLORS["text_muted"]).pack(anchor="w")
        self.roll_entry = ttk.Entry(content, style="Field.TEntry", font=F_LABEL)
        self.roll_entry.pack(fill="x", pady=(4, 14))

        tk.Label(content, text="Full name", font=F_LABEL, bg=COLORS["card_bg"],
                 fg=COLORS["text_muted"]).pack(anchor="w")
        self.name_entry = ttk.Entry(content, style="Field.TEntry", font=F_LABEL)
        self.name_entry.pack(fill="x", pady=(4, 20))

        self.badge = Badge(content, "CAMERA OFF", "muted")
        self.badge.pack(anchor="w", pady=(0, 14))

        self.start_btn = ttk.Button(content, text="▶  Start Capture",
                                     style="Accent.TButton", command=self.start)
        self.start_btn.pack(fill="x", pady=(0, 8))
        self.stop_btn = ttk.Button(content, text="■  Stop", style="Ghost.TButton",
                                    command=self.stop, state="disabled")
        self.stop_btn.pack(fill="x")

        tk.Frame(content, bg=COLORS["border"], height=1).pack(fill="x", pady=20)

        tk.Label(content, text="Capture progress", font=F_LABEL_BOLD,
                 bg=COLORS["card_bg"], fg=COLORS["text_bright"]).pack(anchor="w")
        self.progress_label = tk.Label(content, text="0 / 0 samples", font=(FONT_FAMILY, 22, "bold"),
                                        bg=COLORS["card_bg"], fg=COLORS["accent"])
        self.progress_label.pack(anchor="w", pady=(6, 6))
        self.progress_bar = ttk.Progressbar(content, mode="determinate", maximum=100,
                                             style="TProgressbar")
        self.progress_bar.pack(fill="x")

        tk.Label(content, text="Tip: look straight at the camera and slowly turn\n"
                                "your head slightly for varied angles.",
                 font=(FONT_FAMILY, 9), bg=COLORS["card_bg"], fg=COLORS["text_muted"],
                 justify="left").pack(anchor="w", pady=(18, 0))

    def start(self):
        roll_no = self.roll_entry.get().strip()
        name = self.name_entry.get().strip()
        if not roll_no or not name:
            messagebox.showwarning("Missing info", "Enter both Roll No and Name.")
            return
        try:
            self.session = core.EnrollmentSession(roll_no, name)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return
        self.running = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.badge.set_kind("CAPTURING", "danger")
        self._loop()

    def _loop(self):
        if not self.running or self.session is None:
            return
        try:
            frame, count, done = self.session.step()
        except Exception as e:
            messagebox.showerror("Camera error", str(e))
            self.stop()
            return

        self.video.show_frame(frame)
        target = self.session.target_samples
        self.progress_label.config(text=f"{count} / {target} samples")
        self.progress_bar.config(value=(count / target) * 100)

        if done:
            name = self.session.name
            messagebox.showinfo("Enrollment complete",
                                 f"Captured {count} samples for {name}.\n"
                                 f"Go to 'Train Model' next.")
            self.stop()
            return
        self.after(30, self._loop)

    def stop(self):
        self.running = False
        if self.session:
            self.session.release()
            self.session = None
        self.video.clear()
        self.badge.set_kind("CAMERA OFF", "muted")
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")


class TrainSection(BaseSection):
    def __init__(self, parent):
        super().__init__(parent, "Train Model", "(Re)train the recognizer on enrolled students")

        top = tk.Frame(self.body, bg=COLORS["content_bg"])
        top.pack(fill="x", pady=(0, 16))
        self.train_btn = ttk.Button(top, text="⚙  Train Model", style="Accent.TButton",
                                     command=self.start_training)
        self.train_btn.pack(side="left")
        self.status_badge = Badge(top, "IDLE", "muted")
        self.status_badge.pack(side="left", padx=12)

        log_outer, log_inner = make_card(self.body, fill="both", expand=True)
        tk.Label(log_inner, text="Training log", font=F_LABEL_BOLD, bg=COLORS["card_bg"],
                 fg=COLORS["text_bright"]).pack(anchor="w", padx=16, pady=(14, 6))
        log_wrap = tk.Frame(log_inner, bg=COLORS["card_bg"])
        log_wrap.pack(fill="both", expand=True, padx=16, pady=(0, 16))

        self.log_box = tk.Text(log_wrap, font=F_LOG, state="disabled", wrap="word",
                                bg="#060815", fg="#3ddc97", insertbackground="#3ddc97",
                                relief="flat", padx=12, pady=10)
        self.log_box.pack(fill="both", expand=True)

        self.log_queue = queue.Queue()
        self.after(100, self._poll_queue)

    def log(self, msg):
        self.log_queue.put(msg)

    def _poll_queue(self):
        while not self.log_queue.empty():
            msg = self.log_queue.get()
            self.log_box.config(state="normal")
            ts = dt.datetime.now().strftime("%H:%M:%S")
            self.log_box.insert("end", f"[{ts}] {msg}\n")
            self.log_box.see("end")
            self.log_box.config(state="disabled")
        self.after(100, self._poll_queue)

    def start_training(self):
        self.train_btn.config(state="disabled")
        self.status_badge.set_kind("TRAINING…", "danger")
        self.log("Starting training...")
        threading.Thread(target=self._train_worker, daemon=True).start()

    def _train_worker(self):
        try:
            label_map = core.train_model(log=self.log)
            self.log(f"Training complete — {len(label_map)} people enrolled.")
            self.status_badge.set_kind("MODEL READY", "success")
        except Exception as e:
            self.log(f"ERROR: {e}")
            self.status_badge.set_kind("FAILED", "danger")
        finally:
            self.train_btn.config(state="normal")


class AttendanceSection(BaseSection):
    def __init__(self, parent):
        super().__init__(parent, "Take Attendance", "Live recognition with automatic logging")
        self.session = None
        self.running = False

        row = tk.Frame(self.body, bg=COLORS["content_bg"])
        row.pack(fill="both", expand=True)

        video_outer, video_inner = make_card(row)
        video_outer.pack(side="left", fill="both", expand=True, padx=(0, 16))

        top_bar = tk.Frame(video_inner, bg=COLORS["card_bg"])
        top_bar.pack(fill="x", padx=16, pady=(16, 0))
        self.start_btn = ttk.Button(top_bar, text="▶  Start Attendance",
                                     style="Accent.TButton", command=self.start)
        self.start_btn.pack(side="left")
        self.stop_btn = ttk.Button(top_bar, text="■  Stop", style="Ghost.TButton",
                                    command=self.stop, state="disabled")
        self.stop_btn.pack(side="left", padx=8)
        self.badge = Badge(top_bar, "CAMERA OFF", "muted")
        self.badge.pack(side="left", padx=8)

        self.video = VideoPanel(video_inner)
        self.video.pack(fill="both", expand=True, padx=16, pady=16)

        list_outer, list_inner = make_card(row, side="left", fill="y")
        list_content = tk.Frame(list_inner, bg=COLORS["card_bg"], width=260)
        list_content.pack(fill="both", expand=True, padx=16, pady=16)
        list_content.pack_propagate(False)

        tk.Label(list_content, text="Marked present today", font=F_LABEL_BOLD,
                 bg=COLORS["card_bg"], fg=COLORS["text_bright"]).pack(anchor="w")
        self.count_label = tk.Label(list_content, text="0 students", font=(FONT_FAMILY, 9),
                                     bg=COLORS["card_bg"], fg=COLORS["text_muted"])
        self.count_label.pack(anchor="w", pady=(2, 10))

        list_wrap = tk.Frame(list_content, bg=COLORS["card_bg"])
        list_wrap.pack(fill="both", expand=True)
        scroll = tk.Scrollbar(list_wrap)
        scroll.pack(side="right", fill="y")
        self.marked_list = tk.Listbox(list_wrap, font=F_LABEL, relief="flat",
                                       bg=COLORS["card_bg"], fg=COLORS["text_bright"],
                                       highlightthickness=0, selectbackground=COLORS["accent"],
                                       yscrollcommand=scroll.set, activestyle="none")
        self.marked_list.pack(side="left", fill="both", expand=True)
        scroll.config(command=self.marked_list.yview)

        self._load_existing_marks()

    def _load_existing_marks(self):
        """Populate the list with anyone already marked present today
        (e.g. from an earlier session), so the count isn't misleadingly 0."""
        try:
            records = get_marked_today()
        except Exception:
            records = []
        self.marked_list.delete(0, "end")
        for roll_no, name, ts in records:
            self.marked_list.insert("end", f"✓  {name}   ({roll_no})   {ts}")
        self.count_label.config(text=f"{self.marked_list.size()} students")

    def start(self):
        try:
            self.session = core.AttendanceSession(on_mark=self._on_mark)
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return
        self._load_existing_marks()
        self.running = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        self.badge.set_kind("SCANNING ACTIVE", "success")
        self._loop()

    def _on_mark(self, roll_no, name, is_new):
        if is_new:
            ts = dt.datetime.now().strftime("%H:%M:%S")
            self.marked_list.insert("end", f"✓  {name}   ({roll_no})   {ts}")
            self.count_label.config(text=f"{self.marked_list.size()} students")

    def _loop(self):
        if not self.running or self.session is None:
            return
        try:
            frame = self.session.step()
        except Exception as e:
            messagebox.showerror("Camera error", str(e))
            self.stop()
            return
        self.video.show_frame(frame)
        self.after(30, self._loop)

    def stop(self):
        self.running = False
        if self.session:
            self.session.release()
            self.session = None
        self.video.clear()
        self.badge.set_kind("CAMERA OFF", "muted")
        self.start_btn.config(state="normal")
        self.stop_btn.config(state="disabled")


class ReportSection(BaseSection):
    def __init__(self, parent):
        super().__init__(parent, "Attendance Reports", "Aggregated attendance across all sessions")

        # --- summary stat cards ---
        stats_row = tk.Frame(self.body, bg=COLORS["content_bg"])
        stats_row.pack(fill="x", pady=(0, 16))

        self.stat_students = self._make_stat_card(stats_row, "Total students", "—")
        self.stat_avg = self._make_stat_card(stats_row, "Avg. attendance", "—")
        self.stat_days = self._make_stat_card(stats_row, "Days recorded", "—")

        refresh_row = tk.Frame(self.body, bg=COLORS["content_bg"])
        refresh_row.pack(fill="x", pady=(0, 12))
        ttk.Button(refresh_row, text="⟳  Generate / Refresh Report", style="Accent.TButton",
                   command=self.refresh).pack(side="left")

        table_outer, table_inner = make_card(self.body, fill="both", expand=True)
        table_wrap = tk.Frame(table_inner, bg=COLORS["card_bg"])
        table_wrap.pack(fill="both", expand=True, padx=16, pady=16)

        columns = ("roll_no", "name", "days_present", "total_days", "percent")
        self.tree = ttk.Treeview(table_wrap, columns=columns, show="headings", height=16)
        headings = {"roll_no": "Roll No", "name": "Name", "days_present": "Days Present",
                    "total_days": "Total Days", "percent": "Attendance %"}
        for col in columns:
            self.tree.heading(col, text=headings[col])
            self.tree.column(col, width=150, anchor="center")
        self.tree.pack(fill="both", expand=True)

    def _make_stat_card(self, parent, label, value):
        outer, inner = make_card(parent, side="left", fill="both", expand=True, padx=(0, 12))
        content = tk.Frame(inner, bg=COLORS["card_bg"])
        content.pack(fill="both", expand=True, padx=18, pady=16)
        num = tk.Label(content, text=value, font=F_STAT_NUM, bg=COLORS["card_bg"],
                        fg=COLORS["accent"])
        num.pack(anchor="w")
        tk.Label(content, text=label, font=F_STAT_LABEL, bg=COLORS["card_bg"],
                 fg=COLORS["text_muted"]).pack(anchor="w")
        return num

    def refresh(self):
        try:
            df = core.generate_report()
        except Exception as e:
            messagebox.showerror("Error", str(e))
            return

        for row in self.tree.get_children():
            self.tree.delete(row)
        for _, r in df.iterrows():
            self.tree.insert("", "end", values=(r["Roll_No"], r["Name"], r["Days_Present"],
                                                  r["Total_Days"], f'{r["Attendance_Percent"]}%'))

        self.stat_students.config(text=str(len(df)))
        avg_pct = df["Attendance_Percent"].mean() if len(df) else 0
        self.stat_avg.config(text=f"{avg_pct:.1f}%")
        total_days = df["Total_Days"].iloc[0] if len(df) else 0
        self.stat_days.config(text=str(total_days))


# ---------------------------------------------------------------------------
# Main window: sidebar + swappable content sections
# ---------------------------------------------------------------------------

class App(tk.Tk):
    NAV_ITEMS = [
        ("enroll", "◐", "Enroll Student"),
        ("train", "⚙", "Train Model"),
        ("attendance", "◎", "Take Attendance"),
        ("reports", "▤", "Reports"),
    ]

    def __init__(self):
        super().__init__()
        self.title("Face Recognition Attendance System")
        self.geometry("1180x760")
        self.minsize(1020, 660)
        self.configure(bg=COLORS["app_bg"])
        apply_global_style(self)

        self._build_sidebar()
        self._build_content()

        self.sections = {
            "enroll": EnrollSection(self.content_container),
            "train": TrainSection(self.content_container),
            "attendance": AttendanceSection(self.content_container),
            "reports": ReportSection(self.content_container),
        }
        for section in self.sections.values():
            section.place(relx=0, rely=0, relwidth=1, relheight=1)

        self.show_section("enroll")
        self.protocol("WM_DELETE_WINDOW", self.on_close)

    def _build_sidebar(self):
        sidebar = tk.Frame(self, bg=COLORS["sidebar_bg"], width=240)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)

        brand = tk.Frame(sidebar, bg=COLORS["sidebar_bg"])
        brand.pack(fill="x", pady=(30, 8), padx=22)

        title1 = tk.Label(brand, text="AI Face", font=(FONT_FAMILY, 18, "bold"),
                           bg=COLORS["sidebar_bg"], fg="white")
        title1.pack(anchor="w")
        title2 = tk.Label(brand, text="Recognition", font=(FONT_FAMILY, 18, "bold"),
                           bg=COLORS["sidebar_bg"], fg=COLORS["accent2"])
        title2.pack(anchor="w")
        tk.Label(brand, text="ATTENDANCE SYSTEM", font=(FONT_FAMILY, 8, "bold"),
                 bg=COLORS["sidebar_bg"], fg=COLORS["text_muted"]).pack(anchor="w", pady=(4, 0))

        # feature chips, echoing the hero-banner checklist style
        chips = tk.Frame(sidebar, bg=COLORS["sidebar_bg"])
        chips.pack(fill="x", padx=22, pady=(14, 22))
        for text in ("Real-time detection", "High accuracy", "Local & private"):
            Chip(chips, text, bg=COLORS["sidebar_bg"]).pack(anchor="w", pady=2)

        tk.Frame(sidebar, bg=COLORS["card_border"], height=1).pack(fill="x", padx=22, pady=(0, 16))

        self.nav_buttons = {}
        for key, icon, label in self.NAV_ITEMS:
            btn = self._make_nav_button(sidebar, key, icon, label)
            btn.pack(fill="x", padx=14, pady=3)
            self.nav_buttons[key] = btn

        footer = tk.Frame(sidebar, bg=COLORS["sidebar_bg"])
        footer.pack(side="bottom", fill="x", pady=20, padx=22)
        tk.Label(footer, text="LBPH Face Recognizer", font=(FONT_FAMILY, 8),
                 bg=COLORS["sidebar_bg"], fg="#4a5080").pack(anchor="w")
        tk.Label(footer, text="v3.0", font=(FONT_FAMILY, 8),
                 bg=COLORS["sidebar_bg"], fg="#4a5080").pack(anchor="w")

    def _make_nav_button(self, parent, key, icon, label):
        frame = tk.Frame(parent, bg=COLORS["sidebar_bg"], cursor="hand2")
        icon_lbl = tk.Label(frame, text=icon, font=F_NAV_ICON, bg=COLORS["sidebar_bg"],
                             fg="#8a90b8", width=3, anchor="w")
        icon_lbl.pack(side="left", padx=(10, 4), pady=10)
        text_lbl = tk.Label(frame, text=label, font=F_NAV, bg=COLORS["sidebar_bg"],
                             fg="#8a90b8", anchor="w")
        text_lbl.pack(side="left", pady=10)

        widgets = (frame, icon_lbl, text_lbl)
        for w in widgets:
            w.bind("<Button-1>", lambda e, k=key: self.show_section(k))
            w.bind("<Enter>", lambda e, k=key: self._nav_hover(k, True))
            w.bind("<Leave>", lambda e, k=key: self._nav_hover(k, False))
        frame._icon_lbl = icon_lbl
        frame._text_lbl = text_lbl
        frame._key = key
        return frame

    def _nav_hover(self, key, entering):
        if key == getattr(self, "_active_key", None):
            return
        frame = self.nav_buttons[key]
        color = COLORS["sidebar_hover"] if entering else COLORS["sidebar_bg"]
        frame.configure(bg=color)
        frame._icon_lbl.configure(bg=color)
        frame._text_lbl.configure(bg=color)

    def _build_content(self):
        self.content_container = tk.Frame(self, bg=COLORS["content_bg"])
        self.content_container.pack(side="left", fill="both", expand=True)

    def show_section(self, key):
        self._active_key = key
        for k, frame in self.nav_buttons.items():
            active = (k == key)
            bg = COLORS["sidebar_active"] if active else COLORS["sidebar_bg"]
            fg = "white" if active else "#8a90b8"
            frame.configure(bg=bg)
            frame._icon_lbl.configure(bg=bg, fg=fg)
            frame._text_lbl.configure(bg=bg, fg=fg,
                                       font=(FONT_FAMILY, 11, "bold" if active else "normal"))
        self.sections[key].tkraise()

    def on_close(self):
        self.sections["enroll"].stop()
        self.sections["attendance"].stop()
        self.destroy()


if __name__ == "__main__":
    app = App()
    app.mainloop()