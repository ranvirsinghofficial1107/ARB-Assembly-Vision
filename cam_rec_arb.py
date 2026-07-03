import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
import cv2
import threading
import time
import os
import json
from datetime import datetime
from PIL import Image, ImageTk, ImageEnhance
import numpy as np

# Try importing ultralytics for YOLO
YOLO_AVAILABLE = False
try:
    from ultralytics import YOLO
    YOLO_AVAILABLE = True
except ImportError:
    pass

# ─── File paths ───────────────────────────────────────────────────────────────
CONFIG_FILE   = "camera_profiles.json"
RTSP_BOOK     = "rtsp_links.json"          # RTSP link-book
SAVE_DIR      = os.path.join(os.path.expanduser("~"), "CameraViewer")
os.makedirs(os.path.join(SAVE_DIR, "snapshots"),  exist_ok=True)
os.makedirs(os.path.join(SAVE_DIR, "recordings"), exist_ok=True)

# ─── Colours (Dark Mode) ──────────────────────────────────────────────────────
BG_DARK   = "#0f1117"
BG_PANEL  = "#181b23"
BG_CARD   = "#1e2230"
ACCENT    = "#00d4aa"
ACCENT2   = "#38bdf8"
SUCCESS   = "#22c55e"
DANGER    = "#ef4444"
WARNING   = "#f59e0b"
TEXT_PRI  = "#e2e8f0"
TEXT_SEC  = "#94a3b8"
BORDER    = "#2d3348"

FONT_MONO  = ("Courier New", 10)
FONT_SMALL = ("Courier New", 9)
FONT_BOLD  = ("Courier New", 9, "bold")
FONT_LARGE_BOLD = ("Courier New", 12, "bold")

# ─── Step Guide Images ───────────────────────────────────────────────────────
STEP_GUIDE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "step_guides")

# Class names mapping
CLASS_NAMES = [
    "bar", "bell_crank_lever", "flange_nut", "gloves", 
    "hex_flange_bolt", "high_tensile_bolt", "hinge", 
    "nylon_lock_nut", "rubber_damper", "washer"
]

# Unique colors for drawing masks (BGR format)
CLASS_COLORS = [
    (30, 144, 255),  # bar: Dodger blue
    (244, 164, 96),  # bell_crank_lever: Sandy brown
    (0, 255, 127),   # flange_nut: Spring green
    (46, 139, 87),   # gloves: Sea green
    (0, 191, 255),   # hex_flange_bolt: Deep sky blue
    (255, 99, 71),   # high_tensile_bolt: Tomato red
    (255, 215, 0),   # hinge: Gold
    (255, 127, 80),  # nylon_lock_nut: Coral
    (218, 112, 214), # rubber_damper: Orchid
    (238, 130, 238)  # washer: Violet
]

def _load_json(path, default):
    if os.path.exists(path):
        try:
            with open(path) as f:
                return json.load(f)
        except Exception:
            pass
    return default

def _save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

class CameraViewerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("⬡ ARB ASSEMBLY QUALITY ASSURANCE SYSTEM")
        self.root.configure(bg=BG_DARK)
        self.root.geometry("1400x880")
        self.root.minsize(1100, 750)

        # Camera state
        self.cap             = None
        self.is_running      = False
        self.is_recording    = False
        self.video_writer    = None
        self.current_frame   = None
        self.frame_lock      = threading.Lock()
        self.fps_counter     = 0
        self.fps_display     = 0
        self.fps_time        = time.time()
        self.zoom_level      = 1.0
        self.brightness      = 1.0
        self.contrast        = 1.0
        self.show_grid       = False
        self.show_timestamp  = True
        self.flip_h          = False
        self.flip_v          = False
        self.recording_start = None
        self.feed_thread     = None

        # YOLO AI state
        self.yolo_model      = None
        self.model_path      = tk.StringVar(value="best.pt")
        self.enable_ai       = tk.BooleanVar(value=False)
        self.ai_status       = tk.StringVar(value="AI Not Loaded")
        self.yolo_lock       = threading.Lock()
        self.class_counts    = {name: 0 for name in CLASS_NAMES}
        self.annotated_frame = None

        # Assembly Quality Flags
        self.assembly_passed = False
        self.rules_status = {
            "bar": False,
            "bushing": False,
            "bracket": False,
            "bolt": False,
            "ratio": False,
            "gloves": False
        }
        self.current_step = "STEP_1"
        self.step_description = "Place the Anti-Roll Bar on the mounting fixture."

        # Step guide video player state
        self.step_video_cap = None
        self.step_video_path = None
        self.last_played_step = None
        self.last_ai_step = "STEP_1"
        self.selected_preview_step = None

        # Persistence
        self.profiles  = _load_json(CONFIG_FILE, [])
        self.rtsp_book = _load_json(RTSP_BOOK,   [])

        self._build_ui()
        self._refresh_profile_list()
        self._refresh_rtsp_dropdown()
        self._update_status("IDLE", TEXT_SEC)

        # Auto-load local best.pt if it exists (deferred to after mainloop starts)
        self.root.after(500, self._toggle_ai_load)

    def _build_ui(self):
        # ── top bar ──
        topbar = tk.Frame(self.root, bg=BG_PANEL, height=48)
        topbar.pack(fill="x", side="top")
        topbar.pack_propagate(False)

        tk.Label(topbar, text="⬡ ARB ASSEMBLY QUALITY ASSURANCE SYSTEM",
                 font=("Courier New", 15, "bold"),
                 bg=BG_PANEL, fg=ACCENT).pack(side="left", padx=20, pady=10)

        self.status_dot   = tk.Label(topbar, text="●", font=("Courier New", 18),
                                     bg=BG_PANEL, fg=TEXT_SEC)
        self.status_label = tk.Label(topbar, text="DISCONNECTED",
                                     font=FONT_MONO, bg=BG_PANEL, fg=TEXT_SEC)
        self.rec_label    = tk.Label(topbar, text="", font=FONT_BOLD,
                                     bg=BG_PANEL, fg=DANGER)
        self.fps_label    = tk.Label(topbar, text="FPS: --",
                                     font=FONT_MONO, bg=BG_PANEL, fg=TEXT_SEC)

        for w in (self.status_dot, self.status_label):
            w.pack(side="right", padx=4)
        self.rec_label.pack(side="right", padx=16)
        self.fps_label.pack(side="right", padx=16)

        # ── main layout ──
        main = tk.Frame(self.root, bg=BG_DARK)
        main.pack(fill="both", expand=True, padx=8, pady=6)

        left = tk.Frame(main, bg=BG_PANEL, width=330)
        left.pack(side="left", fill="y", padx=(0, 6))
        left.pack_propagate(False)

        # Right panel - Step Guide
        right = tk.Frame(main, bg=BG_PANEL, width=280)
        right.pack(side="right", fill="y", padx=(6, 0))
        right.pack_propagate(False)

        center = tk.Frame(main, bg=BG_DARK)
        center.pack(side="left", fill="both", expand=True)

        # Add scrollbar to left panel
        canvas_scroll = tk.Canvas(left, bg=BG_PANEL, highlightthickness=0)
        scrollbar = tk.Scrollbar(left, orient="vertical", command=canvas_scroll.yview)
        self.scroll_frame = tk.Frame(canvas_scroll, bg=BG_PANEL)
        self.scroll_frame.bind("<Configure>",
            lambda e: canvas_scroll.configure(scrollregion=canvas_scroll.bbox("all")))
        canvas_scroll.create_window((0, 0), window=self.scroll_frame, anchor="nw")
        canvas_scroll.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        canvas_scroll.pack(side="left", fill="both", expand=True)
        canvas_scroll.bind_all("<MouseWheel>",
            lambda e: canvas_scroll.yview_scroll(int(-1*(e.delta/120)), "units"))

        self._build_left_panel(self.scroll_frame)
        self._build_feed_area(center)
        self._build_step_guide(right)

    def _build_left_panel(self, parent):
        # ── QUALITY FLAG PANEL ───────────────────────────────────────────────
        self._section(parent, "ASSEMBLY STATUS")
        self.quality_frame = tk.Frame(parent, bg=BG_PANEL)
        self.quality_frame.pack(fill="x", padx=12, pady=4)
        
        self.lbl_flag = tk.Label(self.quality_frame, text="AI OFFLINE",
                                 font=("Courier New", 16, "bold"),
                                 bg=BG_CARD, fg=TEXT_SEC, height=2, relief="flat",
                                 highlightthickness=1, highlightbackground=BORDER)
        self.lbl_flag.pack(fill="x", pady=4)

        # Safety Check Panel
        self._section(parent, "SAFETY COMPLIANCE")
        self.safety_frame = tk.Frame(parent, bg=BG_PANEL)
        self.safety_frame.pack(fill="x", padx=12, pady=4)
        self.lbl_safety = tk.Label(self.safety_frame, text="AI OFFLINE",
                                   font=("Courier New", 12, "bold"),
                                   bg=BG_CARD, fg=TEXT_SEC, height=2, relief="flat",
                                   highlightthickness=1, highlightbackground=BORDER)
        self.lbl_safety.pack(fill="x", pady=2)

        # Active Step Panel
        self.step_frame = tk.LabelFrame(self.quality_frame, text=" ACTIVE STEP ",
                                        font=FONT_BOLD, bg=BG_PANEL, fg=ACCENT2,
                                        relief="groove", borderwidth=1, padx=8, pady=6)
        self.step_frame.pack(fill="x", pady=4)
        self.lbl_step = tk.Label(self.step_frame, text="STEP 1/4\nPlace the Anti-Roll Bar on the mounting fixture.",
                                 font=FONT_SMALL, bg=BG_CARD, fg=TEXT_SEC, height=2, relief="flat",
                                 highlightthickness=1, highlightbackground=BORDER)
        self.lbl_step.pack(fill="x", pady=2)

        # Quality Checklist
        self.checklist_frame = tk.LabelFrame(self.quality_frame, text=" ASSEMBLY CHECKLIST ",
                                             font=FONT_BOLD, bg=BG_PANEL, fg=ACCENT2,
                                             relief="groove", borderwidth=1, padx=8, pady=6)
        self.checklist_frame.pack(fill="x", pady=4)

        self.lbl_chk_bar = tk.Label(self.checklist_frame, text="[ ] Anti-Roll Bar (>=1)", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_SEC, anchor="w")
        self.lbl_chk_bar.pack(fill="x", pady=2)
        
        self.lbl_chk_damper = tk.Label(self.checklist_frame, text="[ ] Rubber Dampers (>=2)", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_SEC, anchor="w")
        self.lbl_chk_damper.pack(fill="x", pady=2)

        self.lbl_chk_hinge = tk.Label(self.checklist_frame, text="[ ] Hinge Clamps (>=2)", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_SEC, anchor="w")
        self.lbl_chk_hinge.pack(fill="x", pady=2)

        self.lbl_chk_lever = tk.Label(self.checklist_frame, text="[ ] Bell Crank Levers (>=2)", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_SEC, anchor="w")
        self.lbl_chk_lever.pack(fill="x", pady=2)

        self.lbl_chk_fasteners = tk.Label(self.checklist_frame, text="[ ] Fasteners (Bolts/Nuts/Washers)", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_SEC, anchor="w")
        self.lbl_chk_fasteners.pack(fill="x", pady=2)

        self.lbl_chk_gloves = tk.Label(self.checklist_frame, text="[ ] Operator Gloves Detected", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_SEC, anchor="w")
        self.lbl_chk_gloves.pack(fill="x", pady=2)

        # ── SOURCE TYPE ──────────────────────────────────────────────────────
        self._section(parent, "SOURCE TYPE")
        self.cam_type = tk.StringVar(value="webcam")
        bf = tk.Frame(parent, bg=BG_PANEL)
        bf.pack(fill="x", padx=12, pady=4)
        self.btn_webcam = self._toggle_btn(bf, "WEBCAM", lambda: self._set_type("webcam"))
        self.btn_ipcam  = self._toggle_btn(bf, "IP CAM", lambda: self._set_type("ipcam"))
        self.btn_webcam.pack(side="left", expand=True, fill="x", padx=(0,3))
        self.btn_ipcam.pack(side="left", expand=True, fill="x", padx=(3,0))

        # ── WEBCAM ───────────────────────────────────────────────────────────
        self.webcam_frame = tk.Frame(parent, bg=BG_PANEL)
        self._field_label(self.webcam_frame, "DEVICE INDEX")
        self.webcam_index = tk.StringVar(value="0")
        self._entry(self.webcam_frame, self.webcam_index)
        self._mini_btn(self.webcam_frame, "SCAN DEVICES", self._scan_devices).pack(fill="x", pady=(4,0))
        self.device_var = tk.StringVar()
        self.device_cb  = ttk.Combobox(self.webcam_frame, textvariable=self.device_var, font=FONT_SMALL, state="readonly")
        self.device_cb.pack(fill="x", pady=2)
        self.device_cb.bind("<<ComboboxSelected>>", self._on_device_select)
        self._style_cb(self.device_cb)

        # ── IP CAM ───────────────────────────────────────────────────────────
        self.ipcam_frame = tk.Frame(parent, bg=BG_PANEL)

        # RTSP Link Book
        self._section(self.ipcam_frame, "RTSP LINK BOOK")
        dd_row = tk.Frame(self.ipcam_frame, bg=BG_PANEL)
        dd_row.pack(fill="x", pady=(0, 4))
        self.rtsp_sel_var = tk.StringVar()
        self.rtsp_dropdown = ttk.Combobox(dd_row, textvariable=self.rtsp_sel_var, font=FONT_SMALL, state="readonly")
        self.rtsp_dropdown.pack(fill="x", pady=2)
        self._style_cb(self.rtsp_dropdown)
        self.rtsp_dropdown.bind("<<ComboboxSelected>>", self._on_rtsp_book_select)

        ab = tk.Frame(dd_row, bg=BG_PANEL)
        ab.pack(fill="x", pady=2)
        self._mini_btn(ab, "LOAD →", self._load_rtsp_from_book).pack(side="left", expand=True, fill="x", padx=(0,2))
        self._mini_btn(ab, "EDIT",   self._edit_rtsp_entry).pack(side="left", expand=True, fill="x", padx=(2,2))
        self._mini_btn(ab, "DELETE", self._delete_rtsp_entry, color=DANGER).pack(side="left", expand=True, fill="x", padx=(2,0))

        # manual fields
        self._section(self.ipcam_frame, "MANUAL / NEW ENTRY")
        self._field_label(self.ipcam_frame, "CAMERA LABEL")
        self.ip_label = tk.StringVar(value="Camera 1")
        self._entry(self.ipcam_frame, self.ip_label)

        self._field_label(self.ipcam_frame, "PROTOCOL")
        self.ip_proto = tk.StringVar(value="rtsp")
        proto_cb = ttk.Combobox(self.ipcam_frame, textvariable=self.ip_proto, values=["rtsp", "http", "https"], state="readonly", font=FONT_SMALL)
        proto_cb.pack(fill="x", pady=2)
        self._style_cb(proto_cb)

        self._field_label(self.ipcam_frame, "IP ADDRESS")
        self.ip_addr = tk.StringVar(value="192.168.1.100")
        self._entry(self.ipcam_frame, self.ip_addr)

        self._field_label(self.ipcam_frame, "PORT")
        self.ip_port = tk.StringVar(value="554")
        self._entry(self.ipcam_frame, self.ip_port)

        self._field_label(self.ipcam_frame, "USERNAME")
        self.ip_user = tk.StringVar(value="admin")
        self._entry(self.ipcam_frame, self.ip_user)

        self._field_label(self.ipcam_frame, "PASSWORD")
        self.ip_pass = tk.StringVar(value="")
        pe = self._entry(self.ipcam_frame, self.ip_pass)
        pe.config(show="*")

        self._field_label(self.ipcam_frame, "STREAM PATH")
        self.ip_path = tk.StringVar(value="/stream1")
        self._entry(self.ipcam_frame, self.ip_path)

        self._field_label(self.ipcam_frame, "FULL CUSTOM URL")
        self.ip_custom = tk.StringVar(value="")
        self._entry(self.ipcam_frame, self.ip_custom)

        self._field_label(self.ipcam_frame, "GENERATED URL")
        self.url_preview = tk.Label(self.ipcam_frame, text="—", font=("Courier New", 8), bg=BG_CARD, fg=ACCENT2, wraplength=240, justify="left", anchor="w", padx=4, pady=4)
        self.url_preview.pack(fill="x", pady=2)
        for v in (self.ip_proto, self.ip_addr, self.ip_port, self.ip_user, self.ip_pass, self.ip_path, self.ip_custom):
            v.trace_add("write", self._refresh_url_preview)
        self._refresh_url_preview()

        self._mini_btn(self.ipcam_frame, "＋ SAVE TO RTSP BOOK", self._save_to_rtsp_book, color=SUCCESS).pack(fill="x", pady=(6, 2))

        self._set_type("webcam")

        # ── AI DETECTION ─────────────────────────────────────────────────────
        self._section(parent, "AI DETECTION (YOLO)")
        ai_frame = tk.Frame(parent, bg=BG_PANEL)
        ai_frame.pack(fill="x", padx=12, pady=4)
        
        self.chk_ai = tk.Checkbutton(ai_frame, text="ENABLE AI PROCESSING", variable=self.enable_ai, font=FONT_BOLD,
                                     bg=BG_PANEL, fg=ACCENT, activebackground=BG_PANEL, activeforeground=ACCENT, selectcolor=BG_CARD,
                                     command=self._on_toggle_ai, cursor="hand2")
        self.chk_ai.pack(anchor="w", pady=2)

        # Model Loader
        self._field_label(ai_frame, "MODEL FILE (.PT)")
        model_select_row = tk.Frame(ai_frame, bg=BG_PANEL)
        model_select_row.pack(fill="x", pady=2)
        
        self.entry_model = tk.Entry(model_select_row, textvariable=self.model_path, font=FONT_SMALL, bg=BG_CARD, fg=TEXT_PRI,
                                    relief="flat", borderwidth=4, highlightthickness=1, highlightcolor=ACCENT, highlightbackground=BORDER)
        self.entry_model.pack(side="left", expand=True, fill="x", padx=(0, 4))
        
        self.btn_browse = self._mini_btn(model_select_row, "...", self._browse_model)
        self.btn_browse.pack(side="right")

        self.btn_load_model = self._mini_btn(ai_frame, "🔄 LOAD / RELOAD MODEL", self._toggle_ai_load)
        self.btn_load_model.pack(fill="x", pady=4)

        self.lbl_ai_status = tk.Label(ai_frame, textvariable=self.ai_status, font=FONT_SMALL, bg=BG_CARD, fg=TEXT_SEC, padx=4, pady=4)
        self.lbl_ai_status.pack(fill="x", pady=2)

        # Real-time Counter Panel
        self._section(parent, "DETECTION COUNTS")
        self.counter_frame = tk.Frame(parent, bg=BG_PANEL)
        self.counter_frame.pack(fill="x", padx=12, pady=2)
        self.labels_dict = {}
        for name in CLASS_NAMES:
            row = tk.Frame(self.counter_frame, bg=BG_PANEL)
            row.pack(fill="x", pady=1)
            indicator = tk.Label(row, text="■", font=("Arial", 10, "bold"),
                                 fg=f"#{CLASS_COLORS[CLASS_NAMES.index(name)][0]:02x}{CLASS_COLORS[CLASS_NAMES.index(name)][1]:02x}{CLASS_COLORS[CLASS_NAMES.index(name)][2]:02x}", bg=BG_PANEL)
            indicator.pack(side="left")
            
            lbl_name = tk.Label(row, text=f" {name.replace('_', ' ').title()}", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_SEC)
            lbl_name.pack(side="left")
            
            lbl_val = tk.Label(row, text="0", font=FONT_BOLD, bg=BG_PANEL, fg=TEXT_PRI)
            lbl_val.pack(side="right")
            self.labels_dict[name] = lbl_val

        # ── CONNECTION ───────────────────────────────────────────────────────
        self._section(parent, "CONNECTION")
        cr = tk.Frame(parent, bg=BG_PANEL)
        cr.pack(fill="x", padx=12, pady=4)
        self._action_btn(cr, "▶  CONNECT", self._connect, SUCCESS).pack(side="left", expand=True, fill="x", padx=(0,3))
        self._action_btn(cr, "■  STOP",    self._disconnect, DANGER).pack(side="left", expand=True, fill="x", padx=(3,0))

        # ── CAMERA PROFILES ──────────────────────────────────────────────────
        self._section(parent, "CAMERA PROFILES")
        pf = tk.Frame(parent, bg=BG_PANEL)
        pf.pack(fill="x", padx=12, pady=2)
        self.profile_name = tk.StringVar(value="My Camera")
        self._entry(pf, self.profile_name, placeholder="Profile name")

        pb = tk.Frame(pf, bg=BG_PANEL)
        pb.pack(fill="x", pady=2)
        self._mini_btn(pb, "SAVE",  self._save_profile).pack(side="left", expand=True, fill="x", padx=(0,2))
        self._mini_btn(pb, "LOAD",  self._load_selected_profile).pack(side="left", expand=True, fill="x", padx=(2,2))
        self._mini_btn(pb, "DEL",   self._delete_profile, color=DANGER).pack(side="left", expand=True, fill="x", padx=(2,0))

        self.profile_list = tk.Listbox(pf, bg=BG_CARD, fg=TEXT_PRI, font=FONT_SMALL,
                                        selectbackground=ACCENT, selectforeground=BG_DARK,
                                        height=3, borderwidth=0, highlightthickness=1,
                                        highlightcolor=BORDER, relief="flat")
        self.profile_list.pack(fill="x", pady=2)

        # ── IMAGE CONTROLS ───────────────────────────────────────────────────
        self._section(parent, "IMAGE CONTROLS")
        cf = tk.Frame(parent, bg=BG_PANEL)
        cf.pack(fill="x", padx=12, pady=2)
        self._slider_row(cf, "BRIGHTNESS", 0.2, 3.0, self._on_brightness)
        self._slider_row(cf, "CONTRAST",   0.2, 3.0, self._on_contrast)
        self._slider_row(cf, "ZOOM",       1.0, 5.0, self._on_zoom)

        # ── OVERLAYS / TRANSFORM ─────────────────────────────────────────────
        self._section(parent, "OVERLAYS / TRANSFORM")
        tf = tk.Frame(parent, bg=BG_PANEL)
        tf.pack(fill="x", padx=12, pady=2)
        self.var_grid = tk.BooleanVar(value=False)
        self.var_ts   = tk.BooleanVar(value=True)
        self.var_fh   = tk.BooleanVar(value=False)
        self.var_fv   = tk.BooleanVar(value=False)
        self._chk(tf, "GRID OVERLAY",   self.var_grid, self._toggle_grid)
        self._chk(tf, "TIMESTAMP",       self.var_ts,   self._toggle_ts)
        self._chk(tf, "FLIP HORIZONTAL", self.var_fh,   self._toggle_fh)
        self._chk(tf, "FLIP VERTICAL",   self.var_fv,   self._toggle_fv)

    def _build_feed_area(self, parent):
        self.canvas = tk.Canvas(parent, bg="#000000", highlightthickness=1, highlightbackground=BORDER, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, pady=(0, 6))
        self.canvas.create_text(640, 360, text="[ NO SIGNAL ]", font=("Courier New", 22, "bold"), fill=BORDER, tags="placeholder")

        bar = tk.Frame(parent, bg=BG_PANEL, height=52)
        bar.pack(fill="x")
        bar.pack_propagate(False)

        self._tool_btn(bar, "📷  SNAPSHOT",  self._capture_snapshot, ACCENT2)
        self.rec_btn = self._tool_btn(bar, "⏺  RECORD", self._toggle_record, DANGER)
        self._tool_btn(bar, "📁  SAVE DIR",  self._open_save_dir, TEXT_SEC)

        tk.Label(bar, text="RES:", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_SEC).pack(side="right", padx=(0,4))
        self.res_var = tk.StringVar(value="Auto")
        res_cb = ttk.Combobox(bar, textvariable=self.res_var, font=FONT_SMALL, values=["Auto","1920x1080","1280x720","640x480","320x240"], state="readonly", width=10)
        res_cb.pack(side="right", padx=6, pady=8)
        self._style_cb(res_cb)

        self.coord_label = tk.Label(bar, text="X:--- Y:---", font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_SEC)
        self.coord_label.pack(side="right", padx=12)
        self.canvas.bind("<Motion>", self._on_mouse_move)

        self.clock_label = tk.Label(bar, text="", font=FONT_MONO, bg=BG_PANEL, fg=TEXT_SEC)
        self.clock_label.pack(side="right", padx=16)
        self._tick_clock()

    def _build_step_guide(self, parent):
        """Build the right-side step guide panel with a video player and step status cards."""
        # Header
        hdr = tk.Frame(parent, bg=BG_PANEL)
        hdr.pack(fill="x", padx=8, pady=(10, 4))
        tk.Label(hdr, text="⬡ ASSEMBLY GUIDE", font=("Courier New", 11, "bold"),
                 bg=BG_PANEL, fg=ACCENT).pack(side="left")

        # ── Step Reference Video Player ──
        vid_frame = tk.Frame(parent, bg=BG_CARD, highlightthickness=1,
                             highlightbackground=BORDER, padx=4, pady=4)
        vid_frame.pack(fill="x", padx=8, pady=4)
        
        self.step_video_title = tk.Label(vid_frame, text="Active Step Video Reference", font=("Courier New", 8, "bold"),
                                        bg=BG_CARD, fg=ACCENT2)
        self.step_video_title.pack(anchor="w", padx=2, pady=(0, 2))
                 
        self.step_video_label = tk.Label(vid_frame, bg="#000000", text="NO VIDEO", 
                                         font=("Courier New", 10, "bold"), fg=TEXT_SEC)
        self.step_video_label.pack(fill="x", expand=True, pady=2)

        # List of step metadata
        self.step_frames = {}
        self.step_labels = {}
        self.step_desc_labels = {}
        self._guide_pulse_state = False
        
        step_info = [
            ("STEP 1", "Place Anti-Roll Bar\non mounting fixture"),
            ("STEP 2", "Mount 2 rubber dampers\nonto the bar"),
            ("STEP 3", "Place 2 hinge clamps\nover the dampers"),
            ("STEP 4", "Assemble bell crank levers\nand secure fasteners"),
        ]

        for i, (title, desc) in enumerate(step_info):
            # Card frame for each step (smaller, since no static images now)
            card = tk.Frame(parent, bg=BG_CARD, highlightthickness=1,
                           highlightbackground=BORDER, padx=6, pady=6, cursor="hand2")
            card.pack(fill="x", padx=8, pady=3)
            self.step_frames[i] = card

            # Step title row
            title_row = tk.Frame(card, bg=BG_CARD)
            title_row.pack(fill="x")
            
            lbl_title = tk.Label(title_row, text=title, font=("Courier New", 9, "bold"),
                                bg=BG_CARD, fg=TEXT_PRI, anchor="w", cursor="hand2")
            lbl_title.pack(side="left")
            self.step_labels[i] = lbl_title

            desc_lbl = tk.Label(card, text=desc, font=("Courier New", 7),
                                bg=BG_CARD, fg=TEXT_SEC, anchor="w", justify="left", cursor="hand2")
            desc_lbl.pack(fill="x", pady=(2, 0))
            self.step_desc_labels[i] = desc_lbl

            # Bind mouse click event to card and all its child widgets
            handler = lambda event, idx=i: self._on_step_click(idx)
            card.bind("<Button-1>", handler)
            lbl_title.bind("<Button-1>", handler)
            desc_lbl.bind("<Button-1>", handler)
            title_row.bind("<Button-1>", handler)

        # Start the video playback loop
        self.step_video_files = {
            "STEP_1": os.path.join(os.path.dirname(os.path.abspath(__file__)), "step1.mp4"),
            "STEP_2": os.path.join(os.path.dirname(os.path.abspath(__file__)), "step2.mp4"),
            "STEP_3": os.path.join(os.path.dirname(os.path.abspath(__file__)), "step3.avi"),
            "STEP_4": os.path.join(os.path.dirname(os.path.abspath(__file__)), "step4.avi"),
            "COMPLETE": os.path.join(os.path.dirname(os.path.abspath(__file__)), "step4.avi"),
        }
        
        self._animate_step_guide()
        self._update_step_video()

    def _on_step_click(self, step_idx):
        """Handle clicking on a step to manually select it for video preview."""
        step_names = ["STEP_1", "STEP_2", "STEP_3", "STEP_4"]
        if 0 <= step_idx < len(step_names):
            self.selected_preview_step = step_names[step_idx]

    def _update_step_video(self):
        """Update step video playback, looping frames of the current active step's video."""
        # Auto-sync back to AI active step if AI transitioned steps
        if self.current_step != self.last_ai_step:
            self.last_ai_step = self.current_step
            self.selected_preview_step = None

        target_step = self.selected_preview_step if self.selected_preview_step else self.current_step
        target_path = self.step_video_files.get(target_step)

        # Update player header label to show if we're manual previewing or autosyncing
        if self.selected_preview_step:
            self.step_video_title.config(text=f"👁 Previewing: {target_step.replace('_', ' ')}", fg=ACCENT)
        else:
            self.step_video_title.config(text="Active Step Video Reference", fg=ACCENT2)

        # Switch video file if step changed
        if target_path != self.step_video_path:
            if self.step_video_cap is not None:
                self.step_video_cap.release()
                self.step_video_cap = None
            
            self.step_video_path = target_path
            if target_path and os.path.exists(target_path):
                self.step_video_cap = cv2.VideoCapture(target_path)
            else:
                self.step_video_label.config(image='', text=f"NO VIDEO\n{target_step}", bg="#000000")

        # Read and display next frame
        if self.step_video_cap is not None and self.step_video_cap.isOpened():
            ret, frame = self.step_video_cap.read()
            if not ret:
                # Loop video to beginning
                self.step_video_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = self.step_video_cap.read()

            if ret and frame is not None:
                try:
                    # Resize to fit right panel video widget (approx 260x146 for 16:9)
                    h, w = frame.shape[:2]
                    new_w = 260
                    new_h = int(h * new_w / w)
                    frame_resized = cv2.resize(frame, (new_w, new_h))
                    
                    frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                    pil_img = Image.fromarray(frame_rgb)
                    tk_img = ImageTk.PhotoImage(image=pil_img)
                    
                    self.step_video_tk = tk_img  # prevent garbage collection
                    self.step_video_label.config(image=tk_img, text="")
                except Exception:
                    pass

        # Schedule next update in ~33ms (30 FPS)
        self.root.after(33, self._update_step_video)

    def _animate_step_guide(self):
        """Animate the step guide to highlight the current active step."""
        self._guide_pulse_state = not self._guide_pulse_state

        # Map current_step to index
        step_map = {"STEP_1": 0, "STEP_2": 1, "STEP_3": 2, "STEP_4": 3, "COMPLETE": -1}
        active = step_map.get(self.current_step, 0)
        
        target_step = self.selected_preview_step if self.selected_preview_step else self.current_step
        previewed = step_map.get(target_step, 0)

        for i in range(4):
            card = self.step_frames.get(i)
            lbl = self.step_labels.get(i)
            desc_lbl = self.step_desc_labels.get(i)
            if card is None or lbl is None or desc_lbl is None:
                continue

            if active == -1:
                # All complete - show all green
                card.config(highlightbackground=SUCCESS, highlightthickness=2, bg=BG_CARD)
                lbl.config(fg=SUCCESS, bg=BG_CARD)
                desc_lbl.config(fg=SUCCESS, bg=BG_CARD)
            elif i == previewed and self.selected_preview_step is not None:
                # User clicked step (being previewed manually)
                card.config(highlightbackground=ACCENT, highlightthickness=2, bg=BG_CARD)
                lbl.config(fg=ACCENT, bg=BG_CARD)
                desc_lbl.config(fg=TEXT_PRI, bg=BG_CARD)
            elif i == active:
                # Active step according to AI - pulse glow
                glow = ACCENT if self._guide_pulse_state else ACCENT2
                card.config(highlightbackground=glow, highlightthickness=2, bg=BG_CARD)
                lbl.config(fg=ACCENT, bg=BG_CARD)
                desc_lbl.config(fg=TEXT_PRI, bg=BG_CARD)
            elif i < active:
                # Completed step
                card.config(highlightbackground=SUCCESS, highlightthickness=1, bg=BG_CARD)
                lbl.config(fg=SUCCESS, bg=BG_CARD)
                desc_lbl.config(fg=TEXT_SEC, bg=BG_CARD)
            else:
                # Future step
                card.config(highlightbackground=BORDER, highlightthickness=1, bg=BG_CARD)
                lbl.config(fg=TEXT_SEC, bg=BG_CARD)
                desc_lbl.config(fg=TEXT_SEC, bg=BG_CARD)

        self.root.after(800, self._animate_step_guide)

    # ══════════════════════════════════════════════════════════════════════════
    #  WIDGET HELPERS
    # ══════════════════════════════════════════════════════════════════════════
    def _section(self, parent, title):
        f = tk.Frame(parent, bg=BG_PANEL)
        f.pack(fill="x", padx=12, pady=(10, 2))
        tk.Label(f, text=title, font=("Courier New", 8, "bold"), bg=BG_PANEL, fg=ACCENT).pack(side="left")
        tk.Frame(f, bg=BORDER, height=1).pack(side="left", fill="x", expand=True, padx=6)

    def _field_label(self, parent, text):
        tk.Label(parent, text=text, font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_SEC).pack(anchor="w", pady=(4,0))

    def _entry(self, parent, var, placeholder=""):
        e = tk.Entry(parent, textvariable=var, font=FONT_MONO, bg=BG_CARD, fg=TEXT_PRI,
                     insertbackground=ACCENT, relief="flat", borderwidth=4, highlightthickness=1,
                     highlightcolor=ACCENT, highlightbackground=BORDER)
        e.pack(fill="x", pady=1)
        return e

    def _toggle_btn(self, parent, text, cmd):
        return tk.Button(parent, text=text, font=FONT_BOLD, bg=BG_CARD, fg=TEXT_SEC, relief="flat", bd=0,
                         activebackground=ACCENT, activeforeground=BG_DARK, cursor="hand2", pady=6, command=cmd)

    def _action_btn(self, parent, text, cmd, color=ACCENT):
        return tk.Button(parent, text=text, font=FONT_BOLD, bg=color, fg=BG_DARK, relief="flat", bd=0,
                         activebackground=TEXT_PRI, activeforeground=BG_DARK, cursor="hand2", pady=8, command=cmd)

    def _mini_btn(self, parent, text, cmd, color=ACCENT):
        return tk.Button(parent, text=text, font=("Courier New", 8, "bold"), bg=BG_CARD, fg=color, relief="flat", bd=0,
                         activebackground=color, activeforeground=BG_DARK, cursor="hand2", pady=4, command=cmd,
                         highlightthickness=1, highlightbackground=color)

    def _tool_btn(self, parent, text, cmd, color=ACCENT):
        b = tk.Button(parent, text=text, font=FONT_BOLD, bg=BG_CARD, fg=color, relief="flat", bd=0,
                      activebackground=color, activeforeground=BG_DARK, cursor="hand2", padx=12, pady=10, command=cmd)
        b.pack(side="left", padx=6, pady=6)
        return b

    def _slider_row(self, parent, label, from_, to, cmd):
        tk.Label(parent, text=label, font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_SEC).pack(anchor="w")
        s = tk.Scale(parent, from_=from_, to=to, resolution=0.05, orient="horizontal", bg=BG_PANEL, fg=TEXT_PRI,
                     troughcolor=BG_CARD, activebackground=ACCENT, highlightthickness=0, sliderrelief="flat",
                     sliderlength=14, showvalue=True, font=FONT_SMALL, command=cmd)
        s.set(1.0)
        s.pack(fill="x", pady=1)
        return s

    def _chk(self, parent, text, var, cmd):
        return tk.Checkbutton(parent, text=text, variable=var, font=FONT_SMALL, bg=BG_PANEL, fg=TEXT_PRI,
                               activebackground=BG_PANEL, activeforeground=ACCENT, selectcolor=BG_CARD,
                               command=cmd, cursor="hand2").pack(anchor="w", pady=1)

    def _style_cb(self, cb):
        s = ttk.Style()
        s.theme_use("default")
        s.configure("TCombobox", fieldbackground=BG_CARD, background=BG_CARD, foreground=TEXT_PRI,
                    selectbackground=ACCENT, selectforeground=BG_DARK, borderwidth=0)
        cb.configure(style="TCombobox")

    # ══════════════════════════════════════════════════════════════════════════
    #  SOURCE TYPE TOGGLE
    # ══════════════════════════════════════════════════════════════════════════
    def _set_type(self, t):
        self.cam_type.set(t)
        if t == "webcam":
            self.btn_webcam.config(bg=ACCENT, fg=BG_DARK)
            self.btn_ipcam.config(bg=BG_CARD, fg=TEXT_SEC)
            if hasattr(self, "ipcam_frame"):
                self.ipcam_frame.pack_forget()
            if hasattr(self, "webcam_frame"):
                self.webcam_frame.pack(fill="x", padx=12, pady=2)
        else:
            self.btn_ipcam.config(bg=ACCENT, fg=BG_DARK)
            self.btn_webcam.config(bg=BG_CARD, fg=TEXT_SEC)
            if hasattr(self, "webcam_frame"):
                self.webcam_frame.pack_forget()
            if hasattr(self, "ipcam_frame"):
                self.ipcam_frame.pack(fill="x", padx=12, pady=2)

    # ══════════════════════════════════════════════════════════════════════════
    #  RTSP LINK BOOK
    # ══════════════════════════════════════════════════════════════════════════
    def _refresh_rtsp_dropdown(self):
        names = [e["name"] for e in self.rtsp_book]
        self.rtsp_dropdown["values"] = names
        if names:
            self.rtsp_dropdown.current(0)
            self.rtsp_sel_var.set(names[0])
        else:
            self.rtsp_sel_var.set("")

    def _refresh_url_preview(self, *_):
        url = self._build_url()
        short = url if len(url) <= 55 else url[:52] + "…"
        self.url_preview.config(text=short)

    def _build_url(self):
        custom = self.ip_custom.get().strip()
        if custom:
            return custom
        proto = self.ip_proto.get()
        user  = self.ip_user.get().strip()
        pwd   = self.ip_pass.get().strip()
        addr  = self.ip_addr.get().strip()
        port  = self.ip_port.get().strip()
        path  = self.ip_path.get().strip()
        auth  = f"{user}:{pwd}@" if user and pwd else f"{user}@" if user else ""
        return f"{proto}://{auth}{addr}:{port}{path}"

    def _on_rtsp_book_select(self, _event=None):
        sel = self.rtsp_sel_var.get()
        entry = next((e for e in self.rtsp_book if e["name"] == sel), None)
        if entry:
            self._apply_rtsp_entry(entry)
            self._flash_status(f"LOADED: {sel}", ACCENT2)

    def _apply_rtsp_entry(self, entry):
        self.ip_label.set(entry.get("name", ""))
        self.ip_proto.set(entry.get("proto", "rtsp"))
        self.ip_addr.set(entry.get("addr", ""))
        self.ip_port.set(entry.get("port", "554"))
        self.ip_user.set(entry.get("user", ""))
        self.ip_pass.set(entry.get("pass", ""))
        self.ip_path.set(entry.get("path", "/stream1"))
        self.ip_custom.set(entry.get("custom", ""))

    def _load_rtsp_from_book(self):
        sel = self.rtsp_sel_var.get()
        if not sel:
            messagebox.showinfo("Select Entry", "Choose an entry from the dropdown first.")
            return
        entry = next((e for e in self.rtsp_book if e["name"] == sel), None)
        if entry:
            self._set_type("ipcam")
            self._apply_rtsp_entry(entry)
            self._flash_status(f"READY: {sel}", SUCCESS)

    def _save_to_rtsp_book(self):
        label = self.ip_label.get().strip()
        if not label:
            messagebox.showwarning("Label Required", "Enter a Camera Label before saving.")
            return
        url = self._build_url()
        if not url or url.startswith("rtsp://::"):
            messagebox.showwarning("Invalid URL", "Please fill in IP address and other fields first.")
            return
        entry = {
            "name":   label,
            "proto":  self.ip_proto.get(),
            "addr":   self.ip_addr.get().strip(),
            "port":   self.ip_port.get().strip(),
            "user":   self.ip_user.get().strip(),
            "pass":   self.ip_pass.get().strip(),
            "path":   self.ip_path.get().strip(),
            "custom": self.ip_custom.get().strip(),
        }
        self.rtsp_book = [e for e in self.rtsp_book if e["name"] != label]
        self.rtsp_book.append(entry)
        _save_json(RTSP_BOOK, self.rtsp_book)
        self._refresh_rtsp_dropdown()
        self.rtsp_sel_var.set(label)
        self._flash_status(f"SAVED TO BOOK: {label}", SUCCESS)

    def _edit_rtsp_entry(self):
        sel = self.rtsp_sel_var.get()
        if not sel:
            messagebox.showinfo("Select Entry", "Choose an entry to edit.")
            return
        idx = next((i for i, e in enumerate(self.rtsp_book) if e["name"] == sel), None)
        if idx is None:
            return
        self._apply_rtsp_entry(self.rtsp_book[idx])
        new_name = simpledialog.askstring("Rename Entry", "New name for this entry:", initialvalue=sel, parent=self.root)
        if new_name and new_name.strip():
            self.rtsp_book[idx]["name"] = new_name.strip()
            self.ip_label.set(new_name.strip())
            _save_json(RTSP_BOOK, self.rtsp_book)
            self._refresh_rtsp_dropdown()
            self.rtsp_sel_var.set(new_name.strip())
            self._flash_status(f"RENAMED → {new_name.strip()}", ACCENT2)

    def _delete_rtsp_entry(self):
        sel = self.rtsp_sel_var.get()
        if not sel:
            return
        if messagebox.askyesno("Delete?", f"Remove '{sel}' from RTSP book?"):
            self.rtsp_book = [e for e in self.rtsp_book if e["name"] != sel]
            _save_json(RTSP_BOOK, self.rtsp_book)
            self._refresh_rtsp_dropdown()
            self._flash_status(f"DELETED: {sel}", DANGER)

    # ══════════════════════════════════════════════════════════════════════════
    #  YOLO / AI HELPERS
    # ══════════════════════════════════════════════════════════════════════════
    def _browse_model(self):
        path = filedialog.askopenfilename(filetypes=[("PyTorch Weights", "*.pt")], title="Select YOLOv8 Segmentation Weights")
        if path:
            self.model_path.set(path)

    def _toggle_ai_load(self):
        if not YOLO_AVAILABLE:
            messagebox.showerror("Ultralytics Missing", "The 'ultralytics' library is not installed.\nRun 'pip install ultralytics'.")
            self.enable_ai.set(False)
            return

        m_path = self.model_path.get().strip()
        if not os.path.exists(m_path):
            self.ai_status.set("Model file not found!")
            self.lbl_ai_status.config(fg=DANGER)
            self.enable_ai.set(False)
            return

        self.ai_status.set("Loading Model...")
        self.lbl_ai_status.config(fg=WARNING)
        self.root.update()

        def load_task():
            try:
                temp_model = YOLO(m_path)
                with self.yolo_lock:
                    self.yolo_model = temp_model
                self.ai_status.set(f"Loaded: {os.path.basename(m_path)}")
                self.lbl_ai_status.config(fg=SUCCESS)
            except Exception as e:
                self.ai_status.set(f"Load failed: {str(e)[:25]}...")
                self.lbl_ai_status.config(fg=DANGER)
                self.enable_ai.set(False)

        threading.Thread(target=load_task, daemon=True).start()

    def _on_toggle_ai(self):
        if self.enable_ai.get() and self.yolo_model is None:
            self._toggle_ai_load()
        if not self.enable_ai.get():
            self.lbl_flag.config(text="AI DEACTIVATED", fg=TEXT_SEC, bg=BG_CARD)
            self.lbl_safety.config(text="AI OFFLINE", fg=TEXT_SEC, bg=BG_CARD)
            self.lbl_chk_bar.config(text="[ ] Anti-Roll Bar (>=1)", fg=TEXT_SEC)
            self.lbl_chk_damper.config(text="[ ] Rubber Dampers (>=2)", fg=TEXT_SEC)
            self.lbl_chk_hinge.config(text="[ ] Hinge Clamps (>=2)", fg=TEXT_SEC)
            self.lbl_chk_lever.config(text="[ ] Bell Crank Levers (>=2)", fg=TEXT_SEC)
            self.lbl_chk_fasteners.config(text="[ ] Fasteners (Bolts/Nuts/Washers)", fg=TEXT_SEC)
            self.lbl_chk_gloves.config(text="[ ] Operator Gloves Detected", fg=TEXT_SEC)
            self.lbl_step.config(text="AI OFFLINE\nEnable AI to track step progression", fg=TEXT_SEC)

    def _update_ui_counts(self):
        # Update counts on sidebar list
        for name in CLASS_NAMES:
            self.labels_dict[name].config(text=str(self.class_counts.get(name, 0)))

        # Update Checklist UI
        if self.enable_ai.get() and self.yolo_model is not None:
            # Bar check (need >= 1)
            bar_count = self.class_counts.get("bar", 0)
            bar_ok = bar_count >= 1
            self.lbl_chk_bar.config(
                text=f"{'✓' if bar_ok else '✗'} Anti-Roll Bar ({bar_count}/1)",
                fg=SUCCESS if bar_ok else DANGER
            )

            # Rubber damper check (need >= 2)
            damper_count = self.class_counts.get("rubber_damper", 0)
            damper_ok = damper_count >= 2
            self.lbl_chk_damper.config(
                text=f"{'✓' if damper_ok else '✗'} Rubber Dampers ({damper_count}/2)",
                fg=SUCCESS if damper_ok else DANGER
            )

            # Hinge check (need >= 2)
            hinge_count = self.class_counts.get("hinge", 0)
            hinge_ok = hinge_count >= 2
            self.lbl_chk_hinge.config(
                text=f"{'✓' if hinge_ok else '✗'} Hinge Clamps ({hinge_count}/2)",
                fg=SUCCESS if hinge_ok else DANGER
            )

            # Bell crank lever check (need >= 2)
            lever_count = self.class_counts.get("bell_crank_lever", 0)
            lever_ok = lever_count >= 2
            self.lbl_chk_lever.config(
                text=f"{'✓' if lever_ok else '✗'} Bell Crank Levers ({lever_count}/2)",
                fg=SUCCESS if lever_ok else DANGER
            )

            # Fasteners check (need hex_flange_bolts >= 4, flange_nuts >= 4, high_tensile_bolts >= 2, nylon_lock_nuts >= 2, washers >= 6)
            hfb_count = self.class_counts.get("hex_flange_bolt", 0)
            fn_count = self.class_counts.get("flange_nut", 0)
            htb_count = self.class_counts.get("high_tensile_bolt", 0)
            nln_count = self.class_counts.get("nylon_lock_nut", 0)
            w_count = self.class_counts.get("washer", 0)
            
            fasteners_ok = (hfb_count >= 4) and (fn_count >= 4) and (htb_count >= 2) and (nln_count >= 2) and (w_count >= 6)
            self.lbl_chk_fasteners.config(
                text=f"{'✓' if fasteners_ok else '✗'} Fasteners (B:{hfb_count+htb_count}/6 N:{fn_count+nln_count}/6 W:{w_count}/6)",
                fg=SUCCESS if fasteners_ok else DANGER
            )

            # Gloves presence check
            gloves_count = self.class_counts.get("gloves", 0)
            gloves_ok = gloves_count > 0
            self.lbl_chk_gloves.config(
                text=f"{'✓' if gloves_ok else '✗'} Operator Gloves ({'Detected' if gloves_ok else 'None'})",
                fg=SUCCESS if gloves_ok else DANGER
            )

            # Active Step label update
            step_text = self.current_step
            if step_text == "STEP_1":
                self.lbl_step.config(text=f"STEP 1/4\n{self.step_description}", fg=ACCENT2)
            elif step_text == "STEP_2":
                self.lbl_step.config(text=f"STEP 2/4\n{self.step_description}", fg=ACCENT)
            elif step_text == "STEP_3":
                self.lbl_step.config(text=f"STEP 3/4\n{self.step_description}", fg=WARNING)
            elif step_text == "STEP_4":
                self.lbl_step.config(text=f"STEP 4/4\n{self.step_description}", fg="#a855f7")
            else:
                self.lbl_step.config(text=f"COMPLETE\n{self.step_description}", fg=SUCCESS)

            # Update Large Flag Box
            if self.assembly_passed:
                self.lbl_flag.config(text="● ASSEMBLY OK (PASS)", fg=BG_DARK, bg=SUCCESS)
            else:
                self.lbl_flag.config(text="● REJECT (FAIL)", fg=TEXT_PRI, bg=DANGER)

            # Update Safety compliance flag
            if gloves_ok:
                self.lbl_safety.config(text="● GLOVES DETECTED", fg=BG_DARK, bg=SUCCESS)
            else:
                self.lbl_safety.config(text="● NO GLOVES DETECTED", fg=BG_DARK, bg=DANGER)

    # ══════════════════════════════════════════════════════════════════════════
    #  DEVICE SCAN (webcam)
    # ══════════════════════════════════════════════════════════════════════════
    def _scan_devices(self):
        self._update_status("SCANNING...", WARNING)
        self.root.update()
        found = []
        for i in range(8):
            cap = cv2.VideoCapture(i)
            if cap.isOpened():
                found.append(f"Device {i}")
                cap.release()
        if found:
            self.device_cb["values"] = found
            self.device_cb.current(0)
            self._update_status(f"FOUND {len(found)} DEVICE(S)", SUCCESS)
        else:
            self._update_status("NO DEVICES FOUND", DANGER)

    def _on_device_select(self, _):
        sel = self.device_var.get()
        if sel.startswith("Device "):
            self.webcam_index.set(sel.split()[-1])

    # ══════════════════════════════════════════════════════════════════════════
    #  CONNECT / DISCONNECT
    # ══════════════════════════════════════════════════════════════════════════
    def _connect(self):
        if self.is_running:
            self._disconnect()
        self._update_status("CONNECTING...", WARNING)
        self.root.update()

        if self.cam_type.get() == "webcam":
            src = int(self.webcam_index.get())
        else:
            src = self._build_url()

        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            self._update_status("FAILED", DANGER)
            messagebox.showerror("Connection Failed", f"Could not open:\n{src}")
            return

        res = self.res_var.get()
        if res != "Auto":
            w, h = map(int, res.split("x"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH,  w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)

        self.cap        = cap
        self.is_running = True
        self._update_status("LIVE", SUCCESS)
        self.canvas.delete("placeholder")

        self.feed_thread = threading.Thread(target=self._feed_loop, daemon=True)
        self.feed_thread.start()
        self._render_loop()

    def _disconnect(self):
        self.is_running = False
        if self.is_recording:
            self._stop_recording()
        time.sleep(0.15)
        if self.cap:
            self.cap.release()
            self.cap = None
        self.canvas.delete("all")
        cw = self.canvas.winfo_width()  or 640
        ch = self.canvas.winfo_height() or 360
        self.canvas.create_text(cw//2, ch//2, text="[ NO SIGNAL ]", font=("Courier New", 22, "bold"), fill=BORDER, tags="placeholder")
        self._update_status("DISCONNECTED", TEXT_SEC)
        self.fps_label.config(text="FPS: --")

        # reset counts
        for name in CLASS_NAMES:
            self.class_counts[name] = 0
        self.assembly_passed = False
        self._update_ui_counts()

    # ══════════════════════════════════════════════════════════════════════════
    #  FEED LOOP  (background thread)
    # ══════════════════════════════════════════════════════════════════════════
    def _feed_loop(self):
        while self.is_running and self.cap:
            ret, frame = self.cap.read()
            if not ret:
                self._update_status("SIGNAL LOST", DANGER)
                break
            self.fps_counter += 1
            now = time.time()
            if now - self.fps_time >= 1.0:
                self.fps_display = self.fps_counter
                self.fps_counter = 0
                self.fps_time    = now
            
            if self.flip_h: frame = cv2.flip(frame, 1)
            if self.flip_v: frame = cv2.flip(frame, 0)
            
            # --- AI PROCESSING BLOCK ---
            annotated = None
            temp_counts = {name: 0 for name in CLASS_NAMES}
            temp_passed = False
            
            if self.enable_ai.get() and self.yolo_model is not None:
                with self.yolo_lock:
                    # Run inference at smaller scale imgsz=320 for CPU efficiency; lower threshold to 15% for better sensitivity
                    results = self.yolo_model.predict(frame, imgsz=320, verbose=False, conf=0.15)
                
                annotated = frame.copy()
                
                if results and len(results) > 0:
                    r = results[0]
                    # Update counts
                    if r.boxes is not None:
                        for box in r.boxes:
                            cls_id = int(box.cls[0])
                            if 0 <= cls_id < len(CLASS_NAMES):
                                name = CLASS_NAMES[cls_id]
                                temp_counts[name] += 1
                    
                    # Check Assembly quality rules
                    bar_count = temp_counts.get("bar", 0)
                    damper_count = temp_counts.get("rubber_damper", 0)
                    hinge_count = temp_counts.get("hinge", 0)
                    lever_count = temp_counts.get("bell_crank_lever", 0)
                    
                    hfb_count = temp_counts.get("hex_flange_bolt", 0)
                    fn_count = temp_counts.get("flange_nut", 0)
                    htb_count = temp_counts.get("high_tensile_bolt", 0)
                    nln_count = temp_counts.get("nylon_lock_nut", 0)
                    w_count = temp_counts.get("washer", 0)
                    gloves_count = temp_counts.get("gloves", 0)

                    bar_ok = bar_count >= 1
                    damper_ok = damper_count >= 2
                    hinge_ok = hinge_count >= 2
                    lever_ok = lever_count >= 2
                    fasteners_ok = (hfb_count >= 4) and (fn_count >= 4) and (htb_count >= 2) and (nln_count >= 2) and (w_count >= 6)
                    gloves_ok = gloves_count > 0
                    
                    temp_passed = bar_ok and damper_ok and hinge_ok and lever_ok and fasteners_ok
                    
                    temp_rules = {
                        "bar": bar_ok,
                        "bushing": damper_ok,
                        "bracket": hinge_ok,
                        "bolt": fasteners_ok,
                        "ratio": True,
                        "gloves": gloves_ok
                    }

                    # Track assembly sequence step
                    if bar_count == 0:
                        temp_step = "STEP_1"
                        temp_desc = "Place the Anti-Roll Bar on the mounting fixture."
                    elif damper_count < 2:
                        temp_step = "STEP_2"
                        temp_desc = f"Mount 2 rubber dampers onto the bar ({damper_count}/2 mounted)"
                    elif hinge_count < 2:
                        temp_step = "STEP_3"
                        temp_desc = f"Place 2 hinge clamps over the dampers ({hinge_count}/2 placed)"
                    elif lever_count < 2:
                        temp_step = "STEP_4"
                        temp_desc = f"Attach 2 bell crank levers to the ends of the bar ({lever_count}/2 attached)"
                    elif not fasteners_ok:
                        temp_step = "STEP_4"
                        temp_desc = f"Secure components with bolts, washers, and nuts (Hex: {hfb_count}/4 HT: {htb_count}/2)"
                    else:
                        temp_step = "COMPLETE"
                        temp_desc = "ARB Assembly Fully Verified"
                    
                    # Draw segmentation masks or bounding boxes
                    if r.masks is not None and len(r.masks.xy) > 0:
                        overlay = annotated.copy()
                        for mask_xy, cls_tensor in zip(r.masks.xy, r.boxes.cls):
                            cls_id = int(cls_tensor)
                            if 0 <= cls_id < len(CLASS_NAMES):
                                color = CLASS_COLORS[cls_id]
                                pts = mask_xy.astype(np.int32)
                                # Draw filled transparency mask
                                cv2.fillPoly(overlay, [pts], color)
                                # Draw solid outline border
                                cv2.polylines(annotated, [pts], True, color, 2)
                        
                        # Transparency blending
                        cv2.addWeighted(overlay, 0.4, annotated, 0.6, 0, annotated)
                    elif r.boxes is not None:
                        # Fallback to drawing bounding boxes for standard object detection
                        for box in r.boxes:
                            cls_id = int(box.cls[0])
                            if 0 <= cls_id < len(CLASS_NAMES):
                                color = CLASS_COLORS[cls_id]
                                x1, y1, x2, y2 = map(int, box.xyxy[0])
                                # Draw rectangle
                                cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
                                # Draw small background card for label text
                                label = f"{CLASS_NAMES[cls_id]} {float(box.conf[0]):.2f}"
                                (w_lbl, h_lbl), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_DUPLEX, 0.4, 1)
                                cv2.rectangle(annotated, (x1, y1 - h_lbl - 4), (x1 + w_lbl + 4, y1), color, -1)
                                cv2.putText(annotated, label, (x1 + 2, y1 - 2), cv2.FONT_HERSHEY_DUPLEX, 0.4, (255, 255, 255), 1)

                    # Draw large overlay banner on video frame
                    h_img, w_img = annotated.shape[:2]
                    banner_w, banner_h = 240, 60
                    # Position banner at top right
                    bx1, by1 = w_img - banner_w - 20, 20
                    bx2, by2 = w_img - 20, 20 + banner_h
                    
                    # Color depending on status (BGR format)
                    banner_color = (63, 185, 80) if temp_passed else (73, 81, 248) # SUCCESS vs DANGER
                    
                    # Glassmorphism overlay for banner
                    banner_overlay = annotated.copy()
                    cv2.rectangle(banner_overlay, (bx1, by1), (bx2, by2), banner_color, -1)
                    cv2.addWeighted(banner_overlay, 0.7, annotated, 0.3, 0, annotated)
                    cv2.rectangle(annotated, (bx1, by1), (bx2, by2), (255, 255, 255), 1) # thin border
                    
                    # Add Banner Text
                    text = "PASS" if temp_passed else "REJECT"
                    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, 0.8, 2)
                    tx = bx1 + (banner_w - tw) // 2
                    ty = by1 + (banner_h + th) // 2
                    cv2.putText(annotated, text, (tx, ty), cv2.FONT_HERSHEY_DUPLEX, 0.8, (255, 255, 255), 2)
            
            with self.frame_lock:
                self.current_frame = frame.copy()
                self.annotated_frame = annotated.copy() if annotated is not None else None
                self.class_counts = temp_counts
                self.assembly_passed = temp_passed
                self.rules_status = temp_rules if 'temp_rules' in locals() else self.rules_status
                self.current_step = temp_step if 'temp_step' in locals() else "STEP_1"
                self.step_description = temp_desc if 'temp_desc' in locals() else "Place GSL Bracket on fixture"
            
            # Refresh counts and checklist on main UI thread
            self.root.after_idle(self._update_ui_counts)
            
            if self.is_recording and self.video_writer:
                rec_frame = annotated if annotated is not None else frame
                self.video_writer.write(rec_frame)

    # ══════════════════════════════════════════════════════════════════════════
    #  RENDER LOOP  (main thread, every 30 ms)
    # ══════════════════════════════════════════════════════════════════════════
    def _render_loop(self):
        if not self.is_running:
            return

        with self.frame_lock:
            if self.enable_ai.get() and self.annotated_frame is not None:
                frame = self.annotated_frame.copy()
            else:
                frame = self.current_frame.copy() if self.current_frame is not None else None

        if frame is not None:
            if self.zoom_level != 1.0:
                h, w = frame.shape[:2]
                cx, cy = w//2, h//2
                nw = max(1, int(w / self.zoom_level))
                nh = max(1, int(h / self.zoom_level))
                x1 = max(0, cx - nw//2)
                y1 = max(0, cy - nh//2)
                frame = cv2.resize(frame[y1:y1+nh, x1:x1+nw], (w, h))

            pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if self.brightness != 1.0:
                pil = ImageEnhance.Brightness(pil).enhance(self.brightness)
            if self.contrast != 1.0:
                pil = ImageEnhance.Contrast(pil).enhance(self.contrast)
            frame = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

            if self.show_timestamp:
                ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
                cv2.putText(frame, ts, (10, 24), cv2.FONT_HERSHEY_DUPLEX, 0.6, (0,0,0),   3)
                cv2.putText(frame, ts, (10, 24), cv2.FONT_HERSHEY_DUPLEX, 0.6, (230,230,230), 1)

            if self.show_grid:
                h, w = frame.shape[:2]
                for x in range(0, w, w//3):
                    cv2.line(frame, (x, 0), (x, h), (70,70,70), 1)
                for y in range(0, h, h//3):
                    cv2.line(frame, (0, y), (w, y), (70,70,70), 1)

            if self.is_recording:
                h, w = frame.shape[:2]
                m, s = divmod(int(time.time()-self.recording_start), 60)
                cv2.putText(frame, f"⏺ REC  {m:02d}:{s:02d}", (10, h-12), cv2.FONT_HERSHEY_DUPLEX, 0.65, (0,0,0),     3)
                cv2.putText(frame, f"⏺ REC  {m:02d}:{s:02d}", (10, h-12), cv2.FONT_HERSHEY_DUPLEX, 0.65, (60,60,245), 2)

            cv2.putText(frame, f"FPS:{self.fps_display}", (10, 46), cv2.FONT_HERSHEY_DUPLEX, 0.5, (0,0,0),       2)
            cv2.putText(frame, f"FPS:{self.fps_display}", (10, 46), cv2.FONT_HERSHEY_DUPLEX, 0.5, (100,255,100), 1)

            cw = self.canvas.winfo_width()
            ch = self.canvas.winfo_height()
            if cw > 1 and ch > 1:
                ih, iw = frame.shape[:2]
                scale = min(cw/iw, ch/ih)
                nw, nh = int(iw*scale), int(ih*scale)
                resized = cv2.resize(frame, (nw, nh))
                img = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)))
                self.canvas.delete("frame")
                self.canvas.create_image((cw-nw)//2, (ch-nh)//2, anchor="nw", image=img, tags="frame")
                self.canvas._img = img

            self.fps_label.config(text=f"FPS: {self.fps_display}", fg=SUCCESS)

        self.root.after(30, self._render_loop)

    # ══════════════════════════════════════════════════════════════════════════
    #  SNAPSHOT & RECORDING
    # ══════════════════════════════════════════════════════════════════════════
    def _capture_snapshot(self):
        with self.frame_lock:
            if self.enable_ai.get() and self.annotated_frame is not None:
                frame = self.annotated_frame.copy()
            else:
                frame = self.current_frame.copy() if self.current_frame is not None else None
        if frame is None:
            messagebox.showwarning("No Feed", "No active feed to capture.")
            return
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        path = os.path.join(SAVE_DIR, "snapshots", f"snap_{ts}.jpg")
        cv2.imwrite(path, frame)
        self._flash_status(f"📷 SAVED: snap_{ts}.jpg", ACCENT2)

    def _toggle_record(self):
        if not self.is_recording: self._start_recording()
        else:                     self._stop_recording()

    def _start_recording(self):
        with self.frame_lock:
            frame = self.current_frame
        if frame is None:
            messagebox.showwarning("No Feed", "No active feed to record.")
            return
        h, w = frame.shape[:2]
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(SAVE_DIR, "recordings", f"rec_{ts}.avi")
        self.video_writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"XVID"), 20.0, (w, h))
        self.is_recording    = True
        self.recording_start = time.time()
        self.rec_btn.config(text="⏹  STOP REC", fg=WARNING)
        self.rec_label.config(text="● REC")
        self._blink_rec()

    def _stop_recording(self):
        self.is_recording = False
        if self.video_writer:
            self.video_writer.release()
            self.video_writer = None
        self.rec_btn.config(text="⏺  RECORD", fg=DANGER)
        self.rec_label.config(text="")
        self._flash_status("⏹ RECORDING SAVED", SUCCESS)

    def _blink_rec(self):
        if not self.is_recording:
            return
        cur = self.rec_label.cget("fg")
        self.rec_label.config(fg=DANGER if cur == BG_PANEL else BG_PANEL)
        self.root.after(500, self._blink_rec)

    # ══════════════════════════════════════════════════════════════════════════
    #  CAMERA PROFILES
    # ══════════════════════════════════════════════════════════════════════════
    def _save_profile(self):
        name = self.profile_name.get().strip()
        if not name:
            messagebox.showwarning("Name Required", "Enter a profile name.")
            return
        p = {"name": name, "type": self.cam_type.get(),
             "webcam_index": self.webcam_index.get(),
             "ip_label": self.ip_label.get(),
             "ip_addr":  self.ip_addr.get(),
             "ip_port":  self.ip_port.get(),
             "ip_user":  self.ip_user.get(),
             "ip_pass":  self.ip_pass.get(),
             "ip_path":  self.ip_path.get(),
             "ip_proto": self.ip_proto.get(),
             "ip_custom":self.ip_custom.get()}
        self.profiles = [x for x in self.profiles if x["name"] != name]
        self.profiles.append(p)
        _save_json(CONFIG_FILE, self.profiles)
        self._refresh_profile_list()
        self._flash_status(f"PROFILE SAVED: {name}", SUCCESS)

    def _refresh_profile_list(self):
        self.profile_list.delete(0, "end")
        for p in self.profiles:
            self.profile_list.insert("end", p["name"])

    def _load_selected_profile(self):
        sel = self.profile_list.curselection()
        if not sel:
            messagebox.showinfo("Select Profile", "Click a profile first.")
            return
        p = self.profiles[sel[0]]
        self._set_type(p.get("type", "webcam"))
        self.webcam_index.set(p.get("webcam_index", "0"))
        self.ip_label.set(p.get("ip_label", ""))
        self.ip_addr.set(p.get("ip_addr", ""))
        self.ip_port.set(p.get("ip_port", "554"))
        self.ip_user.set(p.get("ip_user", ""))
        self.ip_pass.set(p.get("ip_pass", ""))
        self.ip_path.set(p.get("ip_path", "/stream1"))
        self.ip_proto.set(p.get("ip_proto", "rtsp"))
        self.ip_custom.set(p.get("ip_custom", ""))
        self.profile_name.set(p["name"])
        self._flash_status(f"LOADED: {p['name']}", ACCENT2)

    def _delete_profile(self):
        sel = self.profile_list.curselection()
        if not sel:
            return
        name = self.profiles[sel[0]]["name"]
        if messagebox.askyesno("Delete?", f"Delete profile '{name}'?"):
            self.profiles.pop(sel[0])
            _save_json(CONFIG_FILE, self.profiles)
            self._refresh_profile_list()

    # ══════════════════════════════════════════════════════════════════════════
    #  IMAGE CONTROL CALLBACKS
    # ══════════════════════════════════════════════════════════════════════════
    def _on_brightness(self, v): self.brightness  = float(v)
    def _on_contrast(self, v):   self.contrast    = float(v)
    def _on_zoom(self, v):       self.zoom_level  = float(v)
    def _toggle_grid(self):      self.show_grid   = self.var_grid.get()
    def _toggle_ts(self):        self.show_timestamp = self.var_ts.get()
    def _toggle_fh(self):        self.flip_h      = self.var_fh.get()
    def _toggle_fv(self):        self.flip_v      = self.var_fv.get()

    # ══════════════════════════════════════════════════════════════════════════
    #  MISC
    # ══════════════════════════════════════════════════════════════════════════
    def _open_save_dir(self):
        if os.name == "nt":
            os.startfile(SAVE_DIR)
        else:
            os.system(f"xdg-open '{SAVE_DIR}'")

    def _on_mouse_move(self, e):
        self.coord_label.config(text=f"X:{e.x:4d} Y:{e.y:4d}")

    def _update_status(self, text, color):
        self.status_label.config(text=text, fg=color)
        self.status_dot.config(fg=color)

    def _flash_status(self, text, color):
        self._update_status(text, color)
        self.root.after(3500, lambda: self._update_status(
            "LIVE" if self.is_running else "IDLE",
            SUCCESS if self.is_running else TEXT_SEC))

    def _tick_clock(self):
        self.clock_label.config(text=datetime.now().strftime("%H:%M:%S"))
        self.root.after(1000, self._tick_clock)

    def on_close(self):
        self._disconnect()
        if self.step_video_cap is not None:
            self.step_video_cap.release()
            self.step_video_cap = None
        self.root.destroy()

# ─── Entry Point ──────────────────────────────────────────────────────────────
if __name__ == "__main__":
    missing = []
    try:    import cv2
    except: missing.append("opencv-python")
    try:    from PIL import Image
    except: missing.append("Pillow")
    if missing:
        print("Install missing packages:")
        print(f"  pip install {' '.join(missing)}")
        exit(1)

    root = tk.Tk()
    app  = CameraViewerApp(root)
    root.protocol("WM_DELETE_WINDOW", app.on_close)
    root.mainloop()
