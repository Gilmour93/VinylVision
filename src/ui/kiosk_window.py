"""
KioskVinylVisionWindow: Dual-View interface for VinylVision (Now Playing & Calibration).
Designed for dedicated screens, Raspberry Pi displays, and clean Hi-Fi setups.
Fully integrated with centralized theme engine (ui.theme).
"""

import tkinter as tk
from tkinter import ttk
import threading
import queue
import time
import os
import cv2
import numpy as np
from typing import Optional, Dict, Any, Callable
from loguru import logger
from PIL import Image, ImageTk, ImageDraw, ImageFilter

try:
    from .widgets import AudioSpectrumVisualizer, LyricsDisplay, ModernSlider, RoundedCard
    from ..core.album_pipeline import AlbumDataPipeline
    from ..core.audio_engine import AudioEngine
    from ..core.perspective_detector import PerspectiveDetector
    from ..utils.config import load_config
    from ..utils.paths import CALIBRATION_FILE, COVERS_DIR, PROJECT_ROOT
    from ..ui.screensaver import ScreensaverOverlay
    from ..ui.theme import Colors, Fonts
except ImportError:
    import sys
    from pathlib import Path
    current_dir = Path(__file__).parent
    sys.path.insert(0, str(current_dir.parent))
    
    from ui.widgets import AudioSpectrumVisualizer, LyricsDisplay, ModernSlider, RoundedCard
    from ui.screensaver import ScreensaverOverlay
    from ui.theme import Colors, Fonts
    from core.album_pipeline import AlbumDataPipeline
    from core.perspective_detector import PerspectiveDetector
    from utils.config import load_config
    from utils.paths import CALIBRATION_FILE, COVERS_DIR, PROJECT_ROOT
    from core.audio_engine import AudioEngine


# Cosine similarity threshold (0-1) above which a cover is considered recognized.
# Different albums in the current database top out at ~0.56; a real match is ~0.85+.
DEFAULT_CONFIDENCE_THRESHOLD = 0.70


class KioskVinylVisionWindow:
    """Hi-Fi Dual-View Dashboard: Now Playing (Kiosk) and Settings & Calibration."""
    
    def __init__(self, config_path: Optional[str] = None):
        # 1. Load Configuration (full dictionary including credentials for runtime use)
        self.config_manager = load_config(config_path) if config_path else load_config()
        self.config: Dict[str, Any] = self.config_manager.to_runtime_dict()

        # 2. Initialize Core Modules
        self.perspective_detector = PerspectiveDetector()

        discogs_cfg = self.config.get('discogs', {})
        discogs_key = discogs_cfg.get('consumer_key', '')
        discogs_secret = discogs_cfg.get('consumer_secret', '')

        self.pipeline = AlbumDataPipeline(discogs_key=discogs_key, discogs_secret=discogs_secret)
        self.pipeline_ready = bool(self.pipeline.initialize())
        if not self.pipeline_ready:
            logger.error("Pipeline not initialized: cover recognition will NOT work. "
                         "Check Discogs credentials, database, and model in the logs above.")

        # Single feature extractor shared with the pipeline (avoids loading the model twice)
        self.feature_extractor = self.pipeline.feature_extractor

        audio_cfg = self.config.get('audio', {})
        self.audio_engine = AudioEngine(
            silence_rms_threshold=float(audio_cfg.get('silence_rms_threshold', 0.015)),
            silence_timeout_sec=float(audio_cfg.get('silence_timeout_sec', 5.0)),
        )

        # 3. Main Tkinter Window
        self.root = tk.Tk()
        self.root.title("VinylVision - Now Playing")
        self.root.geometry("1024x576")
        self.root.configure(bg=Colors.BG_ROOT)
        self.root.resizable(False, False)

        # 4. State Variables
        self.running = False
        self.is_capturing = False
        self.is_calibrating = False
        self.is_syncing = False
        self.active_corner_idx: Optional[int] = None
        self.current_view = "now_playing"
        self.last_audio_scan_time = 0.0
        
        self.result_queue = queue.Queue(maxsize=5)
        self.latest_frame: Optional[np.ndarray] = None
        self.latest_warped_rgb: Optional[np.ndarray] = None
        self.calibrated_corners: Optional[np.ndarray] = None
        self.last_matched_id: Optional[int] = None
        self.playback_start_time = 0.0
        
        # Image references to prevent Tkinter garbage collection
        self._cover_img_ref: Optional[ImageTk.PhotoImage] = None
        self._cam_tk: Optional[ImageTk.PhotoImage] = None
        self._warp_preview_tk: Optional[ImageTk.PhotoImage] = None
        
        # 16:9 Display Aspect Ratio Dimensions
        self.cam_disp_w = 480
        self.cam_disp_h = 270

        # Tkinter Variables
        self.confidence_threshold = tk.DoubleVar(value=DEFAULT_CONFIDENCE_THRESHOLD)
        # Plain copy of the threshold readable from background threads (tk.Variable
        # instances are not thread-safe and are only touched from the UI thread).
        self._threshold_value: float = DEFAULT_CONFIDENCE_THRESHOLD
        self.silence_threshold = tk.DoubleVar(value=self.audio_engine.silence_rms_threshold)
        self.last_likelihood = 0.0

        # Queue to execute actions requested by background threads on the UI thread
        self._ui_queue: "queue.Queue[Callable[[], None]]" = queue.Queue()

        self._load_saved_calibration()

        # Keyboard Bindings (if the screensaver is active, the key only wakes it up)
        self.root.bind("<c>", lambda e: self._handle_hotkey(self.toggle_view))
        self.root.bind("<C>", lambda e: self._handle_hotkey(self.toggle_view))
        self.root.bind("<Escape>", lambda e: self._handle_hotkey(self.show_now_playing_view))

        self._init_styles()
        self._create_containers()
        self._build_now_playing_view()
        self._build_settings_view()

        self.show_now_playing_view()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)

        # Screensaver & Standby State
        screensaver_cfg = self.config.get("screensaver", {})

        self.screensaver_enabled = bool(screensaver_cfg.get("enabled", True))
        self.idle_timeout_sec = float(screensaver_cfg.get("idle_timeout_sec", 120))
        self.is_standby_active = False
        self.last_user_interaction = time.time()

        self.screensaver = ScreensaverOverlay(
            root=self.root,
            config=self.config,
            pipeline=self.pipeline,
            on_dismiss=self._on_screensaver_wake
        )

        # Track clicks and key presses to update the idle timestamp
        self.root.bind("<Button-1>", self._record_user_interaction, add="+")
        self.root.bind("<Key>", self._on_any_key, add="+")

    def _init_styles(self):
        self.style = ttk.Style()
        self.style.theme_use('clam')
        
        # Frames
        self.style.configure("Dark.TFrame", background=Colors.BG_ROOT)
        self.style.configure("Card.TFrame", background=Colors.BG_CARD, relief="flat")
        
        # Labels
        self.style.configure("Header.TLabel", font=Fonts.HERO_TITLE, foreground=Colors.TEXT_PRIMARY, background=Colors.BG_CARD)
        self.style.configure("Subheader.TLabel", font=Fonts.SETTINGS_TITLE, foreground=Colors.ACCENT_PRIMARY, background=Colors.BG_CARD)
        self.style.configure("Detail.TLabel", font=Fonts.SETTINGS_LABEL, foreground=Colors.TEXT_MUTED, background=Colors.BG_CARD)
        
        # 1. Gear / Back Button (Header)
        self.style.configure(
            "Gear.TButton", 
            font=Fonts.SETTINGS_LABEL, 
            foreground=Colors.TEXT_SECONDARY, 
            background=Colors.BG_CARD_ALT, 
            borderwidth=1,
            focuscolor="none",
            padding=(10, 4)
        )
        self.style.map("Gear.TButton", 
            background=[('active', Colors.BORDER_FOCUS)],
            foreground=[('active', Colors.TEXT_PRIMARY)]
        )

        # 2. Primary Button (Hi-Fi Cyan)
        self.style.configure(
            "Primary.TButton", 
            font=Fonts.SETTINGS_LABEL, 
            foreground=Colors.TEXT_PRIMARY, 
            background=Colors.ACCENT_PRIMARY, 
            borderwidth=0, 
            focuscolor="none",
            padding=(12, 6)
        )
        self.style.map("Primary.TButton", 
            background=[('active', '#0090C0'), ('disabled', Colors.BORDER_SUBTLE)],
            foreground=[('disabled', Colors.TEXT_DIM)]
        )

        # 3. Secondary Button (Dark Card for Reset, Edit Corners, etc.)
        self.style.configure(
            "Secondary.TButton",
            font=Fonts.SETTINGS_LABEL,
            foreground=Colors.TEXT_SECONDARY,
            background=Colors.BG_CARD_ALT,
            borderwidth=1,
            focuscolor="none",
            padding=(10, 5)
        )
        self.style.map("Secondary.TButton",
            background=[('active', Colors.BORDER_FOCUS), ('disabled', Colors.BG_DARK_BOX)],
            foreground=[('active', Colors.TEXT_PRIMARY), ('disabled', Colors.TEXT_DIM)]
        )

        # 4. Start Button (Emerald Green)
        self.style.configure(
            "Success.TButton",
            font=Fonts.SETTINGS_LABEL,
            foreground="#FFFFFF",
            background="#008844",
            borderwidth=0,
            focuscolor="none",
            padding=(10, 5)
        )
        self.style.map("Success.TButton",
            background=[('active', '#00A855'), ('disabled', Colors.BG_CARD_ALT)],
            foreground=[('disabled', Colors.TEXT_DIM)]
        )

        # 5. Stop Button (Coral Red)
        self.style.configure(
            "Danger.TButton",
            font=Fonts.SETTINGS_LABEL,
            foreground="#FFFFFF",
            background="#A02028",
            borderwidth=0,
            focuscolor="none",
            padding=(10, 5)
        )
        self.style.map("Danger.TButton",
            background=[('active', Colors.ACCENT_DANGER), ('disabled', Colors.BG_CARD_ALT)],
            foreground=[('disabled', Colors.TEXT_DIM)]
        )

        # 6. Flat Dark Progressbar (Likelihood meter)
        self.style.configure(
            "HiFi.Horizontal.TProgressbar",
            troughcolor=Colors.BORDER_FOCUS,
            background=Colors.ACCENT_SUCCESS,
            bordercolor=Colors.BG_CARD,
            lightcolor=Colors.ACCENT_SUCCESS,
            darkcolor=Colors.ACCENT_SUCCESS,
            borderwidth=0,
            thickness=6
        )

    def _create_containers(self):
        self.now_playing_frame = ttk.Frame(self.root, style="Dark.TFrame")
        self.settings_frame = ttk.Frame(self.root, style="Dark.TFrame")

    # ==========================================
    # 1. VIEW: NOW PLAYING (DASHBOARD)
    # ==========================================
    def _build_now_playing_view(self):
        # Top Bar
        top_bar = ttk.Frame(self.now_playing_frame, style="Dark.TFrame")
        top_bar.pack(fill=tk.X, padx=20, pady=(15, 8))
        
        logo_label = ttk.Label(top_bar, text="VINYLVISION", font=Fonts.LOGO, foreground=Colors.ACCENT_SUCCESS, background=Colors.BG_ROOT)
        logo_label.pack(side=tk.LEFT)
        
        gear_btn = ttk.Button(top_bar, text="⚙ Settings (C)", style="Gear.TButton", command=self.show_settings_view)
        gear_btn.pack(side=tk.RIGHT)

        main_content = ttk.Frame(self.now_playing_frame, style="Dark.TFrame")
        main_content.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 20))
        
        # 38% (Column 0: Vinyl) and 62% (Column 1: Lyrics & Player) split
        main_content.columnconfigure(0, weight=38)
        main_content.columnconfigure(1, weight=62)
        main_content.rowconfigure(0, weight=1)

        # ====================================================
        # FRAME 1: VINYL DETAILS, PRESSING & DISCOGS MARKETPLACE
        # ====================================================
        vinyl_card_shell = RoundedCard(
            main_content,
            radius=16,
            bg_color=Colors.BG_CARD,
            border_color=Colors.BORDER_SUBTLE,
            parent_bg=Colors.BG_ROOT,
            padding=(14, 14),
        )
        vinyl_card_shell.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        vinyl_card = vinyl_card_shell.content

        # Album Cover (rounded with soft drop shadow)
        self.cover_canvas = tk.Canvas(vinyl_card, bg=Colors.BG_CARD, width=212, height=212, highlightthickness=0, bd=0)
        self.cover_canvas.pack(pady=(0, 6))
        self._set_default_cover_image()

        # Main Information (Title, Artist, Metadata)
        self.album_title_label = ttk.Label(vinyl_card, text="Waiting for vinyl...", font=Fonts.ALBUM_TITLE, foreground=Colors.TEXT_PRIMARY, background=Colors.BG_CARD, wraplength=330)
        self.album_title_label.pack(anchor="w", pady=(0, 1))

        self.album_artist_label = ttk.Label(
            vinyl_card, 
            text="", 
            font=Fonts.ALBUM_ARTIST, 
            foreground=Colors.ACCENT_PRIMARY, 
            background=Colors.BG_CARD, 
            wraplength=330
        )
        self.album_artist_label.pack(anchor="w", pady=(0, 2))

        self.album_meta_label = ttk.Label(vinyl_card, text="Year: -- | Label: -- | Genre: --", font=Fonts.ALBUM_META, foreground=Colors.TEXT_MUTED, background=Colors.BG_CARD, wraplength=330)
        self.album_meta_label.pack(anchor="w", pady=(0, 6))

        # Pressing & Format Details Box (rounded inner card)
        pressing_shell = RoundedCard(
            vinyl_card,
            radius=10,
            bg_color=Colors.BG_CARD_ALT,
            border_color=Colors.BORDER_SUBTLE,
            parent_bg=Colors.BG_CARD,
            padding=(10, 7),
            auto_height=True,
            highlight_top=False,
        )
        pressing_shell.pack(fill=tk.X, pady=(0, 6))
        pressing_box = pressing_shell.content

        tk.Label(pressing_box, text="PRESSING & FORMAT", font=Fonts.SECTION_HEADER, fg=Colors.TEXT_CAPTION, bg=Colors.BG_CARD_ALT).pack(anchor="w", pady=(0, 2))
        self.format_label = tk.Label(pressing_box, text="Format: Vinyl, LP, Album", font=Fonts.DETAIL_LABEL, fg=Colors.TEXT_SECONDARY, bg=Colors.BG_CARD_ALT, anchor="w")
        self.format_label.pack(fill=tk.X)
        self.catno_label = tk.Label(pressing_box, text="Cat#: -- | Country: --", font=Fonts.DETAIL_LABEL, fg=Colors.TEXT_MUTED, bg=Colors.BG_CARD_ALT, anchor="w")
        self.catno_label.pack(fill=tk.X)

        # Discogs Marketplace & Community Box (Anchored at bottom, rounded inner card)
        discogs_shell = RoundedCard(
            vinyl_card,
            radius=10,
            bg_color=Colors.BG_DARK_BOX,
            border_color=Colors.BORDER_FOCUS,
            parent_bg=Colors.BG_CARD,
            padding=(10, 7),
            auto_height=True,
            highlight_top=False,
        )
        discogs_shell.pack(fill=tk.X, side=tk.BOTTOM)
        discogs_box = discogs_shell.content

        # Row 1: Marketplace Header & Copies for Sale
        header_mkt = tk.Frame(discogs_box, bg=Colors.BG_DARK_BOX)
        header_mkt.pack(fill=tk.X, pady=(0, 2))
        tk.Label(header_mkt, text="DISCOGS MARKETPLACE", font=Fonts.SECTION_HEADER, fg=Colors.ACCENT_DISCOGS, bg=Colors.BG_DARK_BOX).pack(side=tk.LEFT)
        self.discogs_for_sale_label = tk.Label(header_mkt, text="For sale: --", font=Fonts.DETAIL_LABEL, fg=Colors.TEXT_MUTED, bg=Colors.BG_DARK_BOX)
        self.discogs_for_sale_label.pack(side=tk.RIGHT)

        # Row 2: Community Rating & Collector Stats (Have / Want)
        community_row = tk.Frame(discogs_box, bg=Colors.BG_DARK_BOX)
        community_row.pack(fill=tk.X, pady=(0, 4))
        self.rating_label = tk.Label(community_row, text="★ --/5.0", font=Fonts.DETAIL_VALUE, fg=Colors.ACCENT_WARNING, bg=Colors.BG_DARK_BOX)
        self.rating_label.pack(side=tk.LEFT)
        self.have_want_label = tk.Label(community_row, text="Have: -- • Want: --", font=Fonts.DETAIL_LABEL, fg=Colors.TEXT_MUTED, bg=Colors.BG_DARK_BOX)
        self.have_want_label.pack(side=tk.RIGHT)

        # Subtle visual divider
        tk.Frame(discogs_box, bg=Colors.BORDER_SUBTLE, height=1).pack(fill=tk.X, pady=(1, 4))

        # Row 3: Price Tiers (Min / Med / Max)
        stats_row = tk.Frame(discogs_box, bg=Colors.BG_DARK_BOX)
        stats_row.pack(fill=tk.X)

        self.price_low_label = tk.Label(stats_row, text="Min: --", font=Fonts.PRICE_TAG, fg=Colors.TEXT_MUTED, bg=Colors.BG_DARK_BOX)
        self.price_low_label.pack(side=tk.LEFT, expand=True)

        self.price_med_label = tk.Label(stats_row, text="Med: --", font=Fonts.PRICE_TAG, fg=Colors.TEXT_MUTED, bg=Colors.BG_DARK_BOX)
        self.price_med_label.pack(side=tk.LEFT, expand=True)

        self.price_high_label = tk.Label(stats_row, text="Max: --", font=Fonts.PRICE_TAG, fg=Colors.TEXT_MUTED, bg=Colors.BG_DARK_BOX)
        self.price_high_label.pack(side=tk.LEFT, expand=True)

        # ====================================================
        # FRAME 2: LYRICS & AUDIO SPECTRUM (62%)
        # ====================================================
        lyrics_card_shell = RoundedCard(
            main_content,
            radius=16,
            bg_color=Colors.BG_CARD,
            border_color=Colors.BORDER_SUBTLE,
            parent_bg=Colors.BG_ROOT,
            padding=(16, 14),
        )
        lyrics_card_shell.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        lyrics_card = lyrics_card_shell.content

        self.lyrics_display = LyricsDisplay(lyrics_card)
        self.lyrics_display.pack(fill=tk.BOTH, expand=True, pady=(0, 8))

        self.audio_visualizer = AudioSpectrumVisualizer(lyrics_card, width=540, height=46)
        self.audio_visualizer.pack(fill=tk.X, side=tk.BOTTOM)

    @staticmethod
    def _make_rounded_cover(img: Image.Image, size: int = 196, radius: int = 14) -> ImageTk.PhotoImage:
        """Render album cover with smooth anti-aliased rounded corners and a subtle drop shadow."""
        canvas_size = 212
        bg_hex = Colors.BG_CARD.lstrip("#")
        bg_rgb = (int(bg_hex[0:2], 16), int(bg_hex[2:4], 16), int(bg_hex[4:6], 16))
        base = Image.new("RGBA", (canvas_size, canvas_size), (*bg_rgb, 255))

        offset = (canvas_size - size) // 2

        # Soft blurred drop shadow
        shadow = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
        s_draw = ImageDraw.Draw(shadow)
        s_draw.rounded_rectangle(
            [offset, offset + 4, offset + size, offset + size + 4],
            radius=radius,
            fill=(0, 0, 0, 145),
        )
        shadow = shadow.filter(ImageFilter.GaussianBlur(radius=6))
        base = Image.alpha_composite(base, shadow)

        # Anti-aliased rounded mask (4x supersampled)
        cover = img.convert("RGBA").resize((size, size), Image.Resampling.LANCZOS)
        mask_hi = Image.new("L", (size * 4, size * 4), 0)
        ImageDraw.Draw(mask_hi).rounded_rectangle(
            [0, 0, size * 4 - 1, size * 4 - 1],
            radius=radius * 4,
            fill=255,
        )
        mask = mask_hi.resize((size, size), Image.Resampling.LANCZOS)
        base.paste(cover, (offset, offset), mask)

        # Subtle glossy rim border
        rim = Image.new("RGBA", (canvas_size, canvas_size), (0, 0, 0, 0))
        ImageDraw.Draw(rim).rounded_rectangle(
            [offset, offset, offset + size - 1, offset + size - 1],
            radius=radius,
            outline=(255, 255, 255, 36),
            width=1,
        )
        base = Image.alpha_composite(base, rim)
        return ImageTk.PhotoImage(base.convert("RGB"))

    def _set_default_cover_image(self):
        self.cover_canvas.delete("all")
        canvas_size = 212
        bg_hex = Colors.BG_CARD.lstrip("#")
        bg_rgb = (int(bg_hex[0:2], 16), int(bg_hex[2:4], 16), int(bg_hex[4:6], 16))
        empty_hex = Colors.BG_CANVAS_EMPTY.lstrip("#")
        empty_rgb = (int(empty_hex[0:2], 16), int(empty_hex[2:4], 16), int(empty_hex[4:6], 16))
        b_hex = Colors.BORDER_FOCUS.lstrip("#")
        b_rgb = (int(b_hex[0:2], 16), int(b_hex[2:4], 16), int(b_hex[4:6], 16))

        scale = 2
        s = canvas_size * scale
        img = Image.new("RGB", (s, s), bg_rgb)
        draw = ImageDraw.Draw(img)
        pad = 8 * scale
        draw.rounded_rectangle(
            [pad, pad, s - pad, s - pad],
            radius=14 * scale,
            fill=empty_rgb,
            outline=b_rgb,
            width=scale,
        )
        self._cover_img_ref = ImageTk.PhotoImage(img.resize((canvas_size, canvas_size), Image.Resampling.LANCZOS))
        self.cover_canvas.create_image(0, 0, anchor=tk.NW, image=self._cover_img_ref)
        self.cover_canvas.create_text(106, 92, text="💿", font=(Fonts.FAMILY_MAIN, 36), fill=Colors.BORDER_FOCUS)
        self.cover_canvas.create_text(106, 138, text="No vinyl detected", font=Fonts.SETTINGS_DETAIL, fill=Colors.TEXT_DIM)

    # ==========================================
    # 2. VIEW: SETTINGS & CALIBRATION
    # ==========================================
    def _build_settings_view(self):
        top_bar = ttk.Frame(self.settings_frame, style="Dark.TFrame")
        top_bar.pack(fill=tk.X, padx=20, pady=(15, 8))

        title = ttk.Label(top_bar, text="Camera Calibration & Settings", font=Fonts.SETTINGS_TITLE, foreground=Colors.TEXT_PRIMARY, background=Colors.BG_ROOT)
        title.pack(side=tk.LEFT)

        back_btn = ttk.Button(top_bar, text="✔ Back to Now Playing", style="Gear.TButton", command=self.show_now_playing_view)
        back_btn.pack(side=tk.RIGHT)

        content = ttk.Frame(self.settings_frame, style="Dark.TFrame")
        content.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 20))
        content.columnconfigure(0, weight=6)
        content.columnconfigure(1, weight=4)
        content.rowconfigure(0, weight=1)

        # Left Column: Native Camera Canvas (rounded card)
        cam_shell = RoundedCard(
            content,
            radius=16,
            bg_color=Colors.BG_CARD,
            border_color=Colors.BORDER_SUBTLE,
            parent_bg=Colors.BG_ROOT,
            padding=(12, 12),
        )
        cam_shell.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        cam_frame = cam_shell.content

        self.native_cam_canvas = tk.Canvas(
            cam_frame, 
            bg="#000000", 
            width=self.cam_disp_w, 
            height=self.cam_disp_h, 
            highlightthickness=0,
            bd=0
        )
        self.native_cam_canvas.pack(expand=True)
        
        self.native_cam_canvas.bind("<Button-1>", self._on_canvas_press)
        self.native_cam_canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.native_cam_canvas.bind("<ButtonRelease-1>", self._on_canvas_release)

        # Right Column: Controls (rounded card)
        ctrl_shell = RoundedCard(
            content,
            radius=16,
            bg_color=Colors.BG_CARD,
            border_color=Colors.BORDER_SUBTLE,
            parent_bg=Colors.BG_ROOT,
            padding=(12, 10),
        )
        ctrl_shell.grid(row=0, column=1, sticky="nsew", padx=(10, 0))
        ctrl_frame = ctrl_shell.content

        ttk.Label(ctrl_frame, text="Stream Control", font=Fonts.SETTINGS_LABEL, foreground=Colors.TEXT_PRIMARY, background=Colors.BG_CARD).pack(anchor="w", pady=(0, 3))

        btn_row = ttk.Frame(ctrl_frame, style="Card.TFrame")
        btn_row.pack(fill=tk.X, pady=2)
        self.start_btn = ttk.Button(btn_row, text="▶ Start", style="Success.TButton", command=self._start_capture)
        self.start_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))

        self.stop_btn = ttk.Button(btn_row, text="⏹ Stop", style="Danger.TButton", command=self._stop_capture)
        self.stop_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(2, 0))
        self.stop_btn.config(state="disabled")

        self.status_label = ttk.Label(ctrl_frame, text="● In Standby", font=Fonts.SETTINGS_DETAIL, foreground=Colors.ACCENT_DANGER, background=Colors.BG_CARD)
        self.status_label.pack(anchor="w", pady=(2, 4))

        # AI Crop Preview
        ttk.Label(ctrl_frame, text="AI Processed Crop:", font=Fonts.SETTINGS_LABEL, foreground=Colors.TEXT_PRIMARY, background=Colors.BG_CARD).pack(anchor="w", pady=(0, 2))
        
        self.warp_preview_canvas = tk.Canvas(ctrl_frame, bg=Colors.BG_ROOT, width=105, height=105, highlightthickness=1, highlightbackground=Colors.BORDER_FOCUS, bd=0)
        self.warp_preview_canvas.pack(anchor="center", pady=(0, 4))
        self.warp_preview_canvas.create_text(52, 52, text="Waiting...", fill=Colors.TEXT_DIM, font=Fonts.ALBUM_META)

        # Threshold & Likelihood Parameters
        thresh_header = ttk.Frame(ctrl_frame, style="Card.TFrame")
        thresh_header.pack(fill=tk.X, pady=(1, 1))
        ttk.Label(thresh_header, text="Confidence Threshold:", style="Detail.TLabel").pack(side=tk.LEFT)
        self.thresh_val_label = ttk.Label(thresh_header, text=f"{self.confidence_threshold.get():.2f}", font=Fonts.SETTINGS_LABEL, foreground=Colors.ACCENT_PRIMARY, background=Colors.BG_CARD)
        self.thresh_val_label.pack(side=tk.RIGHT)

        self.thresh_scale = ModernSlider(
            ctrl_frame,
            from_=0.10,
            to=0.99,
            variable=self.confidence_threshold,
            command=self._on_threshold_change,
            accent_color=Colors.ACCENT_PRIMARY
        )
        self.thresh_scale.pack(fill=tk.X, pady=(0, 3))

        like_header = ttk.Frame(ctrl_frame, style="Card.TFrame")
        like_header.pack(fill=tk.X, pady=(1, 1))
        ttk.Label(like_header, text="Current Likelihood:", style="Detail.TLabel").pack(side=tk.LEFT)
        self.likelihood_label = ttk.Label(like_header, text="0.0%", font=Fonts.SETTINGS_LABEL, foreground=Colors.TEXT_MUTED, background=Colors.BG_CARD)
        self.likelihood_label.pack(side=tk.RIGHT)

        self.likelihood_bar = ttk.Progressbar(
            ctrl_frame,
            orient=tk.HORIZONTAL,
            mode='determinate',
            maximum=100,
            style="HiFi.Horizontal.TProgressbar"
        )
        self.likelihood_bar.pack(fill=tk.X, pady=(2, 5))

        # Audio Silence Threshold Parameter
        silence_header = ttk.Frame(ctrl_frame, style="Card.TFrame")
        silence_header.pack(fill=tk.X, pady=(1, 1))
        ttk.Label(silence_header, text="Silence Threshold:", style="Detail.TLabel").pack(side=tk.LEFT)
        self.silence_val_label = ttk.Label(
            silence_header,
            text=f"{self.silence_threshold.get():.3f} (RMS 0.000)",
            font=Fonts.SETTINGS_DETAIL,
            foreground=Colors.ACCENT_PRIMARY,
            background=Colors.BG_CARD
        )
        self.silence_val_label.pack(side=tk.RIGHT)

        self.silence_scale = ModernSlider(
            ctrl_frame,
            from_=0.001,
            to=0.100,
            variable=self.silence_threshold,
            command=self._on_silence_threshold_change,
            accent_color=Colors.ACCENT_SUCCESS
        )
        self.silence_scale.pack(fill=tk.X, pady=(0, 5))

        # Corner Calibration Controls
        calib_btn_row = ttk.Frame(ctrl_frame, style="Card.TFrame")
        calib_btn_row.pack(fill=tk.X, pady=2)

        self.calib_toggle_btn = ttk.Button(calib_btn_row, text="🎯 Edit Corners", style="Secondary.TButton", command=self._toggle_calibration_mode)
        self.calib_toggle_btn.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))

        self.btn_autocalibrate = ttk.Button(
            calib_btn_row,
            text="⚡ Auto-Detect",
            style="Secondary.TButton",
            command=self._on_auto_detect_corners
        )
        self.btn_autocalibrate.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=2)

        reset_calib_btn = ttk.Button(calib_btn_row, text="Reset", style="Secondary.TButton", command=self._reset_calibration)
        reset_calib_btn.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(2, 0))

        # Local Database Sync (Discogs Collection)
        tk.Frame(ctrl_frame, bg=Colors.BORDER_SUBTLE, height=1).pack(fill=tk.X, pady=(8, 6))

        self.sync_collection_btn = ttk.Button(
            ctrl_frame,
            text="🔄 Sync Discogs Collection",
            style="Primary.TButton",
            command=self._on_sync_collection
        )
        self.sync_collection_btn.pack(fill=tk.X, pady=(0, 3))

        db_count = self.pipeline.database.get_album_count() if self.pipeline_ready else 0
        initial_sync_text = f"Local DB: {db_count} albums" if self.pipeline_ready else "Local DB: unavailable"
        self.sync_status_label = ttk.Label(
            ctrl_frame,
            text=initial_sync_text,
            font=Fonts.SETTINGS_DETAIL,
            foreground=Colors.TEXT_MUTED,
            background=Colors.BG_CARD
        )
        self.sync_status_label.pack(anchor="w")

    def _on_sync_collection(self):
        """Trigger incremental Discogs collection sync in a background thread."""
        if self.is_syncing:
            return

        if not self.pipeline_ready:
            self.sync_status_label.config(text="Pipeline not initialized", foreground=Colors.ACCENT_DANGER)
            return

        username = str(self.config.get("discogs", {}).get("username", "")).strip()
        if not username:
            logger.warning("[Sync] Discogs username not configured in config/config.py")
            self.sync_status_label.config(
                text="Set DISCOGS_CONFIG['username'] in config.py",
                foreground=Colors.ACCENT_WARNING
            )
            return

        self.is_syncing = True
        self.sync_collection_btn.config(state="disabled", text="⏳ Syncing Collection...")
        self.sync_status_label.config(text=f"Syncing '{username}'...", foreground=Colors.ACCENT_PRIMARY)

        threading.Thread(
            target=self._sync_collection_worker,
            args=(username,),
            daemon=True
        ).start()

    def _sync_collection_worker(self, username: str):
        """Background worker that runs incremental collection sync."""
        try:
            stats = self.pipeline.sync_user_collection(username)
            total = self.pipeline.database.get_album_count()
            self._post_to_ui(lambda: self._on_sync_finished(stats, total))
        except Exception as e:
            logger.error(f"[Sync] Collection sync failed: {e}")
            err_msg = str(e)
            self._post_to_ui(lambda: self._on_sync_finished({}, 0, error=err_msg))

    def _on_sync_finished(self, stats: Dict[str, Any], total: int, error: Optional[str] = None):
        """Update UI once collection sync completes."""
        self.is_syncing = False
        self.sync_collection_btn.config(state="normal", text="🔄 Sync Discogs Collection")

        if error or stats.get("error"):
            msg = error or stats.get("error")
            self.sync_status_label.config(text=f"Sync failed: {msg}", foreground=Colors.ACCENT_DANGER)
            return

        imported = stats.get("imported", 0)
        errors = stats.get("errors", 0)
        if errors:
            self.sync_status_label.config(
                text=f"Synced: +{imported} new, {errors} err ({total} total)",
                foreground=Colors.ACCENT_WARNING
            )
        else:
            self.sync_status_label.config(
                text=f"Synced: +{imported} new ({total} total)",
                foreground=Colors.ACCENT_SUCCESS
            )

    def _on_threshold_change(self, val):
        v = float(val)
        self._threshold_value = v
        self.thresh_val_label.config(text=f"{v:.2f}")

    def _on_silence_threshold_change(self, val):
        v = float(val)
        self.audio_engine.silence_rms_threshold = v
        self._update_silence_label()

    def _update_silence_label(self):
        if hasattr(self, 'silence_val_label'):
            thresh = self.audio_engine.silence_rms_threshold
            rms = self.audio_engine.current_rms
            color = Colors.ACCENT_SUCCESS if self.audio_engine.is_audio_active else Colors.ACCENT_PRIMARY
            self.silence_val_label.config(text=f"{thresh:.3f} (RMS {rms:.3f})", foreground=color)

    # ==========================================
    # CALIBRATION
    # ==========================================
    def _on_auto_detect_corners(self):
        """Detects stand corners from the current frame and updates UI calibration markers."""
        if self.latest_frame is None:
            logger.warning("[⚡ Auto-Calibrate] No camera frame available.")
            return

        disp_frame = cv2.resize(self.latest_frame, (self.cam_disp_w, self.cam_disp_h))
        detected_corners = self.perspective_detector.detect_corners(disp_frame)

        if detected_corners and len(detected_corners) == 4:
            self.calibrated_corners = np.array(detected_corners, dtype=np.float32)
            self._save_calibration()
            logger.info(f"[⚡ Auto-Calibrate] Successfully mapped 4 corners: {detected_corners}")
        else:
            logger.warning("[⚡ Auto-Calibrate] Could not find a clear 4-corner polygon.")

    def _load_saved_calibration(self):
        calib_file = str(CALIBRATION_FILE)
        loaded = False
        if os.path.exists(calib_file):
            try:
                pts = np.load(calib_file)
                if pts.shape == (4, 2):
                    pts = pts.astype(np.float32)
                    pts[:, 0] = np.clip(pts[:, 0], 10.0, self.cam_disp_w - 10.0)
                    pts[:, 1] = np.clip(pts[:, 1], 10.0, self.cam_disp_h - 10.0)
                    self.calibrated_corners = pts
                    logger.info("Loaded validated calibration coordinates from file")
                    loaded = True
            except Exception as e:
                logger.warning(f"Error reading calibration.npy: {e}")

        if not loaded:
            self._reset_calibration()

    def _save_calibration(self):
        if self.calibrated_corners is not None:
            np.save(str(CALIBRATION_FILE), self.calibrated_corners)

    def _reset_calibration(self):
        cx, cy = self.cam_disp_w // 2, self.cam_disp_h // 2
        half_side = 100  # Centered 200px square on 16:9 view
        
        self.calibrated_corners = np.array([
            [cx - half_side, cy - half_side],
            [cx + half_side, cy - half_side],
            [cx + half_side, cy + half_side],
            [cx - half_side, cy + half_side]
        ], dtype=np.float32)
        self._save_calibration()

    def _toggle_calibration_mode(self):
        self.is_calibrating = not self.is_calibrating
        if self.is_calibrating:
            self.calib_toggle_btn.config(text="💾 Save Corners")
        else:
            self.calib_toggle_btn.config(text="🎯 Edit Corners")
            self._save_calibration()

    def _on_canvas_press(self, event):
        if not self.is_calibrating or self.calibrated_corners is None:
            return
        
        click_pt = np.array([event.x, event.y])
        dists = np.linalg.norm(self.calibrated_corners - click_pt, axis=1)
        min_idx = int(np.argmin(dists))
        
        if dists[min_idx] < 35:
            self.active_corner_idx = min_idx

    def _on_canvas_drag(self, event):
        if not self.is_calibrating or self.active_corner_idx is None or self.calibrated_corners is None:
            return
        
        x = max(0, min(self.cam_disp_w - 1, event.x))
        y = max(0, min(self.cam_disp_h - 1, event.y))
        self.calibrated_corners[self.active_corner_idx] = [x, y]

    def _on_canvas_release(self, event):
        self.active_corner_idx = None
        self._save_calibration()

    # ==========================================
    # VIEW SWITCHING
    # ==========================================
    def show_now_playing_view(self):
        self.current_view = "now_playing"
        self.settings_frame.pack_forget()
        self.now_playing_frame.pack(fill=tk.BOTH, expand=True)

    def show_settings_view(self):
        self.current_view = "settings"
        self.now_playing_frame.pack_forget()
        self.settings_frame.pack(fill=tk.BOTH, expand=True)

    def toggle_view(self):
        if self.current_view == "now_playing":
            self.show_settings_view()
        else:
            self.show_now_playing_view()

    # ==========================================
    # BACKGROUND THREADS
    # ==========================================
    def _start_capture(self):
        if self.is_capturing:
            return
            
        self.is_capturing = True
        self.start_btn.config(state="disabled")
        self.stop_btn.config(state="normal")
        if self.pipeline_ready:
            self.status_label.config(text="● Active Recognition", foreground=Colors.ACCENT_SUCCESS)
        else:
            self.status_label.config(text="● Active (cover DB unavailable)", foreground=Colors.ACCENT_WARNING)
        
        logger.info("[▶] Starting Audio Engine and Vision Threads...")
        self.audio_engine.start()
        
        t_cap = threading.Thread(target=self._capture_loop, daemon=True)
        t_rec = threading.Thread(target=self._recognition_loop, daemon=True)
        t_cap.start()
        t_rec.start()

    def _capture_loop(self):
        logger.info("[📷] Initializing Camera...")
        
        cam_idx = 0
        if isinstance(self.config, dict):
            cam_idx = self.config.get('camera', {}).get('device_id', 0)
        
        cap = cv2.VideoCapture(cam_idx)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)

        logger.info("[📷] Camera Stream active.")

        while self.running and self.is_capturing:
            if self.is_standby_active:
                time.sleep(0.2)
                continue

            ret, f = cap.read()
            if ret and f is not None:
                self.latest_frame = f
            time.sleep(0.03)

        cap.release()
        logger.info("[📷] Camera Stream stopped.")

    @staticmethod
    def _order_points(pts: np.ndarray) -> np.ndarray:
        """Order 4 points: Top-Left, Top-Right, Bottom-Right, Bottom-Left."""
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]

        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    def _recognition_loop(self):
        logger.info("[🧠] AI Inference Thread started.")
        while self.running and self.is_capturing:
            if self.is_standby_active:
                time.sleep(0.3)
                continue

            if self.latest_frame is not None and self.calibrated_corners is not None:
                try:
                    frame = self.latest_frame.copy()
                    frame_h, frame_w = frame.shape[:2]

                    pts = self.calibrated_corners.copy()
                    pts[:, 0] *= (frame_w / float(self.cam_disp_w))
                    pts[:, 1] *= (frame_h / float(self.cam_disp_h))

                    ordered_pts = self._order_points(pts)

                    out_size = 300
                    dst_pts = np.array([
                        [0, 0],
                        [out_size - 1, 0],
                        [out_size - 1, out_size - 1],
                        [0, out_size - 1]
                    ], dtype=np.float32)

                    matrix = cv2.getPerspectiveTransform(ordered_pts, dst_pts)
                    warped_bgr = cv2.warpPerspective(frame, matrix, (out_size, out_size))
                    
                    rgb_crop = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
                    self.latest_warped_rgb = rgb_crop

                    match_found = None
                    best_score = 0.0

                    if self.pipeline_ready:
                        # rgb_crop is already RGB: pass is_bgr=False so R/B channels are not
                        # swapped relative to the embeddings stored in the database.
                        emb = self.feature_extractor.extract_features(rgb_crop, is_bgr=False)
                        if emb is not None:
                            results = self.pipeline.database.search_similar(
                                emb, n_results=1, confidence_threshold=0.0
                            )
                            if results:
                                top = results[0]
                                # 'similarity' is cosine similarity (0-1)
                                best_score = float(top.get('similarity', 0.0))
                                match_found = dict(top.get('metadata') or {})
                                match_found.setdefault('id', top.get('id'))

                    self.last_likelihood = max(0.0, min(1.0, best_score))

                    if match_found and self.last_likelihood >= self._threshold_value:
                        title = match_found.get('title', 'N/A')
                        disc_id = match_found.get('id')
                        if disc_id != self.last_matched_id:
                            logger.info(f"[✔] Valid Match ({self.last_likelihood:.1%}): {title}")
                        else:
                            logger.debug(f"[✔] Valid Match ({self.last_likelihood:.1%}): {title}")
                        if not self.result_queue.full():
                            self.result_queue.put(match_found)

                except Exception as e:
                    logger.error(f"[!] AI Inference Error: {e}")

            time.sleep(0.35)

    def _stop_capture(self):
        self.is_capturing = False
        self.last_user_interaction = time.time()
        
        if hasattr(self, 'start_btn'):
            self.start_btn.config(state="normal")
        if hasattr(self, 'stop_btn'):
            self.stop_btn.config(state="disabled")
        if hasattr(self, 'status_label'):
            self.status_label.config(text="● System in Standby", foreground=Colors.ACCENT_DANGER)
        
        self.audio_engine.stop()
        logger.info("Capture pipeline stopped.")

    # ==========================================
    # UI UPDATE LOOP
    # ==========================================
    def _update_ui(self):
        if not self.running:
            return

        self._drain_ui_queue()
        self._check_idle_standby()

        if self.is_standby_active:
            # Automatically wake from standby when music resumes
            if self.is_capturing and self.audio_engine.running and self.audio_engine.is_audio_active:
                logger.info("🎵 Audio detected: waking up from standby.")
                self.screensaver.wake()
            else:
                if self.running:
                    self.root.after(100, self._update_ui)
                return

        try:
            if self.current_view == "settings":
                # 1. Video Feed
                if self.latest_frame is not None:
                    disp_frame = cv2.resize(self.latest_frame, (self.cam_disp_w, self.cam_disp_h))
                    if self.calibrated_corners is not None:
                        pts_int = self.calibrated_corners.astype(np.int32)
                        poly_color = (0, 255, 100) if self.is_calibrating else (0, 180, 255)
                        cv2.polylines(disp_frame, [pts_int], isClosed=True, color=poly_color, thickness=2)
                        
                        for idx, pt in enumerate(pts_int):
                            c_color = (0, 255, 0) if idx != self.active_corner_idx else (255, 255, 0)
                            cv2.circle(disp_frame, (pt[0], pt[1]), 7, c_color, -1)
                            cv2.circle(disp_frame, (pt[0], pt[1]), 9, (0, 0, 0), 1)
                            cv2.putText(disp_frame, f"P{idx+1}", (pt[0] + 8, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)

                    rgb_disp = cv2.cvtColor(disp_frame, cv2.COLOR_BGR2RGB)
                    pil_disp = Image.fromarray(rgb_disp)
                    self._cam_tk = ImageTk.PhotoImage(image=pil_disp)
                    self.native_cam_canvas.delete("all")
                    self.native_cam_canvas.create_image(0, 0, anchor=tk.NW, image=self._cam_tk)

                # 2. AI Crop Preview
                if self.latest_warped_rgb is not None:
                    try:
                        pil_crop = Image.fromarray(self.latest_warped_rgb)
                        pil_crop = pil_crop.resize((105, 105), Image.Resampling.BILINEAR)
                        self._warp_preview_tk = ImageTk.PhotoImage(image=pil_crop)
                        self.warp_preview_canvas.delete("all")
                        self.warp_preview_canvas.create_image(0, 0, anchor=tk.NW, image=self._warp_preview_tk)
                    except Exception:
                        pass

                # 3. Update Likelihood, Progress Bar & Live Audio RMS
                if hasattr(self, 'likelihood_bar') and hasattr(self, 'likelihood_label'):
                    pct = self.last_likelihood * 100.0
                    self.likelihood_bar['value'] = pct
                    
                    thresh_pct = self.confidence_threshold.get() * 100.0
                    if pct >= thresh_pct and pct > 0.0:
                        self.likelihood_label.config(text=f"{pct:.1f}% (VALID)", foreground=Colors.ACCENT_SUCCESS)
                    else:
                        color = Colors.ACCENT_PRIMARY if pct > 30.0 else Colors.TEXT_MUTED
                        self.likelihood_label.config(text=f"{pct:.1f}%", foreground=color)

                self._update_silence_label()

            # 4. Cover Recognition Results
            try:
                match_result = self.result_queue.get_nowait()
                self._apply_recognized_disc(match_result)
            except queue.Empty:
                pass

            # 5. FFT Audio Spectrum, Lyrics & Progress Bar
            if self.audio_engine.running:
                fft_vals = self.audio_engine.get_fft_spectrum()
                self.audio_visualizer.render_spectrum(fft_vals)

                track_name = self.audio_engine.current_track or ""
                now = time.time()
                start_t = getattr(self.audio_engine, 'playback_start_time', 0.0)
                
                elapsed_sec = max(0.0, now - start_t) if start_t > 0 else 0.0
                total_duration = getattr(self.audio_engine, 'current_duration', 0.0)
                
                if total_duration <= 0.0:
                    lines = getattr(self.audio_engine, 'lyrics_lines', [])
                    if lines:
                        try:
                            last_t = float(lines[-1][0])
                            total_duration = max(last_t + 25.0, elapsed_sec)
                        except Exception:
                            total_duration = 0.0

                if total_duration > 0 and elapsed_sec > total_duration:
                    total_duration = elapsed_sec

                self.lyrics_display.update_progress(elapsed_sec, total_duration)

                try:
                    if hasattr(self.audio_engine, 'get_lyrics_state'):
                        lyrics_texts, active_idx = self.audio_engine.get_lyrics_state()
                        self.lyrics_display.update_lyrics_smooth(track_name, lyrics_texts, active_idx)
                    elif hasattr(self.audio_engine, 'get_7_lyrics_lines'):
                        p3, p2, p1, curr, n1, n2, n3 = self.audio_engine.get_7_lyrics_lines()
                        self.lyrics_display.update_lyrics_7lines(track_name, p3, p2, p1, curr, n1, n2, n3)
                except Exception as e:
                    logger.debug(f"Sync lyrics transient: {e}")

                if now - self.last_audio_scan_time >= 10.0:
                    self.last_audio_scan_time = now
                    self.audio_engine.trigger_background_identify()

        except Exception as e:
            logger.error(f"UI update error: {e}")

        if self.running:
            self.root.after(30, self._update_ui)

    def _apply_recognized_disc(self, match: Dict[str, Any]):
        disc_id = match.get('id') or match.get('discogs_id') or match.get('album_id')
        if disc_id and disc_id == self.last_matched_id:
            return
        self.last_matched_id = disc_id

        title = match.get('title') or match.get('album') or 'Unknown Title'
        artist = match.get('artist') or match.get('artists') or 'Unknown Artist'
        year = match.get('year') or match.get('released') or 'N/A'
        label = match.get('label') or match.get('record_label') or 'N/A'
        genre = match.get('genre') or match.get('genres', 'N/A')
        if isinstance(genre, list):
            genre = ", ".join(str(g) for g in genre[:2])

        catno = match.get('catno') or match.get('catalog_number') or '--'
        country = match.get('country') or '--'
        formats = match.get('formats') or match.get('format') or 'Vinyl, LP, Album'
        if isinstance(formats, list):
            formats = ", ".join(str(f) for f in formats[:2])

        self.album_title_label.config(text=title)
        self.album_artist_label.config(text=artist)
        self.album_meta_label.config(text=f"Year: {year} | Label: {label} | Genre: {genre}")
        self.format_label.config(text=f"Format: {formats}")
        self.catno_label.config(text=f"Cat#: {catno} | Country: {country}")

        self.discogs_for_sale_label.config(text="For sale: Fetching...")
        self.rating_label.config(text="★ --/5.0")
        self.have_want_label.config(text="Have: -- • Want: --")
        self.price_low_label.config(text="Min: --")
        self.price_med_label.config(text="Med: --")
        self.price_high_label.config(text="Max: --")

        if disc_id:
            threading.Thread(target=self._fetch_marketplace_data_async, args=(disc_id,), daemon=True).start()

        cover_candidates = []
        for k in ['local_cover_path', 'cover_image_path', 'cover_path', 'image_path', 'local_image_path', 'cover_file', 'cover']:
            val = match.get(k)
            if val and isinstance(val, str):
                # Relative paths are resolved from the project root, not the current working directory
                cover_candidates.extend([val, str(PROJECT_ROOT / val)])

        if disc_id:
            for ext in ['jpg', 'png', 'jpeg', 'webp']:
                cover_candidates.append(str(COVERS_DIR / f"{disc_id}.{ext}"))

        loaded = False
        for path in cover_candidates:
            if path and os.path.isfile(path):
                try:
                    img = Image.open(path)
                    self._cover_img_ref = self._make_rounded_cover(img)
                    self.cover_canvas.delete("all")
                    self.cover_canvas.create_image(106, 106, anchor=tk.CENTER, image=self._cover_img_ref)
                    loaded = True
                    break
                except Exception:
                    pass

        if not loaded:
            self.cover_canvas.delete("all")
            self.cover_canvas.create_rectangle(5, 5, 205, 205, outline=Colors.ACCENT_PRIMARY, width=2)
            self.cover_canvas.create_text(105, 90, text="💿", font=(Fonts.FAMILY_MAIN, 36), fill=Colors.ACCENT_PRIMARY)
            self.cover_canvas.create_text(105, 135, text=title[:24], font=Fonts.DETAIL_VALUE, fill=Colors.TEXT_PRIMARY)

    def _fetch_marketplace_data_async(self, release_id: Any):
        """
        Queries Discogs API for release metadata and extracts authentic historical sales stats
        (Lowest, Median, Highest) directly from the marketplace page.
        """
        try:
            rel_id_int = int(release_id)
            logger.info(f"[🛒] Fetching authentic Marketplace stats for Release ID: {rel_id_int}")
            
            discogs_cfg = self.config.get('discogs', {}) if isinstance(self.config, dict) else {}
            d_token = discogs_cfg.get('user_token') or discogs_cfg.get('token') or os.getenv('DISCOGS_TOKEN', '')
            d_key = discogs_cfg.get('consumer_key') or discogs_cfg.get('key') or os.getenv('DISCOGS_KEY', '')
            d_secret = discogs_cfg.get('consumer_secret') or discogs_cfg.get('secret') or os.getenv('DISCOGS_SECRET', '')

            import urllib.request
            import json
            import re

            api_headers = {'User-Agent': 'VinylVision/1.0 (+http://vinylvision.app)'}
            if d_token:
                api_headers['Authorization'] = f"Discogs token={d_token}"
            elif d_key and d_secret:
                api_headers['Authorization'] = f"Discogs key={d_key}, secret={d_secret}"

            url_release = f"https://api.discogs.com/releases/{rel_id_int}?curr_abbr=EUR"
            req_rel = urllib.request.Request(url_release, headers=api_headers)
            
            with urllib.request.urlopen(req_rel, timeout=5.0) as resp:
                data = json.loads(resp.read().decode('utf-8'))

            num_sale = data.get('num_for_sale', 0)
            lowest_for_sale = data.get('lowest_price')

            community = data.get('community', {})
            rating = community.get('rating', {}).get('average')
            have_cnt = community.get('have', 0)
            want_cnt = community.get('want', 0)

            country = data.get('country', '--')
            catno = '--'
            labels_list = data.get('labels', [])
            if labels_list and isinstance(labels_list, list):
                catno = labels_list[0].get('catno', '--')

            formats_desc = []
            for fmt in data.get('formats', []):
                f_name = fmt.get('name', '')
                descriptions = fmt.get('descriptions', [])
                if f_name:
                    formats_desc.append(f_name)
                if descriptions:
                    formats_desc.extend(descriptions[:2])
            fmt_str = ", ".join(formats_desc[:3]) if formats_desc else "Vinyl, LP, Album"

            real_min = None
            real_med = None
            real_max = None

            try:
                web_headers = {
                    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36',
                    'Accept-Language': 'it-IT,it;q=0.9,en-US;q=0.8,en;q=0.7',
                    'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8'
                }
                mkt_url = f"https://www.discogs.com/sell/release/{rel_id_int}?ev=rb&currency=EUR"
                req_mkt = urllib.request.Request(mkt_url, headers=web_headers)
                with urllib.request.urlopen(req_mkt, timeout=5.0) as resp_mkt:
                    html = resp_mkt.read().decode('utf-8', errors='ignore')

                    clean_text = re.sub(r'<script.*?</script>', '', html, flags=re.DOTALL | re.IGNORECASE)
                    clean_text = re.sub(r'<style.*?</style>', '', clean_text, flags=re.DOTALL | re.IGNORECASE)
                    text_only = re.sub(r'<[^>]+>', ' ', clean_text)
                    text_only = re.sub(r'\s+', ' ', text_only)

                    med_idx = text_only.find("Median")
                    if med_idx != -1:
                        snippet = text_only[max(0, med_idx - 150): min(len(text_only), med_idx + 180)]
                        prices_found = re.findall(r'([0-9]+[.,][0-9]{2})', snippet)
                        if len(prices_found) >= 3:
                            vals = [float(p.replace(',', '.')) for p in prices_found[-3:]]
                            real_min, real_med, real_max = vals[0], vals[1], vals[2]

                    if real_min is None and lowest_for_sale is not None:
                        real_min = float(lowest_for_sale)

            except Exception as e_parse:
                logger.debug(f"Discogs HTML parsing note: {e_parse}")

            mkt_data = {
                'num_for_sale': num_sale,
                'min_price': real_min,
                'med_price': real_med,
                'max_price': real_max,
                'currency': '€',
                'rating': rating,
                'have': have_cnt,
                'want': want_cnt,
                'country': country,
                'catno': catno,
                'format_str': fmt_str
            }

            self._post_to_ui(lambda: self._update_marketplace_ui(mkt_data))

        except Exception as e:
            logger.warning(f"[!] Error fetching Discogs rates for ID {release_id}: {e}")
            self._post_to_ui(lambda: self.discogs_for_sale_label.config(text="For sale: N/A"))

    def _update_marketplace_ui(self, data: Dict[str, Any]):
        """Formats and displays copies for sale, ratings, pressing details, and price tiers."""
        num = data.get('num_for_sale')
        curr = data.get('currency', '€')
        min_p = data.get('min_price')
        med_p = data.get('med_price')
        max_p = data.get('max_price')
        rating = data.get('rating')
        have = data.get('have', 0)
        want = data.get('want', 0)
        
        if data.get('format_str'):
            self.format_label.config(text=f"Format: {data['format_str']}")
        if data.get('catno') or data.get('country'):
            self.catno_label.config(text=f"Cat#: {data.get('catno', '--')} | Country: {data.get('country', '--')}")

        if num is not None and int(num) > 0:
            self.discogs_for_sale_label.config(text=f"For sale: {num} copies")
        else:
            self.discogs_for_sale_label.config(text="For sale: 0 copies")

        if rating is not None and float(rating) > 0:
            self.rating_label.config(text=f"★ {float(rating):.2f}/5.0")
        else:
            self.rating_label.config(text="★ --/5.0")

        def _fmt_count(n):
            try:
                n_int = int(n)
                return f"{n_int/1000:.1f}k" if n_int >= 1000 else str(n_int)
            except Exception:
                return str(n)

        self.have_want_label.config(text=f"Have: {_fmt_count(have)} • Want: {_fmt_count(want)}")

        if min_p is not None and float(min_p) > 0:
            self.price_low_label.config(text=f"Min: {curr}{float(min_p):.2f}")
        else:
            self.price_low_label.config(text="Min: --")

        if med_p is not None and float(med_p) > 0:
            self.price_med_label.config(text=f"Med: {curr}{float(med_p):.2f}")
        else:
            self.price_med_label.config(text="Med: --")

        if max_p is not None and float(max_p) > 0:
            self.price_high_label.config(text=f"Max: {curr}{float(max_p):.2f}")
        else:
            self.price_high_label.config(text="Max: --")

    # ==========================================
    # Screensaver / Standby Mode
    # ==========================================
    def _record_user_interaction(self, event=None):
        """Records the timestamp of the last manual user touch/click."""
        self.last_user_interaction = time.time()

    def _wake_if_standby(self) -> bool:
        """Dismiss the screensaver if active. Returns True if it was active."""
        if self.screensaver.is_active:
            self.screensaver.wake()
            return True
        return False

    def _on_any_key(self, event=None):
        """Any key press: refresh idle timestamp and wake the screensaver."""
        self._record_user_interaction(event)
        self._wake_if_standby()

    def _handle_hotkey(self, action: Callable[[], None]):
        """Hotkeys (C / Esc): while screensaver is active, only wake it up."""
        self._record_user_interaction()
        if not self._wake_if_standby():
            action()

    def _post_to_ui(self, fn: Callable[[], None]):
        """Enqueue a callback to run on the UI thread (thread-safe)."""
        self._ui_queue.put(fn)

    def _drain_ui_queue(self):
        while True:
            try:
                fn = self._ui_queue.get_nowait()
            except queue.Empty:
                return
            try:
                fn()
            except Exception as e:
                logger.debug(f"UI callback error: {e}")

    def _check_idle_standby(self):
        """
        Activates screensaver after idle timeout when capture is stopped OR when
        audio playback has stopped (silence detected and no active track).
        Never interrupts while music is playing, syncing, or calibrating.
        """
        if not self.screensaver_enabled or self.is_standby_active or self.screensaver.is_active:
            return

        if self.is_syncing or self.is_calibrating:
            self.last_user_interaction = time.time()
            return

        if self.is_capturing:
            if not self.audio_engine.running:
                return
            # Music is active or a track is currently playing: keep resetting idle timer
            if self.audio_engine.is_audio_active or self.audio_engine.current_track is not None:
                self.last_user_interaction = time.time()
                return

        idle_time = time.time() - self.last_user_interaction
        if idle_time >= self.idle_timeout_sec:
            reason = "audio playback stopped" if self.is_capturing else "capture is STOPPED"
            logger.info(f"⏳ Standby triggered: {reason} and idle for {idle_time:.1f}s.")
            self.is_standby_active = True
            self.screensaver.show()

    def _on_screensaver_wake(self):
        """Resumes camera loop when user touches the screen."""
        self.is_standby_active = False
        self.last_user_interaction = time.time()
        logger.info("☀️ Woke up from standby.")

    # ==========================================
    # RUN / CLOSE
    # ==========================================
    def run(self):
        self.running = True
        self._start_capture()
        self._update_ui()
        self.root.mainloop()

    def on_close(self):
        self.running = False
        self._stop_capture()
        self._save_calibration()
        self.root.destroy()