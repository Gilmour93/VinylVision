"""
Custom UI widgets for VinylVision application.

Enhanced widgets for camera display, overlay rendering, audio visualization, and user interaction.
Fully integrated with centralized theme engine (ui.theme).
"""

import tkinter as tk
from tkinter import ttk
import cv2
import numpy as np
from PIL import Image, ImageTk, ImageDraw
from typing import List, Dict, Any, Optional, Tuple
import time
import io
from ui.theme import Colors, Fonts


class CameraDisplay(tk.Label):
    """Enhanced camera display widget with live corner drag-and-drop calibration."""
    
    def __init__(self, parent, width=640, height=480, on_corners_changed=None, **kwargs):
        super().__init__(parent, **kwargs)
        self.target_width = width
        self.target_height = height
        self.display_size = (width, height)
        self.overlay_enabled = True
        self.fps_display = True
        self.last_fps_time = time.time()
        self.fps_counter = 0
        self.current_fps = 0.0
        
        # Live Calibration Handling
        self.calibration_mode = False
        self.corners: List[List[float]] = []  # [x, y] coordinates in original frame space
        self.selected_corner_idx = -1
        self.scale = 1.0
        self.frame_dims = (height, width)  # (h, w)
        self.on_corners_changed = on_corners_changed

        # Mouse event bindings for corner dragging
        self.bind("<Button-1>", self._on_mouse_down)
        self.bind("<B1-Motion>", self._on_mouse_drag)
        self.bind("<ButtonRelease-1>", self._on_mouse_up)
        
        self.configure(
            bg=Colors.BG_ROOT,
            text="Camera Initializing...",
            fg=Colors.TEXT_PRIMARY,
            font=Fonts.SETTINGS_TITLE,
            cursor="arrow"
        )
    
    def set_calibration_mode(self, enabled: bool):
        """Enable or disable interactive calibration mode."""
        self.calibration_mode = enabled
        self.configure(cursor="crosshair" if enabled else "arrow")

    def set_corners(self, corners: Optional[Any]):
        """Set the 4 initial calibration corner coordinates."""
        if corners is not None and len(corners) == 4:
            self.corners = [[float(p[0]), float(p[1])] for p in corners]
        else:
            self.corners = []

    def _on_mouse_down(self, event):
        if not self.calibration_mode or len(self.corners) != 4 or self.scale <= 0:
            return
        
        # Convert UI click coordinates to original camera pixel space
        click_x = event.x / self.scale
        click_y = event.y / self.scale
        
        # Tolerance radius to grab handle (25px on screen)
        hit_radius = 25 / self.scale
        
        self.selected_corner_idx = -1
        for idx, (cx, cy) in enumerate(self.corners):
            if np.hypot(cx - click_x, cy - click_y) <= hit_radius:
                self.selected_corner_idx = idx
                break

    def _on_mouse_drag(self, event):
        if not self.calibration_mode or self.selected_corner_idx == -1 or self.scale <= 0:
            return
            
        orig_h, orig_w = self.frame_dims
        new_x = float(np.clip(event.x / self.scale, 0, orig_w - 1))
        new_y = float(np.clip(event.y / self.scale, 0, orig_h - 1))
        
        self.corners[self.selected_corner_idx] = [new_x, new_y]
        
        if self.on_corners_changed:
            self.on_corners_changed(np.array(self.corners, dtype="float32"))

    def _on_mouse_up(self, event):
        self.selected_corner_idx = -1

    def update_frame(self, frame: np.ndarray, detected_corners: Optional[np.ndarray] = None):
        if frame is None:
            return
            
        try:
            self._update_fps()
            h, w = frame.shape[:2]
            self.frame_dims = (h, w)
            
            self.scale = min(self.target_width / w, self.target_height / h)
            new_w = int(w * self.scale)
            new_h = int(h * self.scale)
            
            # If corner list is empty, initialize default quadrilateral
            if len(self.corners) != 4:
                if detected_corners is not None and len(detected_corners) == 4:
                    self.corners = [[float(p[0]), float(p[1])] for p in detected_corners]
                else:
                    pad_w, pad_h = w * 0.15, h * 0.15
                    self.corners = [
                        [pad_w, pad_h],
                        [w - pad_w, pad_h],
                        [w - pad_w, h - pad_h],
                        [pad_w, h - pad_h]
                    ]
                if self.on_corners_changed:
                    self.on_corners_changed(np.array(self.corners, dtype="float32"))

            display_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(display_frame)
            image = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
            draw = ImageDraw.Draw(image)
            
            if self.overlay_enabled:
                font = Fonts.get_pil_font(Fonts.DETAIL_LABEL)
                scaled_pts = [(int(p[0] * self.scale), int(p[1] * self.scale)) for p in self.corners]
                
                if self.calibration_mode:
                    # In calibration mode: accent polygon and interactive control handles
                    draw.polygon(scaled_pts, outline=Colors.ACCENT_PRIMARY, width=3)
                    labels = ["TL", "TR", "BR", "BL"]
                    handle_colors = [Colors.ACCENT_DANGER, Colors.ACCENT_WARNING, Colors.ACCENT_PRIMARY, Colors.ACCENT_DISCOGS]
                    r = 8
                    for (pt, col, lbl) in zip(scaled_pts, handle_colors, labels):
                        draw.ellipse([pt[0]-r, pt[1]-r, pt[0]+r, pt[1]+r], fill=col, outline=Colors.TEXT_PRIMARY, width=2)
                        draw.text((pt[0] + 12, pt[1] - 8), lbl, fill=Colors.TEXT_PRIMARY, font=font)
                    
                    draw.text((15, 15), "LIVE CALIBRATION - Drag the 4 corner pins to align the stand", fill=Colors.ACCENT_WARNING, font=font)
                else:
                    # Normal mode: subtle accent polygon around calibrated area
                    draw.polygon(scaled_pts, outline=Colors.ACCENT_SUCCESS, width=2)
                    draw.text((scaled_pts[0][0] + 5, max(5, scaled_pts[0][1] - 18)), "VINYL AREA (WARP 1:1)", fill=Colors.ACCENT_SUCCESS, font=font)
                
                if self.fps_display:
                    self._draw_fps(draw, (new_w, new_h))
            
            photo = ImageTk.PhotoImage(image=image)
            self.configure(image=photo, text="")
            self.image = photo
            
        except Exception as e:
            print(f"Error updating camera display: {e}")
    
    def _update_fps(self):
        current_time = time.time()
        self.fps_counter += 1
        if current_time - self.last_fps_time >= 1.0:
            self.current_fps = self.fps_counter / (current_time - self.last_fps_time)
            self.fps_counter = 0
            self.last_fps_time = current_time
    
    def _add_overlays(self, frame: np.ndarray, detections: List[Dict[str, Any]]) -> np.ndarray:
        """Add overlay graphics to frame."""
        image = Image.fromarray(frame)
        draw = ImageDraw.Draw(image)
        
        if detections:
            for detection in detections:
                self._draw_detection_box(draw, detection, image.size)
        
        if self.fps_display:
            self._draw_fps(draw, image.size)
        
        self._draw_crosshair(draw, image.size)
        return np.array(image)
    
    def _draw_detection_box(self, draw: ImageDraw.Draw, detection: Dict[str, Any], image_size: Tuple[int, int]):
        bbox = detection.get('bbox')
        confidence = detection.get('confidence', 0.0)
        
        if not bbox:
            return
        
        x1, y1, x2, y2 = bbox
        scale_x = image_size[0] / detection.get('original_width', image_size[0])
        scale_y = image_size[1] / detection.get('original_height', image_size[1])
        
        x1, x2 = int(x1 * scale_x), int(x2 * scale_x)
        y1, y2 = int(y1 * scale_y), int(y2 * scale_y)
        
        color = Colors.ACCENT_SUCCESS if confidence > 0.8 else (Colors.ACCENT_WARNING if confidence > 0.6 else Colors.ACCENT_DANGER)
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
    
    def _draw_fps(self, draw: ImageDraw.Draw, image_size: Tuple[int, int]):
        fps_text = f"FPS: {self.current_fps:.1f}"
        font = Fonts.get_pil_font(Fonts.DETAIL_LABEL)
        draw.text((image_size[0] - 70, 10), fps_text, fill=Colors.TEXT_PRIMARY, font=font)
    
    def _draw_crosshair(self, draw: ImageDraw.Draw, image_size: Tuple[int, int]):
        center_x = image_size[0] // 2
        center_y = image_size[1] // 2
        size = 20
        draw.line([center_x - size, center_y, center_x + size, center_y], fill=Colors.TEXT_PRIMARY, width=2)
        draw.line([center_x, center_y - size, center_x, center_y + size], fill=Colors.TEXT_PRIMARY, width=2)

    def set_overlay_enabled(self, enabled: bool):
        self.overlay_enabled = enabled
    
    def set_fps_display(self, enabled: bool):
        self.fps_display = enabled


class ConfidenceMeter(ttk.Frame):
    """Animated confidence meter widget displaying current match likelihood and threshold."""
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, style="Card.TFrame", **kwargs)
        self.confidence_var = tk.DoubleVar(value=0.0)
        self.threshold_var = tk.DoubleVar(value=0.6)
        self._setup_ui()
    
    def _setup_ui(self):
        header_frame = tk.Frame(self, bg=Colors.BG_CARD)
        header_frame.pack(fill="x")
        
        tk.Label(header_frame, text="Likelihood:", font=Fonts.SETTINGS_LABEL, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD).pack(side="left")
        self.status_label = tk.Label(header_frame, text="●", font=Fonts.SETTINGS_TITLE, fg=Colors.TEXT_MUTED, bg=Colors.BG_CARD)
        self.status_label.pack(side="right")
        
        self.progress = ttk.Progressbar(
            self, 
            length=200, 
            mode='determinate', 
            variable=self.confidence_var
        )
        self.progress.pack(fill="x", pady=4)
        
        info_frame = tk.Frame(self, bg=Colors.BG_CARD)
        info_frame.pack(fill="x", pady=2)
        
        self.value_label = tk.Label(info_frame, text="Likelihood: 0.0%", font=Fonts.DETAIL_VALUE, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD)
        self.value_label.pack(side="left")
        
        self.threshold_label = tk.Label(info_frame, text="Threshold: 60%", font=Fonts.DETAIL_LABEL, fg=Colors.TEXT_MUTED, bg=Colors.BG_CARD)
        self.threshold_label.pack(side="right")
    
    def update_confidence(self, confidence: float):
        """Updates the current likelihood value."""
        self.confidence_var.set(confidence * 100)
        self.value_label.config(text=f"Likelihood: {confidence:.1%}")
        
        threshold = self.threshold_var.get()
        if confidence >= threshold:
            self.status_label.config(text="●", fg=Colors.ACCENT_SUCCESS)
        elif confidence >= threshold * 0.75:
            self.status_label.config(text="●", fg=Colors.ACCENT_WARNING)
        else:
            self.status_label.config(text="●", fg=Colors.ACCENT_DANGER)
    
    def set_threshold(self, threshold: float):
        self.threshold_var.set(threshold)
        self.threshold_label.config(text=f"Threshold: {threshold:.0%}")


class AlbumCoverDisplay(tk.Label):
    """Album cover image display widget."""
    
    def __init__(self, parent, size=(150, 150), **kwargs):
        super().__init__(parent, **kwargs)
        self.size = size
        self.placeholder_image = None
        self.configure(
            bg=Colors.BG_CANVAS_EMPTY,
            text="No Album",
            fg=Colors.TEXT_MUTED,
            compound="center",
            font=Fonts.DETAIL_LABEL
        )
        self._create_placeholder()
    
    def _create_placeholder(self):
        placeholder = Image.new('RGB', self.size, color=Colors.BG_CANVAS_EMPTY)
        draw = ImageDraw.Draw(placeholder)
        center_x, center_y = self.size[0] // 2, self.size[1] // 2
        radius = min(self.size) // 3
        draw.ellipse([center_x - radius, center_y - radius, center_x + radius, center_y + radius], outline=Colors.BORDER_FOCUS, width=2)
        inner_radius = radius // 6
        draw.ellipse([center_x - inner_radius, center_y - inner_radius, center_x + inner_radius, center_y + inner_radius], outline=Colors.BORDER_FOCUS, width=2)
        self.placeholder_image = ImageTk.PhotoImage(placeholder)
        self.configure(image=self.placeholder_image)
    
    def update_cover(self, image_data: bytes = None, url: str = None):
        try:
            if image_data:
                image = Image.open(io.BytesIO(image_data))
                image = image.resize(self.size, Image.Resampling.LANCZOS)
                photo = ImageTk.PhotoImage(image)
                self.configure(image=photo, text="")
                self.image = photo
            else:
                self.configure(image=self.placeholder_image, text="No Album", fg=Colors.TEXT_MUTED)
        except Exception as e:
            print(f"Error updating album cover: {e}")
            self.configure(image=self.placeholder_image, text="Error Loading", fg=Colors.ACCENT_DANGER)


class StatusIndicator(ttk.Frame):
    """System status indicator with multiple states."""
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, style="Card.TFrame", **kwargs)
        self.states = {
            'disconnected': {'color': Colors.ACCENT_DANGER, 'text': 'Disconnected'},
            'connecting': {'color': Colors.ACCENT_WARNING, 'text': 'Connecting...'},
            'ready': {'color': Colors.ACCENT_SUCCESS, 'text': 'Ready'},
            'processing': {'color': Colors.ACCENT_PRIMARY, 'text': 'Processing'},
            'error': {'color': Colors.ACCENT_DANGER, 'text': 'Error'}
        }
        self.current_state = 'disconnected'
        self._setup_ui()
    
    def _setup_ui(self):
        self.indicator = tk.Label(self, text="●", font=Fonts.LOGO, bg=Colors.BG_CARD)
        self.indicator.pack(side="left", padx=(0, 5))
        self.status_label = tk.Label(self, text="Disconnected", font=Fonts.DETAIL_LABEL, fg=Colors.TEXT_PRIMARY, bg=Colors.BG_CARD)
        self.status_label.pack(side="left")
        self.set_state('disconnected')
    
    def set_state(self, state: str, custom_text: str = None):
        if state not in self.states:
            return
        self.current_state = state
        state_info = self.states[state]
        self.indicator.config(fg=state_info['color'])
        self.status_label.config(text=custom_text or state_info['text'])


class PerformanceMonitor(ttk.LabelFrame):
    """Real-time performance monitoring widget."""
    
    def __init__(self, parent, **kwargs):
        super().__init__(parent, text="Performance", padding="5", **kwargs)
        self.metrics = {
            'fps': 0.0,
            'processing_time': 0.0,
            'memory_usage': 0.0,
            'queue_size': 0
        }
        self._setup_ui()
        self._start_monitoring()
    
    def _setup_ui(self):
        ttk.Label(self, text="FPS:", font=Fonts.DETAIL_LABEL).grid(row=0, column=0, sticky="w")
        self.fps_label = ttk.Label(self, text="0.0", font=Fonts.DETAIL_VALUE)
        self.fps_label.grid(row=0, column=1, sticky="w", padx=(5, 0))
        
        ttk.Label(self, text="Process:", font=Fonts.DETAIL_LABEL).grid(row=1, column=0, sticky="w")
        self.process_label = ttk.Label(self, text="0ms", font=Fonts.DETAIL_VALUE)
        self.process_label.grid(row=1, column=1, sticky="w", padx=(5, 0))
        
        ttk.Label(self, text="Memory:", font=Fonts.DETAIL_LABEL).grid(row=2, column=0, sticky="w")
        self.memory_label = ttk.Label(self, text="0MB", font=Fonts.DETAIL_VALUE)
        self.memory_label.grid(row=2, column=1, sticky="w", padx=(5, 0))
        
        ttk.Label(self, text="Queue:", font=Fonts.DETAIL_LABEL).grid(row=3, column=0, sticky="w")
        self.queue_label = ttk.Label(self, text="0", font=Fonts.DETAIL_VALUE)
        self.queue_label.grid(row=3, column=1, sticky="w", padx=(5, 0))
    
    def _start_monitoring(self):
        self._update_display()
        self.after(1000, self._start_monitoring)
    
    def _update_display(self):
        try:
            import psutil
            process = psutil.Process()
            memory_mb = process.memory_info().rss / 1024 / 1024
            self.metrics['memory_usage'] = memory_mb
        except ImportError:
            pass
        
        self.fps_label.config(text=f"{self.metrics['fps']:.1f}")
        self.process_label.config(text=f"{self.metrics['processing_time']:.0f}ms")
        self.memory_label.config(text=f"{self.metrics['memory_usage']:.0f}MB")
        self.queue_label.config(text=str(self.metrics['queue_size']))
    
    def update_metrics(self, **kwargs):
        self.metrics.update(kwargs)


def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))


def _blend_hex(c1: str, c2: str, t: float) -> str:
    """Linearly interpolate between two #RRGGBB colors (t in [0, 1])."""
    t = max(0.0, min(1.0, t))
    r1, g1, b1 = _hex_to_rgb(c1)
    r2, g2, b2 = _hex_to_rgb(c2)
    r = int(r1 + (r2 - r1) * t)
    g = int(g1 + (g2 - g1) * t)
    b = int(b1 + (b2 - b1) * t)
    return f"#{r:02x}{g:02x}{b:02x}"


class RoundedCard(tk.Canvas):
    """
    Anti-aliased rounded container card rendered via 2x Pillow supersampling.
    Provides subtle border depth and a gentle top specular highlight.
    Pack/grid child widgets inside `card.content`.
    """

    def __init__(
        self,
        parent,
        radius: int = 14,
        bg_color: str = Colors.BG_CARD,
        border_color: str = Colors.BORDER_SUBTLE,
        parent_bg: str = Colors.BG_ROOT,
        padding: Tuple[int, int] = (12, 12),
        auto_height: bool = False,
        highlight_top: bool = True,
        **kwargs,
    ):
        super().__init__(
            parent,
            bg=parent_bg,
            highlightthickness=0,
            bd=0,
            **kwargs,
        )
        self._radius = radius
        self._bg_color = bg_color
        self._border_color = border_color
        self._parent_bg = parent_bg
        self._pad_x, self._pad_y = padding
        self._auto_height = auto_height
        self._highlight_top = highlight_top

        self._bg_photo: Optional[ImageTk.PhotoImage] = None
        self._bg_item: Optional[int] = None
        self._last_size: Tuple[int, int] = (0, 0)

        self.content = tk.Frame(self, bg=bg_color)
        self._win_item = self.create_window(
            self._pad_x, self._pad_y, anchor=tk.NW, window=self.content
        )

        self.bind("<Configure>", self._on_configure)
        if self._auto_height:
            self.content.bind("<Configure>", self._on_content_configure)

    def _on_content_configure(self, event=None):
        req_h = self.content.winfo_reqheight() + 2 * self._pad_y
        if req_h > 4 and abs(req_h - int(float(self.cget("height") or 0))) >= 1:
            self.configure(height=req_h)

    def _on_configure(self, event):
        w, h = event.width, event.height
        if w < 10 or h < 10:
            return
        inner_w = max(1, w - 2 * self._pad_x)
        if self._auto_height:
            self.itemconfigure(self._win_item, width=inner_w)
        else:
            inner_h = max(1, h - 2 * self._pad_y)
            self.itemconfigure(self._win_item, width=inner_w, height=inner_h)

        if (w, h) != self._last_size:
            self._last_size = (w, h)
            self._render_background(w, h)

    def _render_background(self, w: int, h: int):
        scale = 2
        sw, sh = w * scale, h * scale
        r = min(self._radius * scale, sw // 2 - 2, sh // 2 - 2)

        img = Image.new("RGBA", (sw, sh), (*_hex_to_rgb(self._parent_bg), 255))
        draw = ImageDraw.Draw(img)

        bg_rgba = (*_hex_to_rgb(self._bg_color), 255)
        border_rgba = (*_hex_to_rgb(self._border_color), 255)

        draw.rounded_rectangle(
            [1, 1, sw - 2, sh - 2],
            radius=r,
            fill=bg_rgba,
            outline=border_rgba,
            width=scale,
        )

        # Subtle top edge highlight for modern depth
        if self._highlight_top and sw > 2 * r + 8:
            hi_rgb = _hex_to_rgb(_blend_hex(self._border_color, "#FFFFFF", 0.14))
            draw.line(
                [r, scale, sw - r, scale],
                fill=(*hi_rgb, 180),
                width=scale,
            )

        img = img.resize((w, h), Image.Resampling.LANCZOS)
        self._bg_photo = ImageTk.PhotoImage(img)
        if self._bg_item is None:
            self._bg_item = self.create_image(0, 0, anchor=tk.NW, image=self._bg_photo)
            self.tag_lower(self._bg_item)
        else:
            self.itemconfigure(self._bg_item, image=self._bg_photo)


class AudioSpectrumVisualizer(tk.Canvas):
    """
    Renders real-time FFT spectrum bars with rounded tops, smooth color gradient,
    and falling Hi-Fi peak-hold caps.
    """
    def __init__(self, parent, width: int = 180, height: int = 44, num_bars: int = 24, **kwargs):
        super().__init__(
            parent,
            width=width,
            height=height,
            bg=Colors.BG_CARD,
            highlightthickness=0,
            **kwargs
        )
        self.w = width
        self.h = height
        self.num_bars = num_bars
        self.bar_values = [0.0] * num_bars
        self.peak_values = [0.0] * num_bars
        self.target_values = [0.0] * num_bars
        self.bind("<Configure>", self._on_resize)

    def _on_resize(self, event):
        """Captures actual runtime width when packed with fill=tk.X."""
        if event.width > 10:
            self.w = event.width
            self.h = event.height
            self._redraw()

    def render_spectrum(self, spectrum_data: Any = None):
        """Standard update entry point expected by kiosk_window."""
        self.update_levels(spectrum_data)

    def update_levels(self, levels: Any = None):
        """Sets new target FFT levels safely and triggers redraw."""
        if levels is None or len(levels) == 0:
            self.target_values = [0.0] * self.num_bars
        else:
            total_len = len(levels)
            step = max(1, total_len // self.num_bars)
            self.target_values = [
                min(1.0, max(0.0, float(levels[i * step]) if i * step < total_len else 0.0))
                for i in range(self.num_bars)
            ]
        self._redraw()

    def _redraw(self):
        self.delete("all")
        if self.num_bars == 0:
            return

        canvas_width = self.winfo_width() if self.winfo_width() > 10 else self.w
        canvas_height = self.winfo_height() if self.winfo_height() > 10 else self.h

        spacing = 4
        total_spacing = spacing * (self.num_bars - 1)
        bar_width = max(2.0, (canvas_width - total_spacing) / float(self.num_bars))
        usable_h = max(4, canvas_height - 6)

        for i, val in enumerate(self.target_values):
            # Smooth attack & gentle decay
            rate = 0.45 if val > self.bar_values[i] else 0.22
            self.bar_values[i] += (val - self.bar_values[i]) * rate

            # Falling peak-hold indicator
            if self.bar_values[i] >= self.peak_values[i]:
                self.peak_values[i] = self.bar_values[i]
            else:
                self.peak_values[i] = max(0.0, self.peak_values[i] - 0.018)

            level = self.bar_values[i]
            bar_h = max(3, int(level * usable_h))
            x0 = i * (bar_width + spacing)
            x1 = float(canvas_width) if i == self.num_bars - 1 else (x0 + bar_width)
            cx = (x0 + x1) / 2.0
            y0 = canvas_height - bar_h
            y1 = canvas_height - 1

            # Smooth cyan -> emerald gradient by energy level
            if level > 0.72:
                t = (level - 0.72) / 0.28
                fill_color = _blend_hex(Colors.ACCENT_PRIMARY, Colors.SPECTRUM_PEAK, t)
            else:
                t = level / 0.72
                fill_color = _blend_hex("#005F8A", Colors.ACCENT_PRIMARY, t)

            # Rounded pill bar using thick rounded-cap line
            w_px = max(2, int(x1 - x0))
            self.create_line(
                cx, y1, cx, max(y0, 3),
                fill=fill_color,
                width=w_px,
                capstyle=tk.ROUND,
            )

            # Crisp peak-hold dot/cap floating gently above the bar
            if self.peak_values[i] > 0.08:
                py = max(2, canvas_height - int(self.peak_values[i] * usable_h) - 2)
                if py < y0 - 2:
                    cap_col = Colors.SPECTRUM_PEAK if self.peak_values[i] > 0.78 else "#7ADFFF"
                    self.create_line(
                        x0 + 1, py, x1 - 1, py,
                        fill=cap_col,
                        width=2,
                        capstyle=tk.ROUND,
                    )


class LyricsDisplay(tk.Frame):
    """
    Smoothly animated synchronized lyrics display with exponential ease-out scrolling,
    continuous color/fade interpolation, and a modern rounded Spotify-style progress bar.
    """

    def __init__(self, parent, **kwargs):
        super().__init__(parent, bg=Colors.BG_CARD, **kwargs)

        # 1. Prominent Track Header
        self.track_caption = tk.Label(
            self,
            text="SYNCHRONIZED LYRICS",
            font=Fonts.SECTION_HEADER,
            fg=Colors.TEXT_CAPTION,
            bg=Colors.BG_CARD,
            anchor="w",
        )
        self.track_caption.pack(anchor="w")

        self.track_header = tk.Label(
            self,
            text="No track playing",
            font=Fonts.LYRICS_TRACK_TITLE,
            fg=Colors.TEXT_MUTED,
            bg=Colors.BG_CARD,
            anchor="w",
            wraplength=560,
            justify="left",
        )
        self.track_header.pack(fill=tk.X, anchor="w", pady=(1, 6))

        tk.Frame(self, bg=Colors.BORDER_SUBTLE, height=1).pack(fill=tk.X, pady=(0, 4))

        # 2. Smooth-Scrolling Lyrics Canvas
        self.lyrics_canvas = tk.Canvas(
            self,
            bg=Colors.BG_CARD,
            highlightthickness=0,
            bd=0,
        )
        self.lyrics_canvas.pack(fill=tk.BOTH, expand=True)
        self.lyrics_canvas.bind("<Configure>", lambda e: self._render_lyrics())

        self._lines: List[str] = []
        self._track_name: str = ""
        self._target_idx: float = 0.0
        self._scroll_pos: float = 0.0
        self._last_track_key: str = ""

        # 3. Modern Rounded Progress Bar & Timers
        self.progress_container = tk.Frame(self, bg=Colors.BG_CARD)
        self.progress_container.pack(fill=tk.X, pady=(6, 0))

        self.time_cur_lbl = tk.Label(
            self.progress_container,
            text="0:00",
            font=Fonts.DETAIL_LABEL,
            fg=Colors.TEXT_MUTED,
            bg=Colors.BG_CARD,
            width=5,
            anchor="w",
        )
        self.time_cur_lbl.pack(side=tk.LEFT)

        self.prog_canvas = tk.Canvas(
            self.progress_container,
            bg=Colors.BG_CARD,
            height=14,
            highlightthickness=0,
            bd=0,
        )
        self.prog_canvas.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=6)
        self._prog_ratio: float = 0.0
        self._prog_dot = self._make_playhead_dot()
        self.prog_canvas.bind("<Configure>", lambda e: self._redraw_progress())

        self.time_tot_lbl = tk.Label(
            self.progress_container,
            text="--:--",
            font=Fonts.DETAIL_LABEL,
            fg=Colors.TEXT_MUTED,
            bg=Colors.BG_CARD,
            width=5,
            anchor="e",
        )
        self.time_tot_lbl.pack(side=tk.RIGHT)

        self._render_lyrics()

    @staticmethod
    def _make_playhead_dot() -> ImageTk.PhotoImage:
        """Pre-render a crisp anti-aliased glowing playhead dot."""
        size, scale = 14, 4
        s = size * scale
        img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        c = s / 2.0
        accent = _hex_to_rgb(Colors.ACCENT_SUCCESS)
        # Soft outer glow
        r_glow = 6.0 * scale
        draw.ellipse([c - r_glow, c - r_glow, c + r_glow, c + r_glow], fill=(*accent, 75))
        # Crisp bright core
        r_core = 3.5 * scale
        draw.ellipse([c - r_core, c - r_core, c + r_core, c + r_core], fill=(255, 255, 255, 255))
        return ImageTk.PhotoImage(img.resize((size, size), Image.Resampling.LANCZOS))

    @staticmethod
    def _format_time(seconds: float) -> str:
        s = max(0, int(seconds))
        m = s // 60
        sec = s % 60
        return f"{m}:{sec:02d}"

    def _redraw_progress(self):
        c = self.prog_canvas
        c.delete("all")
        w = c.winfo_width()
        h = c.winfo_height()
        if w <= 12 or h <= 2:
            return

        cy = h / 2.0
        pad = 7.0
        x0, x1 = pad, float(w) - pad

        # Rounded dark track
        c.create_line(x0, cy, x1, cy, fill=Colors.BORDER_FOCUS, width=5, capstyle=tk.ROUND)

        if self._prog_ratio > 0.0:
            xp = x0 + self._prog_ratio * (x1 - x0)
            c.create_line(x0, cy, xp, cy, fill=Colors.ACCENT_SUCCESS, width=5, capstyle=tk.ROUND)
            c.create_image(xp, cy, image=self._prog_dot, anchor=tk.CENTER)

    def update_progress(self, current_sec: float, total_sec: float):
        """Updates progress bar and playback timestamps."""
        self.time_cur_lbl.config(text=self._format_time(current_sec))
        if total_sec > 0:
            self.time_tot_lbl.config(text=self._format_time(total_sec))
            self._prog_ratio = min(1.0, max(0.0, current_sec / total_sec))
        else:
            self.time_tot_lbl.config(text="--:--")
            self._prog_ratio = 0.0
        self._redraw_progress()

    def _update_header(self, track_name: str):
        if track_name:
            self.track_caption.config(text="♪ NOW PLAYING • LYRICS", fg=Colors.ACCENT_SUCCESS)
            self.track_header.config(text=track_name, fg=Colors.TEXT_PRIMARY)
        else:
            self.track_caption.config(text="SYNCHRONIZED LYRICS", fg=Colors.TEXT_CAPTION)
            self.track_header.config(text="No track playing", fg=Colors.TEXT_MUTED)

    @staticmethod
    def _color_for_distance(dist: float) -> str:
        """Continuously interpolate lyric text color based on distance from active center."""
        if dist <= 1.0:
            return _blend_hex(Colors.LYRICS_ACTIVE, Colors.LYRICS_NEAR, dist)
        if dist <= 2.0:
            return _blend_hex(Colors.LYRICS_NEAR, Colors.LYRICS_FAR, dist - 1.0)
        if dist <= 3.0:
            return _blend_hex(Colors.LYRICS_FAR, Colors.LYRICS_DISTANT, dist - 2.0)
        return _blend_hex(Colors.LYRICS_DISTANT, Colors.BG_CARD, min(1.0, (dist - 3.0) / 0.8))

    @staticmethod
    def _font_for_distance(dist: float):
        if dist < 0.45:
            return Fonts.LYRICS_LINE_ACTIVE
        if dist < 1.35:
            return Fonts.LYRICS_LINE_NEAR
        if dist < 2.35:
            return Fonts.LYRICS_LINE_FAR
        return Fonts.LYRICS_LINE_DIST

    def update_lyrics_smooth(self, track_name: str, lines: List[str], active_idx: int):
        """Smoothly animate lyrics scroll position toward `active_idx`."""
        self._update_header(track_name)
        self._track_name = track_name

        # Snap scroll position when switching to a brand-new track
        if track_name != self._last_track_key:
            self._last_track_key = track_name
            self._lines = list(lines)
            self._target_idx = float(max(0, active_idx))
            self._scroll_pos = self._target_idx
        else:
            self._lines = list(lines)
            if active_idx >= 0:
                self._target_idx = float(active_idx)
                # Exponential ease-out (~20% per 30ms tick -> silky ~250ms glide)
                diff = self._target_idx - self._scroll_pos
                if abs(diff) < 0.008:
                    self._scroll_pos = self._target_idx
                else:
                    self._scroll_pos += diff * 0.20

        self._render_lyrics()

    def update_lyrics_7lines(self, track_name: str, p3: str, p2: str, p1: str, curr: str, n1: str, n2: str, n3: str):
        """Backward-compatible wrapper for 7-line tuple updates."""
        window = [p3, p2, p1, curr, n1, n2, n3]
        if any(window):
            self.update_lyrics_smooth(track_name, window, 3)
        else:
            self.update_lyrics_smooth(track_name, [], -1)

    def _render_lyrics(self):
        c = self.lyrics_canvas
        c.delete("all")
        w = c.winfo_width()
        h = c.winfo_height()
        if w < 20 or h < 20:
            return

        cy = h / 2.0

        if not self._lines:
            msg = "Loading lyrics..." if self._track_name else "Waiting for track..."
            c.create_text(
                14, cy,
                text=msg,
                font=Fonts.LYRICS_LINE_ACTIVE,
                fill=Colors.TEXT_MUTED,
                anchor="w",
            )
            return

        # Subtle highlight band + emerald accent pill behind the centered active line
        band_h = 22
        c.create_rectangle(
            0, cy - band_h, w, cy + band_h,
            fill="#191923", outline="", width=0
        )
        c.create_line(
            4, cy - band_h + 7, 4, cy + band_h - 7,
            fill=Colors.ACCENT_SUCCESS, width=3, capstyle=tk.ROUND
        )

        # Evenly spaced vertical rhythm (~7 lines visible in canvas height)
        line_step = max(34.0, h / 7.2)
        center_i = int(round(self._scroll_pos))
        text_w = max(120, w - 28)

        for i in range(center_i - 4, center_i + 5):
            if 0 <= i < len(self._lines):
                text = self._lines[i]
                if not text:
                    continue
                offset = i - self._scroll_pos
                y = cy + offset * line_step
                if y < -24 or y > h + 24:
                    continue

                dist = abs(offset)
                color = self._color_for_distance(dist)
                font = self._font_for_distance(dist)

                c.create_text(
                    16, y,
                    text=text,
                    font=font,
                    fill=color,
                    anchor="w",
                    width=text_w,
                    justify="left",
                )


class ModernSlider(tk.Canvas):
    """
    Flat, modern OLED Hi-Fi slider widget replacing the retro ttk.Scale.
    Supports click-to-jump, smooth dragging, hover highlight, and tk.DoubleVar binding.
    """

    def __init__(
        self,
        parent,
        from_: float = 0.0,
        to: float = 1.0,
        variable: Optional[tk.DoubleVar] = None,
        command=None,
        height: int = 22,
        accent_color: str = Colors.ACCENT_PRIMARY,
        track_color: str = Colors.BORDER_FOCUS,
        bg_color: str = Colors.BG_CARD,
        **kwargs,
    ):
        super().__init__(
            parent,
            height=height,
            bg=bg_color,
            highlightthickness=0,
            bd=0,
            cursor="hand2",
            **kwargs,
        )
        self._from = float(from_)
        self._to = float(to)
        self._variable = variable
        self._command = command
        self._accent_color = accent_color
        self._track_color = track_color
        self._bg_color = bg_color
        self._hover = False
        self._dragging = False
        self._pad_x = 10
        self._value = float(variable.get()) if variable is not None else self._from

        # Pre-render 4x supersampled anti-aliased knob sprites via Pillow
        # (tk.Canvas.create_oval does not apply anti-aliasing on Windows/X11)
        self._knob_normal = self._make_knob_image(size=20, radius=5.5, halo=False)
        self._knob_active = self._make_knob_image(size=20, radius=6.2, halo=True)

        self.bind("<Configure>", lambda e: self._redraw())
        self.bind("<Button-1>", self._on_press)
        self.bind("<B1-Motion>", self._on_drag)
        self.bind("<ButtonRelease-1>", self._on_release)
        self.bind("<Enter>", self._on_enter)
        self.bind("<Leave>", self._on_leave)

    @staticmethod
    def _hex_to_rgb(hex_color: str) -> Tuple[int, int, int]:
        h = hex_color.lstrip("#")
        return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16))

    def _make_knob_image(self, size: int, radius: float, halo: bool) -> ImageTk.PhotoImage:
        """Render an anti-aliased circular knob using 4x supersampling."""
        scale = 4
        s = size * scale
        img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)

        cx = cy = s / 2.0
        accent_rgb = self._hex_to_rgb(self._accent_color)
        fill_rgb = self._hex_to_rgb(Colors.TEXT_PRIMARY)

        if halo:
            hr = (radius + 3.0) * scale
            draw.ellipse(
                [cx - hr, cy - hr, cx + hr, cy + hr],
                fill=(*accent_rgb, 55),
            )

        r_outer = (radius + 1.4) * scale
        draw.ellipse(
            [cx - r_outer, cy - r_outer, cx + r_outer, cy + r_outer],
            fill=(*accent_rgb, 255),
        )

        r_inner = (radius - 0.6) * scale
        draw.ellipse(
            [cx - r_inner, cy - r_inner, cx + r_inner, cy + r_inner],
            fill=(*fill_rgb, 255),
        )

        img = img.resize((size, size), Image.Resampling.LANCZOS)
        return ImageTk.PhotoImage(img)

    def get(self) -> float:
        return self._value

    def set(self, val: float):
        clamped = max(self._from, min(self._to, float(val)))
        self._value = clamped
        if self._variable is not None:
            self._variable.set(clamped)
        self._redraw()

    def _x_to_value(self, x: float) -> float:
        w = max(self.winfo_width(), 2 * self._pad_x + 1)
        usable = float(w - 2 * self._pad_x)
        ratio = max(0.0, min(1.0, (x - self._pad_x) / usable))
        return self._from + ratio * (self._to - self._from)

    def _update_from_event(self, event):
        new_val = self._x_to_value(event.x)
        self._value = new_val
        if self._variable is not None:
            self._variable.set(new_val)
        self._redraw()
        if self._command is not None:
            self._command(new_val)

    def _on_press(self, event):
        self._dragging = True
        self._update_from_event(event)

    def _on_drag(self, event):
        if self._dragging:
            self._update_from_event(event)

    def _on_release(self, event):
        self._dragging = False
        self._redraw()

    def _on_enter(self, event):
        self._hover = True
        self._redraw()

    def _on_leave(self, event):
        self._hover = False
        self._redraw()

    def _redraw(self):
        self.delete("all")
        w = self.winfo_width()
        h = self.winfo_height()
        if w <= 2 * self._pad_x or h <= 2:
            return

        cy = h / 2.0
        x_start = float(self._pad_x)
        x_end = float(w - self._pad_x)
        span = self._to - self._from
        ratio = 0.0 if span == 0 else max(0.0, min(1.0, (self._value - self._from) / span))
        x_knob = x_start + ratio * (x_end - x_start)

        # Inactive track (rounded caps)
        self.create_line(
            x_start, cy, x_end, cy,
            fill=self._track_color, width=4, capstyle=tk.ROUND
        )

        # Active accent fill
        if x_knob > x_start:
            self.create_line(
                x_start, cy, x_knob, cy,
                fill=self._accent_color, width=4, capstyle=tk.ROUND
            )

        # Anti-aliased circular handle (pre-rendered with Pillow supersampling)
        knob_img = self._knob_active if (self._hover or self._dragging) else self._knob_normal
        self.create_image(x_knob, cy, image=knob_img, anchor=tk.CENTER)


__all__ = [
    'CameraDisplay',
    'ConfidenceMeter', 
    'AlbumCoverDisplay',
    'StatusIndicator',
    'PerformanceMonitor',
    'AudioSpectrumVisualizer',
    'LyricsDisplay',
    'ModernSlider',
    'RoundedCard'
]