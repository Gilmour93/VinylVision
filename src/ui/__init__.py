"""
UI module for VinylVision.
"""

from .kiosk_window import KioskVinylVisionWindow
from .widgets import LyricsDisplay, AudioSpectrumVisualizer, ModernSlider, RoundedCard

__all__ = [
    "KioskVinylVisionWindow",
    "LyricsDisplay",
    "AudioSpectrumVisualizer",
    "ModernSlider",
    "RoundedCard"
]