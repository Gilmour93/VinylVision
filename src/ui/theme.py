"""
VinylVision Hi-Fi Design Tokens & Theme Engine.
Centralized color palettes, typography scales, and styling constants.
Modern OLED Hi-Fi Dark Aesthetic.
"""
from PIL import ImageFont


# ==========================================
# 1. COLOR PALETTE (OLED Hi-Fi Studio Dark)
# ==========================================
class Colors:
    # Surfaces & Backdrops
    BG_ROOT         = "#0B0B0E"  # Deep OLED black
    BG_CARD         = "#141419"  # Primary card surface
    BG_CARD_ALT     = "#1A1A22"  # Inner boxes (Pressing / Format)
    BG_DARK_BOX     = "#101015"  # Discogs Marketplace box
    BG_OVERLAY      = "#070709"  # Screensaver / Standby background
    BG_CANVAS_EMPTY = "#0E0E12"  # Empty cover placeholder

    # Hi-Fi Accents
    ACCENT_PRIMARY  = "#00C0FF"  # Hi-Fi Cyan (Artist, primary indicators, focus)
    ACCENT_SUCCESS  = "#00E676"  # Emerald Green (Logo, active state)
    ACCENT_WARNING  = "#FFB300"  # Warm Amber (Discogs rating stars)
    ACCENT_DANGER   = "#FF4555"  # Coral Red (Standby)
    ACCENT_DISCOGS  = "#FF8A00"  # Discogs Marketplace orange

    # Standard Typography & Neutrals
    TEXT_PRIMARY    = "#F4F4F8"  # Album titles, highlighted values (Warm white)
    TEXT_SECONDARY  = "#D0D0DC"  # Secondary text and table values
    TEXT_MUTED      = "#828294"  # Descriptive labels, Have/Want, metadata, prices
    TEXT_DIM        = "#4E4E5E"  # Footer notes, touch hints
    TEXT_CAPTION    = "#656578"  # Uppercase section headers

    # Synchronized Lyrics Focus Hierarchy (Progressive Fade Scale)
    LYRICS_ACTIVE   = "#FFFFFF"  # Active singing line (100% focus)
    LYRICS_NEAR     = "#9C9CB0"  # Lines at distance ±1 (65% perceived opacity)
    LYRICS_FAR      = "#5E5E70"  # Lines at distance ±2 (40% perceived opacity)
    LYRICS_DISTANT  = "#343440"  # Lines at distance ±3 (20% perceived opacity)
    LYRICS_TRACK    = "#00C0FF"  # Currently playing track title (Shazam Track)

    # Audio Spectrum & Borders
    SPECTRUM_BAR    = "#00A8E8"  # FFT audio visualizer bars
    SPECTRUM_PEAK   = "#00E676"  # FFT audio visualizer peak
    BORDER_SUBTLE   = "#22222C"  # Card borders and horizontal dividers
    BORDER_FOCUS    = "#323242"  # Hover borders, empty canvases, slider track


# ==========================================
# 2. TYPOGRAPHY SCALES
# ==========================================
class Fonts:
    FAMILY_MAIN = "Segoe UI"
    FAMILY_ALT  = "Helvetica"
    FAMILY_MONO = "Consolas"

    # Dashboard & Kiosk
    LOGO               = (FAMILY_MAIN, 12, "bold")
    HERO_TITLE         = (FAMILY_MAIN, 20, "bold")
    ALBUM_TITLE        = (FAMILY_MAIN, 14, "bold")
    ALBUM_ARTIST       = (FAMILY_MAIN, 11, "bold")
    ALBUM_META         = (FAMILY_MAIN, 8)
    SECTION_HEADER     = (FAMILY_MAIN, 8, "bold")
    DETAIL_LABEL       = (FAMILY_MAIN, 8)
    DETAIL_VALUE       = (FAMILY_MAIN, 8, "bold")
    PRICE_TAG          = (FAMILY_MAIN, 9, "bold")

    # Settings & Calibration View
    SETTINGS_TITLE     = (FAMILY_MAIN, 13, "bold")
    SETTINGS_LABEL     = (FAMILY_MAIN, 10, "bold")
    SETTINGS_DETAIL    = (FAMILY_MAIN, 9)

    # Synchronized Lyrics Engine (7-Line Centered Hierarchy)
    LYRICS_TRACK_TITLE = (FAMILY_MAIN, 16, "bold")  # Prominent track title header
    LYRICS_LINE_ACTIVE = (FAMILY_MAIN, 14, "bold")  # Currently singing line
    LYRICS_LINE_NEAR   = (FAMILY_MAIN, 12)          # ±1 line
    LYRICS_LINE_FAR    = (FAMILY_MAIN, 10)          # ±2 lines
    LYRICS_LINE_DIST   = (FAMILY_MAIN, 9)           # ±3 lines

    # Screensaver & Standby Slideshow
    SCREENSAVER_TITLE  = (FAMILY_MAIN, 28, "bold")
    SCREENSAVER_ARTIST = (FAMILY_MAIN, 15, "bold")
    SCREENSAVER_HINT   = (FAMILY_MAIN, 13, "normal")

    @classmethod
    def get_pil_font(cls, font_tuple: tuple) -> ImageFont.ImageFont:
        """
        Converts a VinylVision font tuple into a cross-platform PIL ImageFont,
        resolving system fonts on Windows, macOS, and Linux/Raspberry Pi.
        """
        size = font_tuple[1]
        weight = font_tuple[2] if len(font_tuple) > 2 else "normal"
        is_bold = "bold" in str(weight).lower()

        if is_bold:
            candidates = [
                "segoeuib.ttf",
                "arialbd.ttf",
                "DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf"
            ]
        else:
            candidates = [
                "segoeui.ttf",
                "arial.ttf",
                "DejaVuSans.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/freefont/FreeSans.ttf"
            ]

        for font_name in candidates:
            try:
                return ImageFont.truetype(font_name, size)
            except (OSError, IOError):
                continue

        return ImageFont.load_default()