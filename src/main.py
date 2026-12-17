"""
VinylVision - Main Application Entry Point

Real-time vinyl record album cover recognition powered by computer vision.
"""

import sys
from pathlib import Path
from loguru import logger

# Add src directory to path for imports
current_dir = Path(__file__).parent
sys.path.insert(0, str(current_dir))

from utils.paths import LOGS_DIR  # noqa: E402

try:
    from ui.kiosk_window import KioskVinylVisionWindow
except ImportError as e:
    print(f"Failed to import UI components: {e}")
    print("Please ensure all dependencies are installed.")
    sys.exit(1)


def main():
    """Main application entry point."""
    # Configure rotating log file (max 2 MB per file, keep 3 compressed backups)
    logger.add(
        str(LOGS_DIR / "vinylvision.log"),
        rotation="2 MB",
        retention=3,
        compression="zip",
        encoding="utf-8",
        level="INFO",
    )
    logger.info("Starting VinylVision application")
    
    try:
        # Create and run the kiosk application
        print("Starting VinylVision with Kiosk UI...")
        app = KioskVinylVisionWindow()
        app.run()
        
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
        
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        print(f"Error: {e}")
        sys.exit(1)
        
    finally:
        logger.info("VinylVision application ended")


if __name__ == "__main__":
    main()