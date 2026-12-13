"""
Launch the four elevator OCR camera scripts side by side.

Shares the launcher logic in main.py; only the script list differs.
"""

from main import start_threads

COMMANDS = {
    "OCR camera 0": "elev_demo_real_time_hikvision_ocr0.py",
    "OCR camera 1": "elev_demo_real_time_hikvision_ocr1.py",
    "OCR camera 2": "elev_demo_real_time_hikvision_ocr2.py",
    "OCR camera 3": "elev_demo_real_time_hikvision_ocr3.py",
}

if __name__ == "__main__":
    start_threads(COMMANDS)
