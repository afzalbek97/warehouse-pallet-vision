"""
Scan reporting.

The production deployment posts each pallet event to an inventory backend
through a site-specific client (`integrations.fastapi_reporter`), which is
not part of this repository. When that client is absent the pipeline falls
back to ConsoleReporter, which implements the same interface and logs the
reports, so the full pipeline still runs end to end on recorded video.
"""

import os
import json
import time
from datetime import datetime


class ConsoleReporter:
    """
    Drop-in stand-in for the backend reporter.

    Same method signatures as the production client. Each report is printed
    and appended to a JSON-lines file; the attached frame is saved as a JPEG
    next to it so reports can be audited visually.
    """

    def __init__(self, output_dir="outputs/reports", save_frames=True, **_):
        self.output_dir = output_dir
        self.save_frames = save_frames
        os.makedirs(output_dir, exist_ok=True)
        self.log_path = os.path.join(output_dir, "reports.jsonl")

    def _save_frame(self, frame, tag):
        if frame is None or not self.save_frames:
            return None

        import cv2  # local import keeps this module importable without cv2

        name = f"{datetime.now():%Y%m%d_%H%M%S_%f}_{tag}.jpg"
        path = os.path.join(self.output_dir, name)
        cv2.imwrite(path, frame)
        return path

    def _write(self, record):
        record["timestamp"] = time.time()
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"[REPORTER] {record['scan_type']}: "
              f"{record.get('raw_item_name')} x{record.get('quantity')} "
              f"({record.get('failure_reason') or 'ok'})")
        return {"success": True, "record": record}

    def send_success(self, source_scan_type, raw_item_name, quantity,
                     confidence, frame=None):
        if not quantity or quantity < 1:
            raise ValueError("a successful scan needs quantity >= 1")

        return self._write({
            "scan_type": source_scan_type,
            "raw_item_name": raw_item_name,
            "quantity": quantity,
            "confidence": confidence,
            "image_path": self._save_frame(frame, source_scan_type),
        })

    def send_unknown(self, source_scan_type, frame=None, raw_item_name=None,
                     quantity=None, confidence=0.0, failure_reason=None):
        if not failure_reason:
            raise ValueError("an unknown scan needs a failure_reason")

        return self._write({
            "scan_type": "unknown",
            "source_scan_type": source_scan_type,
            "raw_item_name": raw_item_name,
            "quantity": quantity,
            "confidence": confidence,
            "failure_reason": failure_reason,
            "image_path": self._save_frame(frame, "unknown"),
        })

    def close(self):
        pass


def create_reporter(**kwargs):
    """
    The production backend client when it is installed, otherwise
    ConsoleReporter. Keyword arguments are passed through unchanged.
    """
    try:
        from integrations.fastapi_reporter import FastApiReporter
    except ImportError:
        print("[INFO] Backend client not installed — reporting to console "
              "and outputs/reports/")
        return ConsoleReporter()

    return FastApiReporter(**kwargs)
