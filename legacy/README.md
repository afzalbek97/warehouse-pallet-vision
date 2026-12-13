# Legacy prototypes

Earlier iterations, kept to show how the design evolved. They are not part
of the maintained code (`counting/`, `pipeline/`, `tools/`), and several
depend on a site-specific backend client that is not included here. The
two field-tested counters that grew out of these scripts now live in
`counting/` and run through `run.py`.

| Folder | What it was | Superseded by |
|---|---|---|
| `conveyor/` | Side-camera variant, then a two-thread IN/OUT + OCR version whose threads did not yet communicate | `counting/conveyor_counter.py`, `pipeline/warehouse_pipeline.py` |
| `elevator/` | Per-camera scripts for freight-elevator monitoring (one process per camera, launched by `main.py` / `main_ocr.py`), including box counting by column clustering | `counting/elevator_counter.py` (both doors in one process) |
| `pallet_counting/` | Box-count prototypes on images and video | Box counting in the pipeline |
| `label_experiments/` | Label localisation by HSV white-masking and Tesseract | YOLO box ROIs + EasyOCR |
| `annotation/` | Polygon annotator from an earlier slot-occupancy prototype | `tools/draw_tripwires.py` |

Lessons that shaped the current design:

- **HSV white masks** find white labels but nothing printed directly on
  brown cardboard, which is most cartons here.
- **Per-camera processes with a shared model file** are simple, but the
  pairing between cameras needs one process and one clock.
- **Sending the box count to "the oldest pending event"** (conveyor
  scripts) attributes counts to the wrong pallet under load; the pipeline
  pairs strictly by time window instead.

The camera URLs these scripts use come from `.env` via
`pipeline/camera_config.py`, the same as the main pipeline. Some need extra
packages: `pip install scikit-learn matplotlib requests pytesseract`.
