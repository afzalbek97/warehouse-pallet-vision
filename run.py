"""
Single entry point for every runnable part of the project.

    python run.py demo                                   # live webcam demo, no custom model needed
    python run.py conveyor --source video.mp4 --model weights.pt --lines lines.json
    python run.py elevator --source video.mp4 --model weights.pt --lines lines4.json
    python run.py lines    --source video.mp4 --count 4 --output lines4.json
    python run.py ocr      --source ocr.mp4   --model weights.pt
    python run.py pipeline                               # two-camera IN/OUT + OCR pipeline
    python run.py test                                   # unit tests

`--source` accepts a video file, a camera index (0 = built-in webcam) or an
RTSP URL. Run `python run.py <command> -h` for every option.

The counting apps are configured through environment variables (so the
same scripts run unchanged on the production edge box); this launcher only
translates command-line flags into those variables, so it works the same in
PowerShell, cmd and bash.
"""

import argparse
import os
import runpy
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))

SCRIPTS = {
    "conveyor": "counting/conveyor_counter.py",
    "elevator": "counting/elevator_counter.py",
    "lines": "tools/draw_tripwires.py",
    "ocr": "tools/ocr_replay_test.py",
    "pipeline": "pipeline/warehouse_pipeline.py",
}

DEMO_MODEL = "yolo11n.pt"            # public COCO model, downloaded automatically
DEMO_LINES = os.path.join(ROOT, "config", "demo_tripwires.json")


def is_live(source):
    """Camera index or network stream (as opposed to a recorded file)."""
    return source.isdigit() or "://" in source


def absolute(path):
    """Resolve user paths against the caller's folder before we chdir."""
    if path is None or path.isdigit() or "://" in path:
        return path
    return os.path.abspath(path)


def run_script(key, argv=()):
    script = os.path.join(ROOT, SCRIPTS[key])
    os.chdir(ROOT)  # scripts use repo-relative paths (outputs/, config/)
    sys.argv = [script, *argv]
    runpy.run_path(script, run_name="__main__")


def set_env(name, value):
    if value is not None and value is not False:
        os.environ[name] = "1" if value is True else str(value)


# --------------------------------------------------------------- counters

def run_counter(args, prefix, camera_name):
    """Shared by conveyor and elevator: map flags to <PREFIX>_* variables."""
    source = str(args.source)
    os.environ.setdefault("CAMERA_WARN", "0")  # auxiliary cameras are unused here
    if is_live(source):
        # Live source: wall-clock timing, read through the normal camera path
        os.environ[f"CAMERA_{camera_name}_URL"] = source
    else:
        if not os.path.exists(source):
            sys.exit(f"[ERROR] video not found: {source}")
        # Recorded file: video-time clock, so results do not depend on speed
        os.environ[f"{prefix}_VIDEO"] = absolute(source)

    if not os.path.exists(args.lines):
        sys.exit(f"[ERROR] tripwire file not found: {args.lines}\n"
                 f"        create one with: python run.py lines --source {source}")

    set_env(f"{prefix}_MODEL", args.model if not os.path.exists(args.model) else absolute(args.model))
    set_env(f"{prefix}_LINES", absolute(args.lines))
    set_env(f"{prefix}_TRACK_CLASSES", args.classes)
    set_env(f"{prefix}_IMGSZ", args.imgsz)
    set_env(f"{prefix}_CONF", args.conf)
    set_env(f"{prefix}_MATCH_DIST", args.match_dist)
    set_env(f"{prefix}_OUTPUT", absolute(args.output))
    set_env(f"{prefix}_SHOW", "0" if args.no_window else None)
    return source


def cmd_conveyor(args):
    run_counter(args, "CONVEYOR", "INOUT")
    set_env("CONVEYOR_AGNOSTIC_NMS", args.agnostic_nms)
    set_env("CONVEYOR_SPEED", args.speed)
    set_env("CONVEYOR_HOLD", args.hold)
    run_script("conveyor")


def cmd_elevator(args):
    run_counter(args, "ELEVATOR", "ELEVATOR_MAIN")
    set_env("ELEVATOR_MASK", "1" if args.mask else "0")
    set_env("ELEVATOR_MAX_SECONDS", args.max_seconds)
    run_script("elevator")


def cmd_demo(args):
    """Webcam (or any video) + public COCO model: walk across the lines."""
    args.model = args.model or DEMO_MODEL
    args.lines = args.lines or DEMO_LINES
    args.classes = args.classes or "person"
    args.imgsz = args.conf = args.match_dist = None
    args.agnostic_nms = True
    args.speed = None
    args.hold = False
    print(f"[DEMO] source={args.source}  model={args.model}  tracking={args.classes}")
    print("[DEMO] Cross the two vertical lines: left -> right = INPUT, right -> left = OUTPUT")
    cmd_conveyor(args)


# --------------------------------------------------------------- tools

def cmd_lines(args):
    out = absolute(args.output)
    run_script("lines", [absolute(str(args.source)), "--output", out, "--lines", str(args.count)])


def cmd_ocr(args):
    set_env("YOLO_MODEL_PATH", absolute(args.model))
    set_env("OCR_ROI_CLASSES", args.roi_classes)
    set_env("PRODUCTS_JSON", absolute(args.catalogue))
    argv = [absolute(args.source), "--every", str(args.every),
            "--report", absolute(args.report)]
    if args.preprocess:
        argv.append("--preprocess")
    if args.full_frame:
        argv.append("--full-frame")
    if args.start:
        argv += ["--start", str(args.start)]
    run_script("ocr", argv)


def cmd_pipeline(args):
    set_env("MAIN_VIDEO_PATH", absolute(args.main_video))
    set_env("OCR_VIDEO_PATH", absolute(args.ocr_video))
    set_env("YOLO_MODEL_PATH", absolute(args.model))
    run_script("pipeline")


def cmd_test(_args):
    os.chdir(ROOT)
    sys.exit(subprocess.call([sys.executable, "-m", "pytest", "-v"]))


# --------------------------------------------------------------- CLI

def add_counter_options(p, model_required=True):
    p.add_argument("--source", default="0",
                   help="video file, camera index (0 = webcam) or rtsp:// URL (default: 0)")
    p.add_argument("--model", required=model_required,
                   help="YOLO weights (.pt / .engine)")
    p.add_argument("--lines", help="tripwire JSON (normalised coordinates)")
    p.add_argument("--classes", help="comma-separated class names to track "
                   "(default: 'pallet' if the model has it, else all non-label classes)")
    p.add_argument("--imgsz", type=int, help="inference size, e.g. 960 / 1600 for wide frames")
    p.add_argument("--conf", type=float, help="detection confidence threshold")
    p.add_argument("--match-dist", type=float,
                   help="max centroid jump (px) to keep the same track id (default 100)")
    p.add_argument("--output", help="also write the annotated video here (.mp4)")
    p.add_argument("--no-window", action="store_true", help="headless: log counts only")


def build_parser():
    parser = argparse.ArgumentParser(
        prog="run.py", description="Warehouse Pallet Vision - command-line launcher",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("demo", help="live tripwire demo on a webcam with a public model")
    add_counter_options(p, model_required=False)
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("conveyor", help="IN/OUT pallet counting, one tripwire pair")
    add_counter_options(p)
    p.add_argument("--agnostic-nms", action="store_true",
                   help="one box per object across classes (prevents double counts)")
    p.add_argument("--speed", type=float, help="window replay speed, e.g. 0.5")
    p.add_argument("--hold", action="store_true", help="keep the window open at the end")
    p.set_defaults(func=cmd_conveyor)

    p = sub.add_parser("elevator", help="IN/OUT counting at two elevator doors (4 lines)")
    add_counter_options(p)
    p.add_argument("--mask", action="store_true",
                   help="apply the production camera's region mask (off for other views)")
    p.add_argument("--max-seconds", type=float, help="stop after N seconds of video")
    p.set_defaults(func=cmd_elevator)

    p = sub.add_parser("lines", help="draw tripwire lines on a frame and save them")
    p.add_argument("--source", required=True, help="image, video or camera index")
    p.add_argument("--count", type=int, choices=(2, 4), default=2,
                   help="2 = conveyor (one pair), 4 = elevator (two doors)")
    p.add_argument("--output", default="config/tripwire_lines.json")
    p.set_defaults(func=cmd_lines)

    p = sub.add_parser("ocr", help="offline label OCR + catalogue matching report")
    p.add_argument("--source", required=True, help="recording from the OCR camera")
    p.add_argument("--model", required=True, help="detector that finds labels / boxes")
    p.add_argument("--roi-classes", default="box",
                   help="classes cropped for OCR, e.g. a_label,q_label_a4 (default: box)")
    p.add_argument("--catalogue", default="config/products.json",
                   help="product catalogue JSON (matching is skipped if missing)")
    p.add_argument("--every", type=int, default=10, help="process every Nth frame")
    p.add_argument("--start", type=float, help="start at this many seconds")
    p.add_argument("--preprocess", action="store_true", help="red channel + CLAHE before OCR")
    p.add_argument("--full-frame", action="store_true", help="OCR the whole frame, skip detection")
    p.add_argument("--report", default="outputs/ocr_report.json")
    p.set_defaults(func=cmd_ocr)

    p = sub.add_parser("pipeline", help="full two-camera pipeline on recordings")
    p.add_argument("--main-video", help="IN/OUT camera recording")
    p.add_argument("--ocr-video", help="OCR camera recording")
    p.add_argument("--model", help="detector weights")
    p.set_defaults(func=cmd_pipeline)

    p = sub.add_parser("test", help="run the unit tests")
    p.set_defaults(func=cmd_test)
    return parser


def main():
    args = build_parser().parse_args()
    if getattr(args, "lines", None) is None and args.command in ("conveyor", "elevator"):
        args.lines = "config/tripwire_lines.json"
    args.func(args)


if __name__ == "__main__":
    main()
