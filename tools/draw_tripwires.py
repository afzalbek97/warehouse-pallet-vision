"""
Draw the two IN/OUT tripwire lines on a frame and save them, normalised.

The pipeline reads the result (config/tripwire_lines.json). Coordinates
are stored in [0, 1], so the same file works for any stream resolution.

Usage:
    python tools/draw_tripwires.py frame.jpg
    python tools/draw_tripwires.py recording.avi --output config/tripwire_lines.json

Click two points for line 1, then two for line 2. Crossing 1 then 2 is
counted as INPUT, 2 then 1 as OUTPUT.

Elevator camera (two doors in one view): pass --lines 4 and draw lines
1-2 for the right door, then 3-4 for the left door.

Keys: r = undo last point, s = save, q = quit without saving.
"""

import argparse
import json
import os

import cv2

COLORS = {1: (255, 0, 0), 2: (0, 255, 0), 3: (0, 255, 255), 4: (0, 0, 255)}
DISPLAY_WIDTH = 1280
DISPLAY_HEIGHT = 820


def load_frame(path):
    image = cv2.imread(path)
    if image is not None:
        return image

    # A bare number is a local camera index (e.g. "0" = built-in webcam)
    cap = cv2.VideoCapture(int(path) if path.isdigit() else path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"Could not read an image or video frame from {path}")
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", help="image, video file or camera index (0 = webcam)")
    parser.add_argument("--output", default="config/tripwire_lines.json")
    parser.add_argument("--lines", type=int, choices=(2, 4), default=2,
                        help="2 = one IN/OUT pair, 4 = two doors (elevator)")
    args = parser.parse_args()
    n_points = 2 * args.lines

    frame = load_frame(args.source)
    height, width = frame.shape[:2]
    # Fit the frame on screen (portrait video would otherwise be huge)
    scale = min(DISPLAY_WIDTH / width, DISPLAY_HEIGHT / height)
    display = cv2.resize(frame, (int(width * scale), int(height * scale)))

    points = []   # display coordinates, at most n_points

    def redraw():
        canvas = display.copy()
        for i, point in enumerate(points):
            order = i // 2 + 1
            cv2.circle(canvas, point, 5, COLORS[order], -1)
        for order in range(1, args.lines + 1):
            a, b = 2 * order - 2, 2 * order - 1
            if len(points) > b:
                cv2.line(canvas, points[a], points[b], COLORS[order], 2)
                cv2.putText(canvas, f"LINE {order}", points[a],
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, COLORS[order], 2)
        cv2.imshow("Tripwires", canvas)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < n_points:
            points.append((x, y))
            redraw()

    cv2.namedWindow("Tripwires")
    cv2.setMouseCallback("Tripwires", on_mouse)
    redraw()
    print(__doc__)

    while True:
        key = cv2.waitKey(20) & 0xFF

        if key == ord("r") and points:
            points.pop()
            redraw()

        elif key == ord("s"):
            if len(points) != n_points:
                print(f"[INFO] Need {n_points} points, have {len(points)}.")
                continue

            dh, dw = display.shape[:2]
            norm = [[round(x / dw, 4), round(y / dh, 4)] for x, y in points]
            data = {"lines": [
                {"order": order, "points_norm": norm[2 * order - 2:2 * order]}
                for order in range(1, args.lines + 1)
            ]}

            os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
            with open(args.output, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2)
            print(f"[INFO] Saved {args.output}")
            break

        elif key == ord("q"):
            print("[INFO] Quit without saving.")
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
