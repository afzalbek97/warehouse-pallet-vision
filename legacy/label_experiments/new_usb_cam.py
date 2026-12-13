import cv2
import numpy as np
import easyocr
import time

# Initialize OCR
reader = easyocr.Reader(['ko', 'en'])

# Open camera
cap = cv2.VideoCapture(0, cv2.CAP_V4L2)

# Force MJPEG (helps many USB cameras)
cap.set(
    cv2.CAP_PROP_FOURCC,
    cv2.VideoWriter_fourcc(*'MJPG')
)

cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

if not cap.isOpened():
    print("Error: Could not open camera.")
    exit()

prev_time = time.time()

while True:

    ret, frame = cap.read()

    if not ret or frame is None:
        print("Failed to grab frame.")
        continue

    original = frame.copy()

    # HSV conversion
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    # White label detection
    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 50, 255])

    mask = cv2.inRange(hsv, lower_white, upper_white)

    # Morphology cleanup
    kernel = np.ones((5, 5), np.uint8)

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        kernel
    )

    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    for cnt in contours:

        area = cv2.contourArea(cnt)

        if area < 5000:
            continue

        x, y, w, h = cv2.boundingRect(cnt)

        if w < 100 or h < 40:
            continue

        roi = original[y:y+h, x:x+w]

        if roi.size == 0:
            continue

        try:

            # Better OCR preprocessing
            gray_roi = cv2.cvtColor(
                roi,
                cv2.COLOR_BGR2GRAY
            )

            results = reader.readtext(
                gray_roi,
                detail=1
            )

            detected_text = []

            for _, text, conf in results:

                if conf > 0.4:
                    detected_text.append(text)

            detected_text = " ".join(detected_text)

            if detected_text:

                print("OCR:", detected_text)

                cv2.rectangle(
                    original,
                    (x, y),
                    (x + w, y + h),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    original,
                    detected_text[:40],
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

        except Exception as e:
            print("OCR Error:", e)

    # FPS display
    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time

    cv2.putText(
        original,
        f"FPS: {fps:.1f}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.imshow("Live OCR Detection", original)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()