import cv2
import numpy as np
import easyocr
import matplotlib.pyplot as plt

image_path = 'Test_img_ocr/091.jpg'  # Use your image path

image = cv2.imread(image_path)
original = image.copy()

hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)

# White color mask range
#lower_white = np.array([0, 0, 220])
lower_white = np.array([0, 0, 220])
upper_white = np.array([255, 255, 255])
mask = cv2.inRange(hsv, lower_white, upper_white)

# Apply mask and preprocess
result = cv2.bitwise_and(image, image, mask=mask)
gray = cv2.cvtColor(result, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
thresh = cv2.threshold(blurred, 200, 255, cv2.THRESH_BINARY)[1]

# Find contours
contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

# Initialize EasyOCR reader
reader = easyocr.Reader(['ko', 'en'])

# Loop through contours
for cnt in contours:
    x, y, w, h = cv2.boundingRect(cnt)
    
    # Basic size filter
    if w > 100 and h > 40:
        roi = original[y:y+h, x:x+w]

        # Read text from ROI
        results = reader.readtext(roi)
        
        # Skip if no text detected
        if not results:
            continue

        #print(f"\n📦 라벨 영역 (x:{x}, y:{y}, w:{w}, h:{h})")
        print(f"\n📦 Label Area (x:{x}, y:{y}, w:{w}, h:{h})")

        for _, text, conf in results:
            print(f"  🔹 [{conf:.2f}] {text}")
        
        # Draw only if text is present
        cv2.rectangle(original, (x, y), (x+w, y+h), (0, 255, 0), 2)

# Display result
plt.figure(figsize=(12, 12))
plt.imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
plt.title("Detected White Label Areas (with Text)")
plt.axis('off')
plt.show()
