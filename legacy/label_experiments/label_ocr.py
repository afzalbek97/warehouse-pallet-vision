import cv2
import numpy as np
import pytesseract
import os
import shutil

# Clear the folder before writing new files
folder_path = "detected_labels"
if os.path.exists(folder_path):
    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)
        if os.path.isfile(file_path):
            os.remove(file_path)
else:
    os.makedirs(folder_path)

# ✅ Path to tesseract.exe (update if needed)
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# ✅ Load image
#image_path = "Test_img_label/16.jpg"  # Change to your image path
#image_path = "Test_img_ocr/17.jpg"  # Change to your image path
image_path = 'Test_img_ocr/08.jpg'  # Use your image path

image = cv2.imread(image_path)
#image = cv2.resize(image, (720, 720))

if image is None:
    print("Image not found!")
    exit()

# ✅ Resize for consistency
scale_percent = 50  # You can adjust this
width  = int(image.shape[1] * scale_percent / 100)
height = int(image.shape[0] * scale_percent / 100)
resized = cv2.resize(image, (width, height))

# ✅ Convert to HSV for color masking
hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

# ✅ Mask white labels in HSV
lower_white = np.array([0, 0, 200])
upper_white = np.array([180, 30, 255])
mask = cv2.inRange(hsv, lower_white, upper_white)

# ✅ Find contours in mask
contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = sorted(contours, key=cv2.contourArea, reverse=True)

# ✅ Output folder for cropped labels
os.makedirs("detected_labels", exist_ok=True)

# ✅ Loop through each possible label
found_labels = 0
for i, cnt in enumerate(contours):
    x, y, w, h = cv2.boundingRect(cnt)
    area = w * h
    aspect_ratio = w / float(h)

    if area > 5000 and 0.8 < aspect_ratio < 3:
        label_roi = resized[y:y + h, x:x + w]

        # ➕ Preprocess ROI for OCR
        gray = cv2.cvtColor(label_roi, cv2.COLOR_BGR2GRAY)
        gray = cv2.bilateralFilter(gray, 11, 17, 17)
        _, binary = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)

        # 🔍 OCR
        config = '--psm 6'
        # OCR the preprocessed label crop, not the whole input image.
        text = pytesseract.image_to_string(binary, config=config, lang='eng')

        cleaned_text = text.strip()

        # ✅ Save detected text
        output_txt_path = f"detected_labels/label_{i + 1}.txt"
        with open(output_txt_path, "w", encoding="utf-8") as f:
            f.write(cleaned_text)

        # ✅ Save cropped label image
        output_img_path = f"detected_labels/label_{i + 1}.jpg"
        cv2.imwrite(output_img_path, label_roi)

        # ✅ Draw bounding box on original image
        cv2.rectangle(resized, (x, y), (x + w, y + h), (0, 255, 0), 2)

        print(f"[INFO] Label {i + 1} recognized and saved:")
        print(cleaned_text)
        print("-" * 40)

        found_labels += 1
        print(f'cleaned_text:{cleaned_text}')
# ✅ Show final annotated image
if found_labels > 0:
    cv2.imshow("Labeled Image", resized)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("No suitable label detected.")



