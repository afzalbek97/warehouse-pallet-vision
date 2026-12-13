import cv2
import numpy as np
import pytesseract
import os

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
image_path = "Test_img_ocr/01.jpg"  # Change to your image path
image = cv2.imread(image_path)
if image is None:
    print("Image not found!")
    exit()

# ✅ Resize for consistency
scale_percent = 100  # You can adjust this
width = int(image.shape[1] * scale_percent / 100)
height = int(image.shape[0] * scale_percent / 100)
resized = cv2.resize(image, (width, height))
original = resized.copy()

# ✅ Multiple detection methods for better robustness
def detect_labels(img):
    # Method 1: Color-based detection (white labels)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    lower_white = np.array([0, 0, 200])
    upper_white = np.array([180, 30, 255])
    mask_white = cv2.inRange(hsv, lower_white, upper_white)
    
    # Method 2: Edge-based detection
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    
    # Method 3: Contrast-based detection
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
    contrast_enhanced = clahe.apply(gray)
    _, thresh = cv2.threshold(contrast_enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Combine methods
    combined = cv2.bitwise_or(mask_white, edges)
    combined = cv2.bitwise_or(combined, thresh)
    
    # Morphological operations to clean up
    kernel = np.ones((5,5), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
    
    return combined

# ✅ Detect labels using combined method
detection_mask = detect_labels(resized)

# ✅ Find contours in mask
contours, _ = cv2.findContours(detection_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
contours = sorted(contours, key=cv2.contourArea, reverse=True)

# ✅ Output folder for cropped labels
os.makedirs("detected_labels", exist_ok=True)

# ✅ Loop through each possible label
found_labels = 0
for i, cnt in enumerate(contours):
    x, y, w, h = cv2.boundingRect(cnt)
    area = w * h
    aspect_ratio = w / float(h)

    # Adjust these parameters based on your label size
    if area > 3000 and 0.5 < aspect_ratio < 4:
        label_roi = resized[y:y + h, x:x + w]
        
        # Enhanced preprocessing for OCR
        gray = cv2.cvtColor(label_roi, cv2.COLOR_BGR2GRAY)
        
        # Noise reduction
        gray = cv2.bilateralFilter(gray, 9, 75, 75)
        
        # Contrast enhancement
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        
        # Thresholding
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        # Additional morphological operations if needed
        kernel = np.ones((2,2), np.uint8)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
        
        # 🔍 OCR - Use the preprocessed binary image
        config = '--psm 6 -c tessedit_char_whitelist=0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz가-힣'
        text = pytesseract.image_to_string(binary, config=config, lang='kor+eng')

        cleaned_text = text.strip()
        
        # Only save if we found meaningful text
        if len(cleaned_text) > 2:
            # ✅ Save detected text
            output_txt_path = f"detected_labels/label_{i + 1}.txt"
            with open(output_txt_path, "w", encoding="utf-8") as f:
                f.write(cleaned_text)

            # ✅ Save cropped label image
            output_img_path = f"detected_labels/label_{i + 1}.jpg"
            cv2.imwrite(output_img_path, label_roi)
            
            # Also save the preprocessed image for debugging
            cv2.imwrite(f"detected_labels/preprocessed_{i + 1}.jpg", binary)

            # ✅ Draw bounding box on original image
            cv2.rectangle(resized, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(resized, f"Label {i+1}", (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            print(f"[INFO] Label {i + 1} recognized and saved:")
            print(cleaned_text)
            print("-" * 40)

            found_labels += 1

# ✅ Show final annotated image
if found_labels > 0:
    # Display original and processed images side by side
    comparison = np.hstack((original, resized))
    cv2.imshow("Original vs Processed", comparison)
    cv2.waitKey(0)
    cv2.destroyAllWindows()
else:
    print("No suitable label detected.")
    
    # Show the detection mask for debugging
    cv2.imshow("Detection Mask", detection_mask)
    cv2.waitKey(0)
    cv2.destroyAllWindows()