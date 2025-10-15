import cv2
import pytesseract
import numpy as np

# ตั้ง path ของ Tesseract
pytesseract.pytesseract.tesseract_cmd = r"C:/Program Files/Tesseract-OCR/tesseract.exe"

# อ่านภาพ
image_filename = "image.jpg"
image = cv2.imread(image_filename)

# ตรวจสอบว่าโหลดภาพได้ไหม
if image is None:
    raise FileNotFoundError(f"ไม่พบไฟล์ภาพ: {image_filename}")

# 🔹 ฟังก์ชันปรับความละเอียดอัตโนมัติ
def auto_resize_for_ocr(img, target_height=1000):
    """
    ปรับขนาดภาพให้สูงประมาณ target_height px โดยอัตโนมัติ
    เพื่อเพิ่มความละเอียดก่อน OCR
    """
    h, w = img.shape[:2]
    if h < target_height:
        scale = target_height / h
        new_w = int(w * scale)
        new_h = int(h * scale)
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        print(f"🔍 ปรับขนาดจาก {w}x{h} → {new_w}x{new_h}")
    else:
        print(f"✅ ความละเอียดเพียงพอแล้ว ({w}x{h})")
    return img

# 🔹 1. ปรับความละเอียดอัตโนมัติ
image = auto_resize_for_ocr(image)

# 🔹 2. แปลงเป็นขาวดำ
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# 🔹 3. เพิ่ม contrast และลด noise
gray = cv2.bilateralFilter(gray, 9, 75, 75)
gray = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

# 🔹 4. เพิ่มความคมของภาพ (Sharpen)
kernel = np.array([[0, -1, 0],
                   [-1, 5, -1],
                   [0, -1, 0]])
gray = cv2.filter2D(gray, -1, kernel)

# 🔹 5. OCR ภาษาไทย
text = pytesseract.image_to_string(gray, lang="tha")
print("\n📜 ข้อความที่อ่านได้:\n", text)

# 🔹 6. แสดงผล
cv2.imshow("Enhanced Image", gray)
cv2.waitKey(0)
cv2.destroyAllWindows()
