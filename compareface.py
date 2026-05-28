import cv2
import os

# Paths
parts_folder = "extracted_parts3"
face_image_path = "output.png"  # the main face sketch image

# Load the main face sketch in grayscale
face_img = cv2.imread(face_image_path, cv2.IMREAD_GRAYSCALE)

# List all part images in the folder
part_files = sorted(os.listdir(parts_folder))

# Function to check if a part exists in the face image
def check_part_in_face(part_path, face_img):
    part_img = cv2.imread(part_path, cv2.IMREAD_GRAYSCALE)
    res = cv2.matchTemplate(face_img, part_img, cv2.TM_CCOEFF_NORMED)
    threshold = 0.8  # match confidence threshold
    loc = (res >= threshold).any()
    return loc

# Loop through each part and check presence
for part in part_files:
    part_path = os.path.join(parts_folder, part)
    found = check_part_in_face(part_path, face_img)
    if found:
        print(f"{part}: ✅ Present in face image")
    else:
        print(f"{part}: ❌ Not found in face image")
