import cv2
import os
from skimage.metrics import structural_similarity as ssim

# Compare two images and return similarity
def compare_images(img1, img2):
    img1 = cv2.resize(img1, (200, 200))
    img2 = cv2.resize(img2, (200, 200))

    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    score, _ = ssim(gray1, gray2, full=True)
    return score

# Assign weights for each face part
weights = {
    "chin": 0.10,
    "eyes": 0.20,
    "left_eye": 0.10,
    "right_eye": 0.10,
    "lips": 0.20,
    "nose": 0.20,
    "hair": 0.10
}

selected_folder = "static/Selected"       # your face parts
registered_folder = "static/registered"   # your registered full images

threshold = 0.80  # 80%

for reg_file in os.listdir(registered_folder):
    reg_path = os.path.join(registered_folder, reg_file)
    reg_img = cv2.imread(reg_path)
    if reg_img is None:
        continue

    total_score = 0
    total_weight = 0

    # loop over all selected parts
    for part_file in os.listdir(selected_folder):
        part_path = os.path.join(selected_folder, part_file)
        part_img = cv2.imread(part_path)

        if part_img is None:
            continue

        # detect which part based on filename
        for key, w in weights.items():
            if key in part_file.lower():
                score = compare_images(part_img, reg_img)
                total_score += score * w
                total_weight += w

    if total_weight > 0:
        weighted_similarity = total_score / total_weight
        if weighted_similarity >= threshold:
            print(f"✅ Match found: {reg_file} ({weighted_similarity*100:.2f}%)")
            cv2.imshow("Registered Match", reg_img)
            cv2.waitKey(0)

cv2.destroyAllWindows()
