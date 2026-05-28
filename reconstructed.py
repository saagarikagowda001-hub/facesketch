# pip install opencv-python mediapipe pillow numpy
import cv2, numpy as np
from PIL import Image
import mediapipe as mp
from math import hypot

# -------- paths (put your PNGs here) ----------
P = {
    "hair": "hair.png",
    "left_eye": "left_eye.png",
    "right_eye": "right_eye.png",
    "left_eyebrow": "left_eyebrow.png",
    "right_eyebrow": "right_eyebrow.png",
    "nose": "nose.png",
    "lips": "lips.png",
    "chin": "chin.png",
}
REF_FACE = "debug_overlay.png"   # any normal, frontal face photo

# -------- canvas -----------
W, H = 500, 600
SKIN = (255, 224, 189, 255)

# target anchors where we want the facial scaffold on our canvas
LEFT_EYE_TGT  = (int(W*0.36), int(H*0.38))
RIGHT_EYE_TGT = (int(W*0.64), int(H*0.38))
CHIN_TGT      = (int(W*0.50), int(H*0.85))

# -------- helpers ----------
def paste_centered(canvas: Image.Image, part: Image.Image, center_xy):
    x, y = center_xy
    w, h = part.size
    canvas.paste(part, (int(x - w/2), int(y - h/2)), part)
    return canvas

def dist(a,b): return hypot(a[0]-b[0], a[1]-b[1])

# -------- mediapipe detect on reference face ----------
mpfm = mp.solutions.face_mesh
with mpfm.FaceMesh(static_image_mode=True, max_num_faces=1) as fm:
    bgr = cv2.imread(REF_FACE)
    if bgr is None:
        raise FileNotFoundError(f"Could not load {REF_FACE}. Use any normal frontal face image.")
    h0, w0 = bgr.shape[:2]
    lms = fm.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)).multi_face_landmarks
    if not lms: raise RuntimeError("No face found in dummy image.")

    lm = lms[0].landmark
    def pt(i): return np.array([lm[i].x*w0, lm[i].y*h0], dtype=np.float32)

    # source anchors from mediapipe indices
    # left eye outer(33), right eye outer(263), chin(152)
    src3 = np.float32([pt(33), pt(263), pt(152)])
    dst3 = np.float32([LEFT_EYE_TGT, RIGHT_EYE_TGT, CHIN_TGT])

    # similarity/affine that maps ref-face coords -> canvas coords
    M, _ = cv2.estimateAffinePartial2D(src3.reshape(-1,1,2), dst3.reshape(-1,1,2), method=cv2.LMEDS)

    def tf(i):
        """transform any landmark index to canvas coords"""
        p = np.array([pt(i)], dtype=np.float32)  # shape (1,2)
        p = cv2.transform(p[None, :, :], M)[0,0] # (2,)
        return (float(p[0]), float(p[1]))

# -------- pick all landmark pairs we need (after transform) ----------
L_OUT, L_IN  = tf(33),  tf(133)   # left eye outer/inner
R_IN,  R_OUT = tf(362), tf(263)   # right eye inner/outer
LBROW_L, LBROW_R = tf(70), tf(105)    # left brow tail/head
RBROW_L, RBROW_R = tf(334), tf(300)   # right brow head/tail
NOSE_TOP, NOSE_TIP = tf(168), tf(1)
MOUTH_L, MOUTH_R = tf(61), tf(291)
CHIN = tf(152)

# -------- create canvas ----------
canvas = Image.new("RGBA", (W, H), SKIN)

# load parts
parts = {k: Image.open(v).convert("RGBA") for k, v in P.items()}

# ---- compute sizes & positions and paste ----
# Eyes
left_eye_w  = max(10, int(dist(L_OUT, L_IN)))
right_eye_w = max(10, int(dist(R_OUT, R_IN)))
eye_h = int(0.55 * ((left_eye_w + right_eye_w)/2))
paste_centered(canvas, parts["left_eye"].resize((left_eye_w, eye_h), Image.LANCZOS), ((L_OUT[0]+L_IN[0])/2, (L_OUT[1]+L_IN[1])/2))
paste_centered(canvas, parts["right_eye"].resize((right_eye_w, eye_h), Image.LANCZOS), ((R_OUT[0]+R_IN[0])/2, (R_OUT[1]+R_IN[1])/2))

# Eyebrows (sit slightly above eyes)
lbrow_w = max(12, int(dist(LBROW_L, LBROW_R)))
rbrow_w = max(12, int(dist(RBROW_L, RBROW_R)))
brow_h  = int(0.45 * ((lbrow_w + rbrow_w)/2))
paste_centered(canvas, parts["left_eyebrow"].resize((lbrow_w, brow_h), Image.LANCZOS),
               ((LBROW_L[0]+LBROW_R[0])/2, (LBROW_L[1]+LBROW_R[1])/2 - brow_h*0.15))
paste_centered(canvas, parts["right_eyebrow"].resize((rbrow_w, brow_h), Image.LANCZOS),
               ((RBROW_L[0]+RBROW_R[0])/2, (RBROW_L[1]+RBROW_R[1])/2 - brow_h*0.15))

# Nose
nose_h = max(20, int(dist(NOSE_TOP, NOSE_TIP)))
nose_w = int(nose_h*0.9)
paste_centered(canvas, parts["nose"].resize((nose_w, nose_h), Image.LANCZOS),
               ((NOSE_TOP[0]+NOSE_TIP[0])/2, (NOSE_TOP[1]+NOSE_TIP[1])/2 + nose_h*0.05))

# Mouth
mouth_w = max(30, int(dist(MOUTH_L, MOUTH_R)))
mouth_h = int(mouth_w*0.33)
paste_centered(canvas, parts["lips"].resize((mouth_w, mouth_h), Image.LANCZOS),
               ((MOUTH_L[0]+MOUTH_R[0])/2, (MOUTH_L[1]+MOUTH_R[1])/2 + mouth_h*0.05))

# Chin
chin_w = int(mouth_w * 1.05)
chin_h = int(chin_w * 0.6)
paste_centered(canvas, parts["chin"].resize((chin_w, chin_h), Image.LANCZOS),
               (CHIN[0], CHIN[1] - chin_h*0.15))

# Hair (span eyebrows and sit above them)
brow_span = dist(LBROW_L, RBROW_R)
hair_w = int(brow_span * 1.25)
hair_h = int(hair_w * 0.6)
brow_mid = ((LBROW_L[0]+RBROW_R[0])/2, (LBROW_L[1]+RBROW_R[1])/2)
hair_center = (brow_mid[0], brow_mid[1] - hair_h*0.95)
paste_centered(canvas, parts["hair"].resize((hair_w, hair_h), Image.LANCZOS), hair_center)

# Save result
canvas.save("face_composite.png")
print("Saved: face_composite.png")
