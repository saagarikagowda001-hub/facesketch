#!/usr/bin/env python3
"""
extract_chin_and_parts.py

Extract eyes, nose, lips, eyebrows, cheeks, hair, and improved chin mask from a face sketch.
Saves RGBA PNGs and (optionally) a debug overlay.

Usage:
    python extract_chin_and_parts.py --sketch output.png --out extracted_parts --debug
"""

import os
import argparse
import math
import cv2
import numpy as np
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh

def ensure_bgr(img):
    if img is None:
        return None
    if len(img.shape) == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img

def indices_from_connections(connections):
    s = set()
    for a, b in connections:
        s.add(a); s.add(b)
    return sorted(s)

def mask_from_points(src_bgr, points, padding=4, keep_strokes=False, stroke_thresh=245):
    """Return RGBA crop mask from given points. If keep_strokes=True intersect with non-white strokes."""
    if not points:
        return None
    h, w = src_bgr.shape[:2]
    pts = np.array(points, dtype=np.int32)
    hull = cv2.convexHull(pts)
    mask_full = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask_full, hull, 255)

    if keep_strokes:
        gray = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2GRAY)
        # non-white strokes -> threshold inverse; tweak stroke_thresh (0-255)
        _, stroke_mask = cv2.threshold(gray, stroke_thresh, 255, cv2.THRESH_BINARY_INV)
        mask_full = cv2.bitwise_and(mask_full, stroke_mask)

    # crop bounding rect with padding
    x, y, ww, hh = cv2.boundingRect(hull)
    x0 = max(0, x - padding); y0 = max(0, y - padding)
    x1 = min(w, x + ww + padding); y1 = min(h, y + hh + padding)
    crop = src_bgr[y0:y1, x0:x1]
    alpha = mask_full[y0:y1, x0:x1]
    if len(crop.shape) == 2:
        crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
    b,g,r = cv2.split(crop)
    rgba = cv2.merge([b,g,r,alpha])
    return rgba

def chin_from_face_oval(src_bgr, pts_all, face_oval_idx, lips_idx, mouth_margin=3,
                        padding=6, stroke_thresh=245):
    """
    Construct a chin polygon from the lower arc of the face oval (those points below the mouth).
    - pts_all: list of (x,y) for every landmark
    - face_oval_idx: list of indices describing face oval
    - lips_idx: indices for lips used to find mouth_y
    """
    h, w = src_bgr.shape[:2]
    face_oval_pts = [pts_all[i] for i in face_oval_idx if 0 <= i < len(pts_all)]
    if not face_oval_pts:
        return None

    # mouth vertical position
    lips_pts = [pts_all[i] for i in lips_idx if 0 <= i < len(pts_all)]
    if lips_pts:
        mouth_y = int(np.mean([p[1] for p in lips_pts]))
    else:
        mouth_y = int(np.percentile([p[1] for p in pts_all], 60))  # fallback

    # choose oval points below the mouth (allow small margin upward)
    lower_pts = [p for p in face_oval_pts if p[1] > (mouth_y - mouth_margin)]
    if len(lower_pts) < 4:
        # fallback: take bottom-most portion of oval by percentile
        ys = np.array([p[1] for p in face_oval_pts])
        cutoff = np.percentile(ys, 60)
        lower_pts = [p for p in face_oval_pts if p[1] >= cutoff]

    if not lower_pts:
        return None

    # order points around their centroid to make a non-self-crossing polygon
    arr = np.array(lower_pts, dtype=np.float32)
    cx, cy = arr.mean(axis=0)
    def angle(pt):
        return math.atan2(pt[1] - cy, pt[0] - cx)
    ordered = sorted(lower_pts, key=angle)

    # Optionally close polygon by adding chin tip if missing (max y)
    chin_tip = max(face_oval_pts, key=lambda p: p[1])
    if chin_tip not in ordered:
        # insert chin_tip near center of ordered points (by x)
        ordered.insert(len(ordered)//2, chin_tip)

    # Convert to RGBA crop, keep strokes only (so background transparent)
    rgba = mask_from_points(src_bgr, ordered, padding=padding, keep_strokes=True, stroke_thresh=stroke_thresh)
    return rgba, ordered

def extract_all(sketch_path, out_dir,fnamei):
    os.makedirs(out_dir, exist_ok=True)
    img = cv2.imread(sketch_path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError("Sketch not found: " + sketch_path)
    bgr = ensure_bgr(img)
    H, W = bgr.shape[:2]

    with mp_face_mesh.FaceMesh(static_image_mode=True, max_num_faces=1, refine_landmarks=True,
                               min_detection_confidence=0.4) as fm:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = fm.process(rgb)
        if not res.multi_face_landmarks:
            raise RuntimeError("No face detected in sketch. Try increasing contrast or use original color image for detection.")
        lm = res.multi_face_landmarks[0].landmark
        pts = [(int(round(p.x * W)), int(round(p.y * H))) for p in lm]

        # try to fetch standard groups
        try:
            left_eye_idx = indices_from_connections(mp_face_mesh.FACEMESH_LEFT_EYE)
            right_eye_idx = indices_from_connections(mp_face_mesh.FACEMESH_RIGHT_EYE)
            lips_idx = indices_from_connections(mp_face_mesh.FACEMESH_LIPS)
            left_eyebrow_idx = indices_from_connections(mp_face_mesh.FACEMESH_LEFT_EYEBROW)
            right_eyebrow_idx = indices_from_connections(mp_face_mesh.FACEMESH_RIGHT_EYEBROW)
            face_oval_idx = indices_from_connections(mp_face_mesh.FACEMESH_FACE_OVAL)
            nose_idx = indices_from_connections(mp_face_mesh.FACEMESH_NOSE) if hasattr(mp_face_mesh, "FACEMESH_NOSE") else [1,2,98,327,168,6,195,197,5,4]
        except Exception:
            # conservative fallbacks
            left_eye_idx = [33, 7, 163, 144, 145, 153, 154, 155, 133]
            right_eye_idx = [263, 249, 390, 373, 374, 380, 381, 382, 362]
            lips_idx = [61,146,91,181,84,17,314,405,321,375,291,78,95,88,178,87,14,317,402,318,324,308]
            left_eyebrow_idx = [70,63,105,66,107]
            right_eyebrow_idx = [300,293,334,296,336]
            face_oval_idx = [10,338,297,332,284,251,389,356,454,323,361,288,397,365,379,378,400,377,152,148,176,149,150,136,172]
            nose_idx = [1,2,98,327,168,6,195,197,5,4]

        def pts_for(indices):
            return [pts[i] for i in indices if 0 <= i < len(pts)]

        outputs = {}

        # eyes (tight masks)
        outputs['left_eye'] = mask_from_points(bgr, pts_for(left_eye_idx), padding=4, keep_strokes=True, stroke_thresh=245)
        outputs['right_eye'] = mask_from_points(bgr, pts_for(right_eye_idx), padding=4, keep_strokes=True, stroke_thresh=245)
        outputs['eyes'] = mask_from_points(bgr, pts_for(left_eye_idx + right_eye_idx), padding=6, keep_strokes=True, stroke_thresh=245)

        # lips/nose
        outputs['lips'] = mask_from_points(bgr, pts_for(lips_idx), padding=3, keep_strokes=True, stroke_thresh=245)
        outputs['nose'] = mask_from_points(bgr, pts_for(nose_idx), padding=3, keep_strokes=True, stroke_thresh=245)

        # eyebrows
        outputs['left_eyebrow'] = mask_from_points(bgr, pts_for(left_eyebrow_idx), padding=3, keep_strokes=True, stroke_thresh=245)
        outputs['right_eyebrow'] = mask_from_points(bgr, pts_for(right_eyebrow_idx), padding=3, keep_strokes=True, stroke_thresh=245)

        # cheeks
        face_oval_pts = pts_for(face_oval_idx)
        if face_oval_pts:
            # compute vertical bounds between brows and mouth
            brow_y = int(np.mean([p[1] for p in pts_for(left_eyebrow_idx + right_eyebrow_idx)])) if pts_for(left_eyebrow_idx + right_eyebrow_idx) else int(H*0.25)
            mouth_y = int(np.mean([p[1] for p in pts_for(lips_idx)])) if pts_for(lips_idx) else int(H*0.7)
            cx = int(np.mean([p[0] for p in pts]))
            left_cheek_pts = [p for p in face_oval_pts if p[0] < cx and brow_y < p[1] < mouth_y]
            right_cheek_pts = [p for p in face_oval_pts if p[0] > cx and brow_y < p[1] < mouth_y]
            outputs['left_cheek'] = mask_from_points(bgr, left_cheek_pts, padding=6, keep_strokes=True, stroke_thresh=245)
            outputs['right_cheek'] = mask_from_points(bgr, right_cheek_pts, padding=6, keep_strokes=True, stroke_thresh=245)
        else:
            outputs['left_cheek'] = outputs['right_cheek'] = None

        # hair (approx)
        def hair_crop(src, face_oval_pts):
            if not face_oval_pts:
                return None
            # extend upward from oval
            arr = np.array(face_oval_pts, dtype=np.int32)
            x,y,ww,hh = cv2.boundingRect(arr)
            top_expand = int(hh * 0.8)
            y0 = max(0, y - top_expand)
            y1 = min(H, y + int(hh*0.2))
            x0 = max(0, x - 10); x1 = min(W, x+ww+10)
            crop = src[y0:y1, x0:x1]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(gray, 245, 255, cv2.THRESH_BINARY_INV)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3,3))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            b,g,r = cv2.split(crop)
            return cv2.merge([b,g,r,mask])

        outputs['hair'] = hair_crop(bgr, face_oval_pts)

        # improved chin
        chin_res = chin_from_face_oval(bgr, pts, face_oval_idx, lips_idx, mouth_margin=3, padding=6, stroke_thresh=240)
        if chin_res is None:
            outputs['chin'] = None
            chin_poly = None
        else:
            outputs['chin'], chin_poly = chin_res

        # save outputs
        for name, arr in outputs.items():
            if arr is None:
                print(f"[WARN] {name} not found / empty.")
                continue
            out_path = os.path.join(out_dir, f"{fnamei}_{name}.png")
            cv2.imwrite(out_path, arr)
            print("Saved:", out_path)

        debug=True
        # debug overlay
        if  debug==True:
            dbg = bgr.copy()
            # draw landmarks (sparse)
            for (x,y) in pts:
                cv2.circle(dbg, (x,y), 1, (0,255,0), -1)
            # draw face oval and chin polygon if available
            if face_oval_pts:
                poly = np.array(face_oval_pts, dtype=np.int32).reshape(-1,1,2)
                cv2.polylines(dbg, [poly], True, (0,128,255), 1)
            if chin_poly:
                poly = np.array(chin_poly, dtype=np.int32).reshape(-1,1,2)
                cv2.polylines(dbg, [poly], True, (0,0,255), 2)
                cv2.fillPoly(dbg, [poly], (0,0,120))
            cv2.imwrite(os.path.join(out_dir, fnamei+"_debug_overlay.png"), dbg)
            print("Saved debug overlay")




