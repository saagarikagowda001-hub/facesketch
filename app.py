import os
import sqlite3
from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.utils import secure_filename
import os
import shutil
import cv2
import numpy as np
import argparse
import os
import chinextract
import glob
import cv2, numpy as np
from PIL import Image
import mediapipe as mp
from math import hypot
import cv2
import os
from skimage.metrics import structural_similarity as ssim
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.base import MIMEBase
from email import encoders
import sys
import random

otpm=0000
def sendemail():
    fromaddr = "info@srktechsmg.com"
    toaddr = "saagarika.gowda001@gmail.com"
    msg = MIMEMultipart()
    msg['From'] = fromaddr
    msg['To'] = toaddr 
    msg['Subject'] = "OTP Message"
    otpm=random.randint(1000, 9999)
    body = "OTP for today login is :"+str(otpm)
    print(body)
    msg.attach(MIMEText(body, 'plain'))
    filename = "temp1.jpg"
    attachment = open("temp1.jpg", "rb")
    p = MIMEBase('application', 'octet-stream')
    p.set_payload((attachment).read())
    encoders.encode_base64(p)
    p.add_header('Content-Disposition', "attachment; filename= %s" % filename)
    msg.attach(p)
    s = smtplib.SMTP('mail.srktechsmg.com', 587)
    s.starttls()
    s.login(fromaddr, "Shiva@0625")
    text = msg.as_string() 
    s.sendmail(fromaddr, toaddr, text)
    s.quit()
    session['otp']=str(otpm)
    return(otpm)



app = Flask(__name__)
app.secret_key = "supersecret"
app.config['UPLOAD_FOLDER'] = "static/uploads"

# Ensure upload folder exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

DB_PATH = "database.db"
def compare_images(img1, img2):
    # Resize both to the same size
    img1 = cv2.resize(img1, (200, 200))
    img2 = cv2.resize(img2, (200, 200))

    # Convert to grayscale
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # Compute SSIM
    score, _ = ssim(gray1, gray2, full=True)
    return score


def dodge_blend(front, back):
    # front and back are uint8 grayscale images
    # result = back / (255 - front) clipped -> creates pencil-dodge effect
    front = front.astype('float32')
    back = back.astype('float32')
    # avoid division by zero
    result = back * 255.0 / (255.0 - front + 1e-6)
    result[result > 255] = 255
    result[front == 255] = 255
    return result.astype('uint8')

def pencil_sketch(img, ksize=21, blur_sigma=0):
    """
    Classic pencil sketch.
    ksize: kernel size for Gaussian blur (odd int)
    blur_sigma: if 0 OpenCV picks from ksize
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Invert grayscale
    inverted = 255 - gray
    # Blur the inverted image
    blurred = cv2.GaussianBlur(inverted, (ksize, ksize), blur_sigma)
    # Dodge blend to get sketch
    sketch = dodge_blend(blurred, gray)
    return sketch

def stylized_sketch(img, d=9, sigmaColor=75, sigmaSpace=75, blockSize=9, C=2):
    """
    Stylized edge sketch:
    - bilateral filter to smooth while preserving edges
    - convert to grayscale and adaptive threshold to get strong edges
    - combine blurred shading and edges
    """
    # Smooth colors but keep edges
    smooth = cv2.bilateralFilter(img, d, sigmaColor, sigmaSpace)
    gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
    # Use adaptive threshold to get strong sketch-like edges
    edges = cv2.adaptiveThreshold(gray, 255,
                                  cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY,
                                  blockSize if blockSize % 2 == 1 else blockSize+1,
                                  C)
    # Create a subtle shading by downscaling and upscaling + blur (posterize-ish)
    small = cv2.pyrDown(gray)
    small = cv2.pyrUp(small)
    shading = cv2.GaussianBlur(small, (7,7), 0)
    # Combine shading and edges: darken by edges
    combined = cv2.bitwise_and(shading, edges)
    return combined


def main(file_path,phone):
    
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Input file not found: {args.input}")

    img = cv2.imread(file_path)
    if img is None:
        raise ValueError("Could not read input image (unsupported format or corrupted)")
    ksize=21

    k = max(3, ksize if ksize % 2 == 1 else ksize+1)
    out = pencil_sketch(img, ksize=k)
    
    success = cv2.imwrite('static/registered/'+str(phone)+'output.png', out)
    if not success:
        raise IOError("Failed to write output image")
    print(' image is saved registered/'+str(phone)+'output.png')


# Initialize database
def init_db():
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    # Admin table
    cur.execute('''CREATE TABLE IF NOT EXISTS admin (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT UNIQUE,
                    password TEXT)''')
    # Users table
    cur.execute('''CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    name TEXT,
                    email TEXT UNIQUE,
                    phone TEXT,
                    profile_pic TEXT)''')
    # Default admin account
    cur.execute("INSERT OR IGNORE INTO admin (id, username, password) VALUES (1, 'admin', 'admin123')")
    conn.commit()
    conn.close()

init_db()

def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

# ---------------- ROUTES ----------------

@app.route("/")
def home():
    sendemail()
    return redirect(url_for("login"))

@app.route("/login", methods=["GET", "POST"])
def login():
    print(otpm)
    if request.method == "POST":
        username = request.form['username']
        password = request.form['password']
        otp = request.form['otp']
        
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT * FROM admin WHERE username=? AND password=?", (username, password))
        admin = cur.fetchone()
        conn.close()
        print(session['otp'])
        if admin and otp==session['otp']:
            session['admin'] = username
            return redirect(url_for("dashboard1"))
        else:
            flash("Invalid credentials!", "danger")
    return render_template("login1.html")

@app.route("/dashboard")
def dashboard():
    if 'admin' not in session:
        return redirect(url_for("login"))
    return render_template("dashboard.html")

@app.route("/dashboard1")
def dashboard1():
    if 'admin' not in session:
        return redirect(url_for("login"))
    return render_template("dashboard1.html")

@app.route("/add_user", methods=["GET", "POST"])
def add_user():
    if 'admin' not in session:
        return redirect(url_for("login"))
    if request.method == "POST":
        name = request.form['name']
        email = request.form['email']
        phone = request.form['phone']
        profile_pic = None
        if 'profile_pic' in request.files:
            file = request.files['profile_pic']
            if file.filename != "":
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                profile_pic = filename
                main(filepath,phone)
                chinextract.extract_all('static/registered/'+str(phone)+'output.png', "static/skechparts/",  str(phone))

        conn = get_db()
        cur = conn.cursor()
        cur.execute("INSERT INTO users (name, email, phone, profile_pic) VALUES (?, ?, ?, ?)", 
                    (name, email, phone, profile_pic))
        conn.commit()
        conn.close()
        flash("User added successfully!", "success")
        return redirect(url_for("users"))
    return render_template("add_user.html")

@app.route("/users")
def users():
    if 'admin' not in session:
        return redirect(url_for("login"))
    conn = get_db()
    cur = conn.cursor()
    cur.execute("SELECT * FROM users")
    users = cur.fetchall()
    conn.close()
    return render_template("users.html", users=users)

@app.route("/delete_user/<int:id>")
def delete_user(id):
    if 'admin' not in session:
        return redirect(url_for("login"))
    conn = get_db()
    cur = conn.cursor()
    cur.execute("DELETE FROM users WHERE id=?", (id,))
    conn.commit()
    conn.close()
    flash("User deleted!", "warning")
    return redirect(url_for("users"))

@app.route("/logout")
def logout():
    session.pop('admin', None)
    return redirect(url_for("login"))


# -------- helpers ----------
def paste_centered(canvas: Image.Image, part: Image.Image, center_xy):
    x, y = center_xy
    w, h = part.size
    canvas.paste(part, (int(x - w/2), int(y - h/2)), part)
    return canvas

def dist(a,b): return hypot(a[0]-b[0], a[1]-b[1])

def copy_selected_files(selected_files):
    # Target folder
    target_folder = 'static/Selected'
    
    # Make sure folder exists
    os.makedirs(target_folder, exist_ok=True)
    
    # Clear existing files in target folder
    for filename in os.listdir(target_folder):
        file_path = os.path.join(target_folder, filename)
        if os.path.isfile(file_path) or os.path.islink(file_path):
            os.remove(file_path)
        elif os.path.isdir(file_path):
            shutil.rmtree(file_path)

    # Copy selected files
    for file in selected_files:
        # file is like '/static/skechparts/8888888888_chin.png'
        src = file.lstrip("/")  # remove leading slash -> 'static/skechparts/...'
        if os.path.exists(src):
            shutil.copy(src, target_folder)


from collections import defaultdict
import os

@app.route('/preview', methods=['GET', 'POST'])
def preview():
    folder = 'static/skechparts/'
    images = [os.path.join(folder, f).replace("\\", "/") for f in os.listdir(folder) if f.endswith(".png")]

    categories = ['chin', 'debug_overlay', 'eyes', 'hair', 'cheek', 'eye', 'eyebrow', 'lips', 'nose']
    categorized_images = defaultdict(list)

    for img in images:
        for cat in categories:
            if cat in img:
                categorized_images[cat].append(img)
                break
        else:
            categorized_images['others'].append(img)

    return render_template('all_preview1.html', categorized_images=categorized_images)

import re

def extract_number(filename):
    base = os.path.basename(filename)        # get file name only
    name, _ = os.path.splitext(base)         # remove extension
    
    if "_" in name:  
        # If underscore exists, take part before first underscore
        part = name.split("_", 1)[0]
    else:
        # If no underscore, just take leading digits
        match = re.match(r"(\d+)", name)
        part = match.group(1) if match else name  # return digits if found, else full name
    
    return part

@app.route("/all_preview", methods=["GET", "POST"])
def all_preview():
    folder = 'static/skechparts/'
    images = [os.path.join(folder, f).replace("\\", "/") for f in os.listdir(folder) if f.endswith(".png")]
    categories = ['chin', 'debug_overlay', 'eyes', 'hair', 'cheek', 'eye', 'eyebrow', 'lips', 'nose']
    categorized_images = defaultdict(list)

    for img in images:
        for cat in categories:
            if cat in img:
                categorized_images[cat].append(img)
                break
        else:
            categorized_images['others'].append(img)

    if request.method == "POST":
        selected = request.form.getlist("selected_images")
        print(selected)
        if selected:
            copy_selected_files(selected)
            print ("Files Copied")
        else:
            print ("Files Not Copied")
        # -------- paths (put your PNGs here) ----------
        P = {
            "hair": '.'+selected[3],
            "left_eye": '.'+selected[5],
            "right_eye": '.'+selected[7],
            "left_eyebrow": '.'+selected[6],
            "right_eyebrow": '.'+selected[8],
            "nose": '.'+selected[10],
            "lips": '.'+selected[9],
            "chin": '.'+selected[0],
            }
        print(P)
        REF_FACE = 'static/skechparts/dummy.jpg'   # any normal, frontal face photo
        # -------- canvas -----------
        W, H = 500, 600
        SKIN = (255, 224, 189, 255)
        LEFT_EYE_TGT  = (int(W*0.36), int(H*0.38))
        RIGHT_EYE_TGT = (int(W*0.64), int(H*0.38))
        CHIN_TGT      = (int(W*0.50), int(H*0.85))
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
            src3 = np.float32([pt(33), pt(263), pt(152)])
            dst3 = np.float32([LEFT_EYE_TGT, RIGHT_EYE_TGT, CHIN_TGT])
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
        canvas.save("static/face_composite.png")
        print("Saved: face_composite.png")
        selected_folder = "static/Selected"   # path to your face parts images
        registered_folder = "static/registered"   # path to registered images
        threshold = 0.80  # 80%
        reg_file1=""
        for selected_file in os.listdir(selected_folder):
            selected_path = os.path.join(selected_folder, selected_file)
            selected_img = cv2.imread(selected_path)

            if selected_img is None:
                continue
            for reg_file in os.listdir(registered_folder):
                reg_path = os.path.join(registered_folder, reg_file)
                reg_img = cv2.imread(reg_path)

                if reg_img is None:
                    continue

                similarity = compare_images(selected_img, reg_img)
                

                if similarity >= threshold:
                    reg_file1=reg_file
                    print(f"✅ Match found: {selected_file} ~ {reg_file} ({similarity*100:.2f}%)")

        # here you can send them to another function or process them
        flash(f"Selected images: {selected}", "info")
        uid=extract_number(reg_file1)
        print(uid)
        conn = get_db()
        cur = conn.cursor()
        cur.execute("SELECT * FROM users where phone=?",(uid,))
        users = cur.fetchall()
        conn.close()
        print(users)
        return render_template("results.html", reg_file1=reg_file1,sims=similarity,users=users)

    return render_template('all_preview1.html', categorized_images=categorized_images)#return render_template("all_preview.html", images=images)

# ---------------- MAIN ----------------
if __name__ == "__main__":
    app.run(debug=True)
