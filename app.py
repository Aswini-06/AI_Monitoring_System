from flask import Flask, render_template, Response, jsonify, request, redirect, url_for, session, send_from_directory
import cv2
import torch
import numpy as np
import os
import time
from collections import deque
import torch.nn.functional as F
import torch.nn as nn
from torchvision import transforms, models
from torchvision.models import ResNet50_Weights
from ultralytics import YOLO
import database
import torchvision.transforms.functional as TF
from facenet_pytorch import InceptionResnetV1
import threading
import atexit
import email_utils
import base64
import io
from PIL import Image

app = Flask(__name__)
app.secret_key = "super_secret_key" 

# Initialize DB on startup
database.init_db()

# Camera lock to prevent concurrent access issues
camera_lock = threading.Lock()

# Sadness tracking state
sad_start_time = None
sad_alert_sent = False

# -------------------------
# DEVICE
# -------------------------
device = torch.device("cpu")

# -------------------------
# YOLO FACE MODEL
# -------------------------
yolo = YOLO("yolov8n-face.pt")

# -------------------------
# EMOTION MODEL
# -------------------------
emotion_labels = ['angry','disgust','fear','happy','neutral','sad','surprise']
emotion_buffer = deque(maxlen=10)

model = models.resnet50(weights=ResNet50_Weights.DEFAULT)
model.fc = nn.Sequential(
    nn.Dropout(0.5),
    nn.Linear(model.fc.in_features, len(emotion_labels))
)
model.load_state_dict(torch.load("models/emotion_model.pth", map_location=device))
model.eval()

transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Grayscale(3),
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],
                         [0.229,0.224,0.225])
])

# -------------------------
# FACENET MODEL (FACE RECOGNITION)
# -------------------------
facenet = InceptionResnetV1(pretrained='vggface2').eval().to(device)

def get_face_embedding(face_rgb):
    face_resized = cv2.resize(face_rgb, (160, 160))
    tensor = TF.to_tensor(face_resized)
    tensor = TF.normalize(tensor, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    with torch.no_grad():
        emb = facenet(tensor.unsqueeze(0).to(device))[0]
    return emb.numpy()

known_face_encodings = []
known_face_names = []

def load_known_faces():
    global known_face_encodings, known_face_names
    known_face_encodings = []
    known_face_names = []
    known_faces_dir = "known_faces"
    if os.path.exists(known_faces_dir):
        for file in os.listdir(known_faces_dir):
            img = cv2.imread(f"{known_faces_dir}/{file}")
            if img is not None:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                res = yolo(rgb)[0]
                if len(res.boxes) > 0:
                    box = res.boxes[0]
                    x1,y1,x2,y2 = map(int, box.xyxy[0])
                    face = rgb[y1:y2, x1:x2]
                    if face.size > 0:
                        emb = get_face_embedding(face)
                        known_face_encodings.append(emb)
                        name = os.path.splitext(file)[0]
                        import re
                        name = re.sub(r'_\d+$', '', name)
                        known_face_names.append(name)
    print(f"[SYSTEM] Loaded {len(known_face_names)} known faces.")

# Initial load
load_known_faces()

# -------------------------
# CAMERA
# -------------------------
camera_clients = 0
cap = None
last_unknown_time = 0

def acquire_camera():
    global camera_clients, cap
    with camera_lock:
        if camera_clients == 0 or cap is None or not cap.isOpened():
            cap = cv2.VideoCapture(0)
        camera_clients += 1

def release_camera():
    global camera_clients, cap
    with camera_lock:
        camera_clients = max(0, camera_clients - 1)
        if camera_clients == 0 and cap is not None:
            cap.release()
            cap = None

atexit.register(lambda: release_camera())

def generate_emotion_frames():
    global emotion_buffer
    acquire_camera()
    try:
        while True:
            with camera_lock:
                if cap is None or not cap.isOpened():
                    break
                success, frame = cap.read()
            if not success:
                time.sleep(0.1)
                continue
            results = yolo(frame)[0]
            for box in results.boxes:
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                face = frame[y1:y2, x1:x2]
                try:
                    h, w = face.shape[:2]
                    cy1, cy2 = int(h * 0.2), int(h * 0.9)
                    cx1, cx2 = int(w * 0.1), int(w * 0.9)
                    tight_face = face[cy1:cy2, cx1:cx2]
                    if tight_face.size == 0: tight_face = face

                    face_rgb = cv2.cvtColor(tight_face, cv2.COLOR_BGR2RGB)
                    face_resized = cv2.resize(face_rgb, (224, 224))
                    tensor = transform(face_resized).unsqueeze(0)

                    with torch.no_grad():
                        out = model(tensor)
                        probs = F.softmax(out, dim=1)
                        conf, pred = torch.max(probs,1)
                        conf = conf.item()
                        emotion = emotion_labels[pred.item()]
                        emotion_buffer.append(emotion)
                        emotion = max(set(emotion_buffer), key=emotion_buffer.count)

                        # --- SADNESS EMAIL LOGIC ---
                        global sad_start_time, sad_alert_sent
                        if emotion == "Sad":
                            if sad_start_time is None:
                                sad_start_time = time.time()
                            
                            sad_duration = time.time() - sad_start_time
                            if int(sad_duration) % 5 == 0: # Print every 5 seconds
                                print(f"[MONITOR] Sadness detected. Duration: {int(sad_duration)}s / 30s")

                            if sad_duration > 30 and not sad_alert_sent:
                                current_user = session.get('username', 'Unknown User')
                                print(f"[ALERT] Triggering email for {current_user}...")
                                email_utils.send_sadness_alert(current_user)
                                sad_alert_sent = True
                        elif emotion != "Unknown": # Only reset if we are sure it's another emotion
                            if sad_start_time is not None:
                                print("[MONITOR] Sadness timer reset.")
                            sad_start_time = None
                            sad_alert_sent = False
                        # ---------------------------

                except Exception as e:
                    print(f"Error in emotion detection: {e}")
                    emotion = "Unknown"
                    conf = 0

                label = f"Emotion: {emotion} ({conf:.2f})"
                cv2.rectangle(frame,(x1,y1),(x2,y2),(255,0,0),2)
                cv2.putText(frame,label,(x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX,0.7,(255,0,0),2)

            _, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    finally:
        release_camera()

def generate_security_frames():
    global last_unknown_time
    acquire_camera()
    try:
        while True:
            with camera_lock:
                if cap is None or not cap.isOpened():
                    break
                success, frame = cap.read()
            if not success:
                time.sleep(0.1)
                continue
            results = yolo(frame)[0]
            for box in results.boxes:
                x1,y1,x2,y2 = map(int, box.xyxy[0])
                face = frame[y1:y2, x1:x2]

                name = "Unknown"
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                face_rgb = rgb[y1:y2, x1:x2]
                if face_rgb.size > 0 and len(known_face_encodings) > 0:
                    emb = get_face_embedding(face_rgb)
                    dists = np.linalg.norm(np.array(known_face_encodings) - emb, axis=1)
                    idx = np.argmin(dists)
                    if dists[idx] < 1.05: # Threshold for facenet distance (Increased for better consistency)
                        name = known_face_names[idx]

                if name == "Unknown":
                    if time.time() - last_unknown_time > 10:
                        os.makedirs("static/unknowns", exist_ok=True)
                        filename = f"static/unknowns/{int(time.time())}.jpg"
                        cv2.imwrite(filename, frame) # save full frame
                        database.log_unknown(f"/{filename}")
                        last_unknown_time = time.time()
                else:
                    database.log_attendance(name)

                label = f"{name}"
                color = (0,255,0) if name != "Unknown" else (0,0,255)
                cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                cv2.putText(frame,label,(x1,y1-10), cv2.FONT_HERSHEY_SIMPLEX,0.7,color,2)

            _, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    finally:
        release_camera()

# -------------------------
# ROUTES
# -------------------------
@app.route('/known_faces/<filename>')
def serve_known_faces(filename):
    return send_from_directory('known_faces', filename)

@app.route('/')
def index():
    return render_template('home.html')

@app.route('/login_emotion', methods=['GET', 'POST'])
def login_emotion():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = database.authenticate_user(username, password, "emotion")
        if user:
            session['emotion_logged_in'] = True
            session['username'] = username
            return redirect(url_for('emotion_dashboard'))
        else:
            return render_template('login_emotion.html', error="Invalid credentials")
    return render_template('login_emotion.html')

@app.route('/login_security', methods=['GET', 'POST'])
def login_security():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        user = database.authenticate_user(username, password, "security")
        if user:
            session['security_logged_in'] = True
            session['username'] = username
            return redirect(url_for('security_dashboard'))
        else:
            return render_template('login_security.html', error="Invalid credentials")
    return render_template('login_security.html')

@app.route('/register_emotion', methods=['GET', 'POST'])
def register_emotion():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        name = request.form.get('name')
        reg_no = request.form.get('reg_no')
        photo_data = request.form.get('photo_data')
        photo_file = request.files.get('photo')

        if not (username and password and name and reg_no):
            return render_template('register_emotion.html', error="All fields are required")

        success, msg = database.register_user(username, password, name, reg_no, "emotion")
        if success:
            os.makedirs("known_faces", exist_ok=True)
            if photo_data:
                try:
                    header, encoded = photo_data.split(",", 1)
                    data = base64.b64decode(encoded)
                    image = Image.open(io.BytesIO(data))
                    image.save(os.path.join("known_faces", f"{name}.jpg"))
                    load_known_faces()
                except Exception as e:
                    print(f"Error saving camera photo: {e}")
            elif photo_file and photo_file.filename != '':
                try:
                    photo_file.save(os.path.join("known_faces", f"{name}.jpg"))
                    load_known_faces()
                except Exception as e:
                    print(f"Error saving uploaded photo: {e}")
            
            return redirect(url_for('login_emotion'))
        else:
            return render_template('register_emotion.html', error=msg)
    return render_template('register_emotion.html')

@app.route('/register_security', methods=['GET', 'POST'])
def register_security():
    if request.method == 'POST':
        username = request.form.get('username')
        password = request.form.get('password')
        name = request.form.get('name')
        reg_no = request.form.get('reg_no')
        photo_data = request.form.get('photo_data')
        photo_file = request.files.get('photo')

        if not (username and password and name and reg_no):
            return render_template('register_security.html', error="All fields are required")

        success, msg = database.register_user(username, password, name, reg_no, "security")
        if success:
            os.makedirs("known_faces", exist_ok=True)
            if photo_data:
                try:
                    header, encoded = photo_data.split(",", 1)
                    data = base64.b64decode(encoded)
                    image = Image.open(io.BytesIO(data))
                    image.save(os.path.join("known_faces", f"{name}.jpg"))
                    load_known_faces()
                except Exception as e:
                    print(f"Error saving camera photo: {e}")
            elif photo_file and photo_file.filename != '':
                try:
                    photo_file.save(os.path.join("known_faces", f"{name}.jpg"))
                    load_known_faces()
                except Exception as e:
                    print(f"Error saving uploaded photo: {e}")
            
            return redirect(url_for('login_security'))
        else:
            return render_template('register_security.html', error=msg)
    return render_template('register_security.html')

@app.route('/emotion_dashboard')
def emotion_dashboard():
    if not session.get('emotion_logged_in'):
        return redirect(url_for('login_emotion'))
    user = database.get_user_by_username(session['username'], "emotion")
    return render_template('emotion_dashboard.html', user=user)

@app.route('/security_dashboard')
def security_dashboard():
    if not session.get('security_logged_in'):
        return redirect(url_for('login_security'))
    return render_template('security_dashboard.html')

@app.route('/logs')
def logs():
    if not session.get('security_logged_in'):
        return redirect(url_for('login_security'))
    attendance = database.get_attendance()
    unknowns = database.get_unknowns()
    att_list = [{"id": r["id"], "name": r["name"], "reg_no": r["reg_no"], "time": r["time"]} for r in attendance]
    unk_list = [{"id": r["id"], "image": r["image_path"], "time": r["time"]} for r in unknowns]
    return render_template('logs.html', attendance=att_list, unknowns=unk_list)

@app.route('/clear_logs', methods=['POST'])
def clear_logs():
    if not session.get('security_logged_in'):
        return jsonify({"success": False, "message": "Unauthorized"}), 401
    database.clear_all_logs()
    return redirect(url_for('logs'))

@app.route('/delete_attendance/<int:log_id>', methods=['POST'])
def delete_attendance(log_id):
    if not session.get('security_logged_in'):
        return jsonify({"success": False, "message": "Unauthorized"}), 401
    database.delete_attendance_log(log_id)
    return redirect(url_for('logs'))

@app.route('/delete_unknown/<int:log_id>', methods=['POST'])
def delete_unknown(log_id):
    if not session.get('security_logged_in'):
        return jsonify({"success": False, "message": "Unauthorized"}), 401
    database.delete_unknown_log(log_id)
    return redirect(url_for('logs'))

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/emotion_video')
def emotion_video():
    if not session.get('emotion_logged_in'):
        return "Unauthorized", 401
    return Response(generate_emotion_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/security_video')
def security_video():
    if not session.get('security_logged_in'):
        return "Unauthorized", 401
    return Response(generate_security_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

if __name__ == "__main__":
    app.run(debug=True, use_reloader=False)