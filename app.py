import io
import numpy as np
from flask import Flask, request, send_file, abort
from PIL import Image, ImageDraw, ImageFilter
import mediapipe as mp
from indices import OUTER, INNER

app = Flask(__name__)

# MediaPipe FaceMesh (статический, 1 лицо, CPU)
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=True,
    max_num_faces=1,
    refine_landmarks=True,   # точнее вокруг губ
    min_detection_confidence=0.5
)

def landmarks_to_pixels(landmarks, w, h):
    pts = []
    for lm in landmarks:
        x = int(round(lm.x * w))
        y = int(round(lm.y * h))
        pts.append((x, y))
    return pts

def poly_area(points):
    s = 0
    for i in range(len(points)):
        x1, y1 = points[i]
        x2, y2 = points[(i + 1) % len(points)]
        s += x1 * y2 - x2 * y1
    return s / 2.0

def ensure_cw(points):
    if poly_area(points) > 0:  # >0 значит против часовой
        points = list(reversed(points))
    return points

def ensure_ccw(points):
    if poly_area(points) < 0:
        points = list(reversed(points))
    return points

@app.post("/lips-mask")
def lips_mask():
    if 'file' not in request.files:
        abort(400, "file required")
    f = request.files['file']
    img = Image.open(f.stream).convert("RGB")

    w, h = img.size
    np_img = np.array(img)

    res = face_mesh.process(np_img)
    if not res.multi_face_landmarks:
        abort(422, "no face detected")

    lms = res.multi_face_landmarks[0].landmark
    # Собираем полигоны
    outer = landmarks_to_pixels([lms[i] for i in OUTER], w, h)
    inner = landmarks_to_pixels([lms[i] for i in INNER], w, h)

    outer = ensure_cw(outer)
    inner = ensure_ccw(inner)

    # Рисуем маску: белые губы, чёрный фон
    mask = Image.new('L', (w, h), 0)
    draw = ImageDraw.Draw(mask)
    draw.polygon(outer, fill=255)
    draw.polygon(inner, fill=0)

    # Мягкий край
    mask = mask.filter(ImageFilter.GaussianBlur(radius=1.5))

    # Отдаём PNG
    buf = io.BytesIO()
    mask.save(buf, format="PNG")
    buf.seek(0)
    return send_file(buf, mimetype='image/png')

@app.get("/health")
def health():
    return {"ok": True}

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=False)
