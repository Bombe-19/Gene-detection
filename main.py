from flask import Flask, request, jsonify
from flask_cors import CORS
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import base64
import os
from datetime import datetime
import uuid
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024


class GeneSampleDetector:

    def __init__(self):
        self.image = None
        self.slots = []
        self.classifications = []
        self.slot_features = []

    def find_petri_dish(self, image):
        h, w = image.shape[:2]
        return {'center': (w // 2, h // 2), 'radius': min(w, h) // 2 - 20}

    def detect_slots(self, image, petri_dish):
        h, w = image.shape[:2]
        cx, cy = petri_dish['center']
        radius = petri_dish['radius']

        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        mask = cv2.inRange(hsv, np.array([90, 30, 30]), np.array([160, 255, 255]))

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        slots = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 300:
                continue
            (x, y), r = cv2.minEnclosingCircle(cnt)
            slots.append({'center': (int(x), int(y)), 'radius': int(r)})

        return slots

    def extract_features(self, image, slot):
        x, y = slot['center']
        r = slot['radius']

        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (x, y), int(r * 0.6), 255, -1)

        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[mask > 0]
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[mask > 0]

        return {
            'lab_a': np.mean(lab[:, 1]),
            'hsv_h': np.mean(hsv[:, 0])
        }

    def classify_slots(self):
        X = np.array([[f['lab_a'], f['hsv_h']] for f in self.slot_features])
        X = StandardScaler().fit_transform(X)

        labels = KMeans(n_clusters=2, random_state=42, n_init=20).fit_predict(X)
        means = [np.mean(X[labels == i, 0]) for i in range(2)]
        violet_cluster = np.argmax(means)

        self.classifications = ['violet' if l == violet_cluster else 'blue' for l in labels]

    def create_intensity_plot(self, save_path):
        pos = [f['lab_a'] for f, c in zip(self.slot_features, self.classifications) if c == 'blue']
        neg = [f['lab_a'] for f, c in zip(self.slot_features, self.classifications) if c == 'violet']

        values = pos + neg
        classes = ['blue'] * len(pos) + ['violet'] * len(neg)
        x = range(1, len(values) + 1)

        plt.figure(figsize=(10, 6))
        for i, (v, c) in enumerate(zip(values, classes)):
            plt.scatter(i + 1, v, color=c)
            plt.text(i + 1, v + 0.5, f"{v:.1f}", ha='center')

        plt.axhline(np.mean(values), color='red', linestyle='--')
        plt.xlabel("Positive → Negative")
        plt.ylabel("Mean LAB a*")
        plt.title("Intensity Plot")
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()

    def create_result_image(self, save_path):
        img = self.image.copy()
        for i, (slot, cls) in enumerate(zip(self.slots, self.classifications)):
            x, y = slot['center']
            r = slot['radius']
            color = (0, 255, 0) if cls == 'blue' else (255, 0, 255)
            cv2.circle(img, (x, y), r, color, 3)
        cv2.imwrite(save_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    def analyze(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Invalid image")

        self.image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        petri = self.find_petri_dish(self.image)
        self.slots = self.detect_slots(self.image, petri)

        for s in self.slots:
            self.slot_features.append(self.extract_features(self.image, s))

        self.classify_slots()

        return {
            "total_slots": len(self.slots),
            "positive": self.classifications.count("blue"),
            "negative": self.classifications.count("violet")
        }


# ---------- API ----------

@app.route("/")
def index():
    return jsonify({"message": "Gene Detection API running"})


@app.route("/api/analyze", methods=["POST"])
def analyze_api():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    task_id = str(uuid.uuid4())
    upload_path = os.path.join(UPLOAD_FOLDER, f"{task_id}.jpg")
    request.files["image"].save(upload_path)

    detector = GeneSampleDetector()
    result_json = detector.analyze(upload_path)

    result_img = os.path.join(RESULTS_FOLDER, f"{task_id}_result.jpg")
    intensity_img = os.path.join(RESULTS_FOLDER, f"{task_id}_intensity.png")

    detector.create_result_image(result_img)
    detector.create_intensity_plot(intensity_img)

    # Encode images as Base64
    with open(result_img, "rb") as f:
        result_b64 = base64.b64encode(f.read()).decode()

    with open(intensity_img, "rb") as f:
        intensity_b64 = base64.b64encode(f.read()).decode()

    return jsonify({
        **result_json,
        "task_id": task_id,
        "images_base64": {
            "result": result_b64,
            "intensity_plot": intensity_b64
        }
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
