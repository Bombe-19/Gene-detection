from flask import Flask, request, jsonify, send_file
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
        self.enhanced = None
        self.petri_dish = None
        self.slots = []
        self.classifications = []
        self.slot_features = []

    # ---------- PETRI DISH ----------
    def find_petri_dish(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        blurred = cv2.GaussianBlur(gray, (15, 15), 0)

        circles = cv2.HoughCircles(
            blurred, cv2.HOUGH_GRADIENT, 1, 500,
            param1=50, param2=30, minRadius=100, maxRadius=500
        )

        if circles is not None:
            circles = np.uint16(np.around(circles))
            largest = max(circles[0], key=lambda c: c[2])
            return {'center': (int(largest[0]), int(largest[1])), 'radius': int(largest[2])}

        h, w = image.shape[:2]
        return {'center': (w // 2, h // 2), 'radius': min(w, h) // 2 - 20}

    # ---------- SLOT DETECTION ----------
    def detect_slots(self, image, petri_dish):
        h, w = image.shape[:2]
        cx, cy = petri_dish['center']
        radius = petri_dish['radius']

        dish_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(dish_mask, (cx, cy), radius - 10, 255, -1)

        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        color_mask = cv2.inRange(hsv, np.array([90, 30, 30]), np.array([160, 255, 255]))
        color_mask = cv2.bitwise_and(color_mask, color_mask, mask=dish_mask)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_CLOSE, kernel, 3)
        color_mask = cv2.morphologyEx(color_mask, cv2.MORPH_OPEN, kernel, 2)

        contours, _ = cv2.findContours(color_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        candidates = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 300:
                continue

            (x, y), r = cv2.minEnclosingCircle(cnt)
            dist = np.sqrt((x - cx)**2 + (y - cy)**2)
            if dist < radius * 0.3 or dist > radius * 0.85:
                continue

            candidates.append({'center': (int(x), int(y)), 'radius': int(r)})

        return candidates

    # ---------- FEATURE EXTRACTION ----------
    def extract_features(self, image, slot):
        x, y = slot['center']
        r = slot['radius']

        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        cv2.circle(mask, (x, y), int(r * 0.6), 255, -1)

        pixels = image[mask > 0]
        if len(pixels) < 10:
            return None

        lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)[mask > 0]
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)[mask > 0]

        return {
            'mean_lab_a': np.mean(lab[:, 1]),
            'mean_hsv_h': np.mean(hsv[:, 0])
        }

    # ---------- CLASSIFICATION ----------
    def classify_slots(self):
        X = np.array([[f['mean_lab_a'], f['mean_hsv_h']] for f in self.slot_features])
        X = StandardScaler().fit_transform(X)

        labels = KMeans(n_clusters=2, random_state=42, n_init=20).fit_predict(X)
        cluster_means = [np.mean(X[labels == i, 0]) for i in range(2)]
        violet_cluster = np.argmax(cluster_means)

        self.classifications = ['violet' if l == violet_cluster else 'blue' for l in labels]

    # ---------- INTENSITY PLOT (UPDATED LOGIC) ----------
    def create_intensity_plot(self, save_path):
        positive_vals = []
        negative_vals = []

        for f, cls in zip(self.slot_features, self.classifications):
            if cls == 'blue':
                positive_vals.append(f['mean_lab_a'])
            else:
                negative_vals.append(f['mean_lab_a'])

        lab_a_values = positive_vals + negative_vals
        reordered_classes = ['blue'] * len(positive_vals) + ['violet'] * len(negative_vals)
        indices = list(range(1, len(lab_a_values) + 1))

        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(indices, lab_a_values, 'b-o', linewidth=2.5, markersize=10)

        for idx, val, cls in zip(indices, lab_a_values, reordered_classes):
            color = 'blue' if cls == 'blue' else 'purple'
            ax.annotate(f'{val:.1f}', (idx, val), xytext=(0, 10),
                        textcoords='offset points', ha='center',
                        fontweight='bold', color=color)

        threshold = np.mean(lab_a_values)
        ax.axhline(threshold, color='red', linestyle='--', label=f'Threshold: {threshold:.1f}')

        ax.set_xlabel('Slot Index (Positive → Negative)')
        ax.set_ylabel("Mean LAB 'a' Value")
        ax.set_title("Intensity Plot (Positive Samples First)")
        ax.legend()
        ax.grid(alpha=0.3)

        plt.tight_layout()
        plt.savefig(save_path, dpi=200)
        plt.close()

    # ---------- RESULT IMAGE ----------
    def create_result_image(self, save_path):
        img = self.image.copy()
        for i, (slot, cls) in enumerate(zip(self.slots, self.classifications)):
            x, y = slot['center']
            r = slot['radius']
            color = (0, 255, 0) if cls == 'blue' else (255, 0, 255)
            cv2.circle(img, (x, y), r, color, 4)
            cv2.putText(img, f"{i+1}", (x-10, y+10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.imwrite(save_path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))

    # ---------- MAIN PIPELINE ----------
    def analyze(self, image_path):
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError("Invalid image")

        self.image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self.petri_dish = self.find_petri_dish(self.image)
        self.slots = self.detect_slots(self.image, self.petri_dish)

        self.slot_features = []
        valid_slots = []

        for s in self.slots:
            f = self.extract_features(self.image, s)
            if f:
                self.slot_features.append(f)
                valid_slots.append(s)

        self.slots = valid_slots
        if len(self.slot_features) < 2:
            raise ValueError("Not enough slots")

        self.classify_slots()

        return {
            'total_slots': len(self.slots),
            'positive': self.classifications.count('blue'),
            'negative': self.classifications.count('violet')
        }


# ---------- API ----------

@app.route('/')
def index():
    return jsonify({'message': 'Gene Detection API is running'})

@app.route('/api/analyze', methods=['POST'])
def analyze_api():
    if 'image' not in request.files:
        return jsonify({'error': 'No image provided'}), 400

    task_id = str(uuid.uuid4())
    img_path = os.path.join(UPLOAD_FOLDER, f"{task_id}.jpg")
    request.files['image'].save(img_path)

    detector = GeneSampleDetector()
    results = detector.analyze(img_path)

    result_img = os.path.join(RESULTS_FOLDER, f"{task_id}_result.jpg")
    intensity_img = os.path.join(RESULTS_FOLDER, f"{task_id}_intensity.png")

    detector.create_result_image(result_img)
    detector.create_intensity_plot(intensity_img)

    return jsonify({
        **results,
        'task_id': task_id,
        'images': {
            'result': f'/api/image/{task_id}/result',
            'intensity_plot': f'/api/image/{task_id}/intensity'
        }
    })


@app.route('/api/image/<task_id>/<img_type>')
def get_image(task_id, img_type):
    if img_type == 'result':
        path = os.path.join(RESULTS_FOLDER, f"{task_id}_result.jpg")
        return send_file(path, mimetype='image/jpeg')
    elif img_type == 'intensity':
        path = os.path.join(RESULTS_FOLDER, f"{task_id}_intensity.png")
        return send_file(path, mimetype='image/png')
    return jsonify({'error': 'Invalid image type'}), 400


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
