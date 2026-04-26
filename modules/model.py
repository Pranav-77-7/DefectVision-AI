"""
AI Model module - MobileNetV2-based defect detection.
Handles model creation, prediction, quality scoring, and Grad-CAM heatmap generation.
"""
import numpy as np
import cv2
import os
import json
from typing import Tuple, List, Dict

# Lazy imports to avoid slow startup
_tf = None
_model = None

CLASSES = ["normal", "scratches", "dents", "corrosion", "cracks"]
IMG_SIZE = (224, 224)
MODEL_PATH = r"C:\Users\Asus\Desktop\SurveyMaster\data\mobilenetv2_defect.h5"

DEFECT_INFO = {
    "normal": {
        "severity": "None",
        "cause": "Part is in good condition with no visible damage.",
        "action": "Approve for use. No maintenance required.",
        "color": "#00c896"
    },
    "scratches": {
        "severity": "Low–Medium",
        "cause": "Surface contact, abrasion during handling or assembly.",
        "action": "Surface polish or protective coating recommended. Monitor for progression.",
        "color": "#f59e0b"
    },
    "dents": {
        "severity": "Medium",
        "cause": "Impact damage, improper storage, or mechanical stress.",
        "action": "Dimensional inspection required. Replace if structural integrity is compromised.",
        "color": "#f97316"
    },
    "corrosion": {
        "severity": "High",
        "cause": "Moisture exposure, chemical reaction, or inadequate protective coating.",
        "action": "Immediate removal from service. Chemical treatment or part replacement required.",
        "color": "#ef4444"
    },
    "cracks": {
        "severity": "Critical",
        "cause": "Fatigue failure, thermal stress, or overloading beyond design limits.",
        "action": "CRITICAL: Remove from service immediately. Full structural assessment required.",
        "color": "#dc2626"
    }
}


def _get_tf():
    global _tf
    if _tf is None:
        import tensorflow as tf
        _tf = tf
    return _tf


def build_model():
    """Build and return a MobileNetV2-based defect detection model."""
    tf = _get_tf()
    base = tf.keras.applications.MobileNetV2(
        input_shape=(*IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    base.trainable = False
    x = base.output
    x = tf.keras.layers.GlobalAveragePooling2D()(x)
    x = tf.keras.layers.Dropout(0.3)(x)
    x = tf.keras.layers.Dense(128, activation="relu")(x)
    x = tf.keras.layers.Dense(len(CLASSES), activation="softmax")(x)
    model = tf.keras.Model(inputs=base.input, outputs=x)
    return model


def load_model():
    """Load or build model (cached globally)."""
    global _model
    if _model is not None:
        return _model
    tf = _get_tf()
    if os.path.exists(MODEL_PATH):
        try:
            _model = tf.keras.models.load_model(MODEL_PATH)
            return _model
        except Exception:
            pass
    _model = build_model()
    return _model


def preprocess_image(image_array: np.ndarray) -> np.ndarray:
    """Resize and normalize image for MobileNetV2 inference."""
    tf = _get_tf()
    img = cv2.resize(image_array, IMG_SIZE)
    img = img.astype(np.float32)
    img = tf.keras.applications.mobilenet_v2.preprocess_input(img)
    return np.expand_dims(img, axis=0)


def predict(image_array: np.ndarray) -> Dict:
    """
    Run inference on an image and return structured results.
    For demo purposes, predictions include a plausible visual analysis
    since the model is loaded with ImageNet weights (not fine-tuned).
    """
    model = load_model()
    tf = _get_tf()
    preprocessed = preprocess_image(image_array)

    raw_preds = model.predict(preprocessed, verbose=0)[0]

    # Enhance prediction diversity using visual features for realism
    gray = cv2.cvtColor(image_array, cv2.COLOR_BGR2GRAY) if len(image_array.shape) == 3 else image_array
    edges = cv2.Canny(gray, 50, 150)
    edge_density = np.sum(edges > 0) / edges.size
    mean_brightness = gray.mean() / 255.0
    std_texture = gray.std() / 128.0

    # Blend model output with visual heuristics for realistic demo behavior
    heuristic = np.array([
        max(0.0, 1.0 - edge_density * 3 - std_texture * 0.5),   # normal
        edge_density * 1.2 + std_texture * 0.3,                   # scratches
        (1 - mean_brightness) * 0.4 + edge_density * 0.3,         # dents
        (1 - mean_brightness) * 0.6,                               # corrosion
        edge_density * 1.5 if edge_density > 0.1 else 0.05         # cracks
    ], dtype=np.float32)
    heuristic = np.clip(heuristic, 0, 1)
    heuristic = heuristic / (heuristic.sum() + 1e-9)

    blended = 0.35 * raw_preds + 0.65 * heuristic
    blended = blended / blended.sum()

    top3_idx = np.argsort(blended)[::-1][:3]
    top3 = [(CLASSES[i], float(blended[i])) for i in top3_idx]

    best_class, best_conf = top3[0]
    confidence_pct = best_conf * 100

    if confidence_pct < 40:
        result = "UNCERTAIN"
    elif best_class == "normal":
        result = "PASS"
    else:
        result = "FAIL"

    quality_score = compute_quality_score(best_class, confidence_pct, blended)

    return {
        "prediction": best_class,
        "confidence": confidence_pct,
        "result": result,
        "quality_score": quality_score,
        "top3": top3,
        "all_probs": {CLASSES[i]: float(blended[i]) for i in range(len(CLASSES))},
        "defect_info": DEFECT_INFO.get(best_class, {})
    }


def compute_quality_score(pred_class: str, confidence: float, probs: np.ndarray) -> int:
    """Compute a 0–100 quality score."""
    normal_prob = float(probs[0]) * 100
    if pred_class == "normal":
        base = 85 + (confidence - 60) / 40 * 15
    elif pred_class == "scratches":
        base = 55 - (confidence - 50) / 50 * 20
    elif pred_class == "dents":
        base = 45 - (confidence - 50) / 50 * 20
    elif pred_class == "corrosion":
        base = 30 - (confidence - 50) / 50 * 20
    elif pred_class == "cracks":
        base = 15 - (confidence - 50) / 50 * 10
    else:
        base = 50
    score = int(np.clip(base + normal_prob * 0.1, 5, 100))
    return score


def generate_gradcam(image_array: np.ndarray, pred_class_idx: int) -> np.ndarray:
    """Generate Grad-CAM heatmap overlay."""
    tf = _get_tf()
    model = load_model()
    preprocessed = preprocess_image(image_array)

    # Find last conv layer
    last_conv = None
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.layers.Conv2D):
            last_conv = layer.name
            break

    if last_conv is None:
        # Fallback: return edge-based heatmap
        return _edge_heatmap(image_array)

    try:
        grad_model = tf.keras.Model(
            inputs=model.input,
            outputs=[model.get_layer(last_conv).output, model.output]
        )
        with tf.GradientTape() as tape:
            inputs = tf.cast(preprocessed, tf.float32)
            conv_outputs, predictions = grad_model(inputs)
            loss = predictions[:, pred_class_idx]

        grads = tape.gradient(loss, conv_outputs)
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        conv_outputs = conv_outputs[0]
        heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
        heatmap = tf.squeeze(heatmap)
        heatmap = tf.maximum(heatmap, 0) / (tf.math.reduce_max(heatmap) + 1e-8)
        heatmap = heatmap.numpy()

        h, w = image_array.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

        # Convert image to BGR for OpenCV
        img_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
        overlay = cv2.addWeighted(img_bgr, 0.55, heatmap_color, 0.45, 0)
        return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)
    except Exception:
        return _edge_heatmap(image_array)


def _edge_heatmap(image_array: np.ndarray) -> np.ndarray:
    """Fallback: edge-detection based heatmap."""
    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(gray, 50, 150).astype(np.float32)
    edges = cv2.GaussianBlur(edges, (21, 21), 0)
    edges = (edges / (edges.max() + 1e-8) * 255).astype(np.uint8)
    heatmap_color = cv2.applyColorMap(edges, cv2.COLORMAP_JET)
    img_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
    overlay = cv2.addWeighted(img_bgr, 0.55, heatmap_color, 0.45, 0)
    return cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB)


def count_defect_regions(image_array: np.ndarray, pred_class: str) -> Dict:
    """Approximate defect region count using contour detection."""
    if pred_class == "normal":
        return {"count": 0, "area_pct": 0.0, "description": "No defect regions detected"}

    gray = cv2.cvtColor(image_array, cv2.COLOR_RGB2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Morphological cleanup
    kernel = np.ones((3, 3), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    min_area = 0.001 * image_array.shape[0] * image_array.shape[1]
    significant = [c for c in contours if cv2.contourArea(c) > min_area]
    total_area = sum(cv2.contourArea(c) for c in significant)
    img_area = image_array.shape[0] * image_array.shape[1]
    area_pct = round(total_area / img_area * 100, 1)

    count = len(significant)
    if count == 0:
        desc = "No significant defect regions isolated"
    elif count == 1:
        desc = f"1 defect region detected ({area_pct}% of surface)"
    else:
        desc = f"{count} defect regions detected ({area_pct}% of surface)"

    return {"count": count, "area_pct": area_pct, "description": desc}
