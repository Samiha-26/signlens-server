import os
import time
from typing import Dict, List, Any, Optional
import cv2
import numpy as np
from ultralytics import YOLO

# Suppress verbose TensorFlow C++ logs before import
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import tensorflow as tf


VALID_MODEL_MODES = ("yolov8n", "mobilenetv2", "efficientnetb0", "all")


class SignModelEngine:
    """
    Unified inference engine supporting three Bangla Sign Language models:
      - yolov8n: Ultralytics YOLOv8n-cls (best.pt) -> 128x128 BGR uint8
      - mobilenetv2: Keras MobileNetV2 (mobilenet_aug.keras) -> (1, 128, 128, 3) RGB float32
      - efficientnetb0: Keras EfficientNetB0 (efficientnet_aug.keras) -> (1, 128, 128, 3) RGB float32

    All models share the exact same 38 alphabetically sorted class labels from yolo_model.names.
    """

    def __init__(
        self,
        yolo_path: str = "best.pt",
        mobilenet_path: str = "mobilenet_aug.keras",
        efficientnet_path: str = "efficientnet_aug.keras",
    ):
        base_dir = os.path.dirname(os.path.abspath(__file__))

        resolved_yolo = self._resolve_path(yolo_path, base_dir)
        resolved_mobilenet = self._resolve_path(mobilenet_path, base_dir)
        resolved_efficientnet = self._resolve_path(efficientnet_path, base_dir)

        print(f"Loading YOLOv8n-cls from: {resolved_yolo}")
        self.yolo_model = YOLO(resolved_yolo)
        self.names: Dict[int, str] = self.yolo_model.names
        self.num_classes: int = len(self.names)

        print(f"Loading MobileNetV2 from: {resolved_mobilenet}")
        self.mobilenet_model = tf.keras.models.load_model(
            resolved_mobilenet,
            custom_objects={
                "preprocess_input": tf.keras.applications.mobilenet_v2.preprocess_input
            },
            safe_mode=False,
        )

        print(f"Loading EfficientNetB0 from: {resolved_efficientnet}")
        self.efficientnet_model = tf.keras.models.load_model(
            resolved_efficientnet,
            custom_objects={
                "preprocess_input": tf.keras.applications.efficientnet.preprocess_input
            },
            safe_mode=False,
        )

        print(f"All 3 models loaded successfully ({self.num_classes} shared classes).")

        # Warm-up all three models to avoid cold-start latency on first request
        dummy_rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        _ = self._predict_yolo_raw(dummy_rgb)
        _ = self._predict_keras_raw(self.mobilenet_model, dummy_rgb)
        _ = self._predict_keras_raw(self.efficientnet_model, dummy_rgb)
        print("Warm-up inference complete for all 3 models.")

    @staticmethod
    def _resolve_path(filename: str, base_dir: str) -> str:
        candidates = [
            filename,
            os.path.join(base_dir, filename),
            os.path.join(base_dir, "..", filename),
        ]
        for path in candidates:
            if os.path.exists(path):
                return os.path.abspath(path)
        raise FileNotFoundError(f"Model file '{filename}' not found. Checked: {candidates}")

    def _predict_yolo_raw(self, img_rgb: np.ndarray) -> tuple[np.ndarray, float]:
        """Runs YOLOv8n-cls on a 128x128 BGR numpy array and returns (probs_38, ms)."""
        resized_rgb = cv2.resize(img_rgb, (128, 128))
        bgr_img = cv2.cvtColor(resized_rgb, cv2.COLOR_RGB2BGR)

        start = time.perf_counter()
        results = self.yolo_model.predict(bgr_img, imgsz=128, verbose=False)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        probs_vec = results[0].probs.data.detach().cpu().numpy().astype(np.float64)
        return probs_vec, elapsed_ms

    def _predict_keras_raw(self, keras_model: Any, img_rgb: np.ndarray) -> tuple[np.ndarray, float]:
        """Runs a Keras model on a (1, 128, 128, 3) RGB float32 tensor (no manual rescaling)."""
        resized_rgb = cv2.resize(img_rgb, (128, 128))
        batch_input = np.expand_dims(resized_rgb.astype(np.float32), axis=0)

        start = time.perf_counter()
        preds = keras_model.predict(batch_input, verbose=0)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 2)

        probs_vec = np.asarray(preds[0], dtype=np.float64)
        return probs_vec, elapsed_ms

    def _format_prediction(self, probs_vec: np.ndarray, inference_time_ms: Optional[float] = None) -> Dict[str, Any]:
        """Formats a 38-class probability vector into predicted_class, confidence, and top3."""
        top1_idx = int(np.argmax(probs_vec))
        predicted_class = str(self.names[top1_idx])
        confidence = round(float(probs_vec[top1_idx]) * 100, 2)

        top3_indices = np.argsort(probs_vec)[::-1][:3]
        top3: List[Dict[str, Any]] = []
        for idx in top3_indices:
            c_idx = int(idx)
            top3.append({
                "class_idx": c_idx,
                "label": str(self.names[c_idx]),
                "confidence": round(float(probs_vec[c_idx]) * 100, 2),
            })

        result: Dict[str, Any] = {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "class_idx": top1_idx,
            "top3": top3,
        }
        if inference_time_ms is not None:
            result["inference_time_ms"] = inference_time_ms
        return result

    @staticmethod
    def _compute_agreement(labels: List[str]) -> str:
        unique_count = len(set(labels))
        if unique_count == 1:
            return "All 3 Agree"
        if unique_count == 2:
            return "2 of 3 Agree"
        return "All 3 Disagree"

    def predict(self, img_rgb: np.ndarray, model_mode: str = "yolov8n") -> Dict[str, Any]:
        """
        Runs inference in single-model mode ('yolov8n', 'mobilenetv2', 'efficientnetb0')
        or ensemble comparison mode ('all').
        """
        if img_rgb is None or img_rgb.size == 0:
            raise ValueError("Input image array is empty or None")

        if model_mode not in VALID_MODEL_MODES:
            raise ValueError(f"Invalid model_mode '{model_mode}'. Must be one of {VALID_MODEL_MODES}")

        if model_mode == "yolov8n":
            probs, ms = self._predict_yolo_raw(img_rgb)
            return {
                "model_mode": "yolov8n",
                **self._format_prediction(probs, ms),
            }

        if model_mode == "mobilenetv2":
            probs, ms = self._predict_keras_raw(self.mobilenet_model, img_rgb)
            return {
                "model_mode": "mobilenetv2",
                **self._format_prediction(probs, ms),
            }

        if model_mode == "efficientnetb0":
            probs, ms = self._predict_keras_raw(self.efficientnet_model, img_rgb)
            return {
                "model_mode": "efficientnetb0",
                **self._format_prediction(probs, ms),
            }

        # model_mode == "all": run all 3 models on the exact same degraded image
        yolo_probs, yolo_ms = self._predict_yolo_raw(img_rgb)
        mobilenet_probs, mobilenet_ms = self._predict_keras_raw(self.mobilenet_model, img_rgb)
        efficientnet_probs, efficientnet_ms = self._predict_keras_raw(self.efficientnet_model, img_rgb)

        yolo_res = self._format_prediction(yolo_probs, yolo_ms)
        mobilenet_res = self._format_prediction(mobilenet_probs, mobilenet_ms)
        efficientnet_res = self._format_prediction(efficientnet_probs, efficientnet_ms)

        # Average the 38-class softmax probability vectors
        ensemble_probs = (yolo_probs + mobilenet_probs + efficientnet_probs) / 3.0
        total_ms = round(yolo_ms + mobilenet_ms + efficientnet_ms, 2)
        ensemble_res = self._format_prediction(ensemble_probs, total_ms)
        ensemble_res["agreement"] = self._compute_agreement([
            yolo_res["predicted_class"],
            mobilenet_res["predicted_class"],
            efficientnet_res["predicted_class"],
        ])

        return {
            "model_mode": "all",
            "models": {
                "yolov8n": yolo_res,
                "mobilenetv2": mobilenet_res,
                "efficientnetb0": efficientnet_res,
            },
            "ensemble": ensemble_res,
        }
