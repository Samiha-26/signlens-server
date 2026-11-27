import os
import time
from typing import Dict, List, Any, Optional
import cv2
import numpy as np
from ultralytics import YOLO

class SignModel:
    """
    Wrapper for the trained Augmented YOLOv8n-cls (Image Classification) model.
    Enforces imgsz=128, RGB-to-BGR color channel conversion, Top-1 and Top-5
    probability extraction, and millisecond latency benchmarking.
    """

    def __init__(self, model_filename: str = "best.pt"):
        # Search candidate locations for best.pt
        candidates = [
            model_filename,
            os.path.join(os.path.dirname(__file__), model_filename),
            os.path.join(os.path.dirname(__file__), "..", model_filename),
            os.path.join("..", model_filename),
        ]
        
        resolved_path: Optional[str] = None
        for path in candidates:
            if os.path.exists(path):
                resolved_path = os.path.abspath(path)
                break

        if not resolved_path:
            raise FileNotFoundError(
                f"Model weights '{model_filename}' not found. Checked: {candidates}"
            )

        print(f"Loading Augmented YOLOv8n-cls weights from: {resolved_path}")
        self.model = YOLO(resolved_path)
        self.names = self.model.names
        self.num_classes = len(self.names)
        print(f"Model successfully loaded: {self.num_classes} classes configured.")

        # Warm-up inference to avoid cold-start latency during defense demo
        dummy = np.zeros((128, 128, 3), dtype=np.uint8)
        _ = self.model.predict(dummy, imgsz=128, verbose=False)
        print("Warm-up inference complete. Model ready for live input.")

    def predict(self, img_rgb: np.ndarray) -> Dict[str, Any]:
        """
        Runs image classification inference on an RGB image.
        Converts RGB to BGR as required by YOLO NumPy interface.
        """
        if img_rgb is None or img_rgb.size == 0:
            raise ValueError("Input image array is empty or None")

        # Color channel conversion: RGB to BGR for cv2/YOLO
        bgr_img = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

        # Precise inference timing
        start_time = time.perf_counter()
        results = self.model.predict(bgr_img, imgsz=128, verbose=False)
        inference_time_ms = round((time.perf_counter() - start_time) * 1000, 2)

        probs = results[0].probs
        top1_idx = int(probs.top1)
        top1_label = str(self.names[top1_idx])
        top1_conf = round(float(probs.top1conf.item()) * 100, 2)

        # Extract Top-5 predictions
        top5: List[Dict[str, Any]] = []
        for idx, conf in zip(probs.top5, probs.top5conf):
            c_idx = int(idx)
            top5.append({
                "class_idx": c_idx,
                "label": str(self.names[c_idx]),
                "confidence": round(float(conf.item()) * 100, 2),
            })

        return {
            "top1_label": top1_label,
            "top1_confidence": top1_conf,
            "top1_idx": top1_idx,
            "top5": top5,
            "inference_time_ms": inference_time_ms,
        }
