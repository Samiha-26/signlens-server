import os
import io
import base64
from contextlib import asynccontextmanager
from typing import Optional
import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from model import SignModelEngine, VALID_MODEL_MODES
from filters import apply_degradations

# Global multi-model inference engine
sign_engine: Optional[SignModelEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes YOLOv8n-cls, MobileNetV2, and EfficientNetB0 once at server startup."""
    global sign_engine
    print("Initializing SignLens multi-model inference engine...")
    try:
        sign_engine = SignModelEngine(
            yolo_path="best.pt",
            mobilenet_path="mobilenet_aug.keras",
            efficientnet_path="efficientnet_aug.keras",
        )
        print("All 3 models initialized successfully.")
    except Exception as e:
        print(f"Warning: Failed to load models on startup: {e}")
    yield
    print("Shutting down SignLens server...")


app = FastAPI(
    title="SignLens AI Engine",
    description="Bangla Sign Language Recognition API supporting YOLOv8n-cls, MobileNetV2, EfficientNetB0, and Ensemble mode.",
    version="2.0.0",
    lifespan=lifespan,
)

# Enable CORS for local & deployed clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def encode_img_to_base64_jpeg(img_rgb: np.ndarray, quality: int = 90) -> str:
    """Encodes an RGB NumPy array to a base64 JPEG data URL."""
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    success, buffer = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not success:
        raise ValueError("Failed to encode image to JPEG format")
    b64_str = base64.b64encode(buffer).decode("utf-8")
    return f"data:image/jpeg;base64,{b64_str}"


@app.get("/")
def root():
    return {
        "service": "SignLens AI Engine",
        "status": "online",
        "version": "2.0.0",
    }


@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": sign_engine is not None,
    }


@app.get("/api/info")
def get_model_info():
    """Returns loaded model architectures, input resolution, and 38-class index mapping."""
    if not sign_engine:
        raise HTTPException(status_code=503, detail="Inference engine is not initialized")

    return {
        "models": [
            {"id": "yolov8n", "name": "YOLOv8n-cls", "framework": "Ultralytics", "weights": "best.pt"},
            {"id": "mobilenetv2", "name": "MobileNetV2", "framework": "TensorFlow/Keras", "weights": "mobilenet_aug.keras"},
            {"id": "efficientnetb0", "name": "EfficientNetB0", "framework": "TensorFlow/Keras", "weights": "efficientnet_aug.keras"},
        ],
        "task": "Image Classification",
        "input_resolution": "128x128",
        "num_classes": sign_engine.num_classes,
        "classes": sign_engine.names,
        "supported_stresses": [
            {"id": "low_light", "name": "Low-Light", "description": "50% Luminance Reduction (0.5x)"},
            {"id": "motion_blur", "name": "Motion Blur", "description": "32x32 Spatial Downsampling"},
            {"id": "sensor_noise", "name": "Sensor Noise", "description": "Gaussian Noise (std=25.5)"},
        ],
        "status": "ready",
    }


@app.get("/api/samples")
def list_sample_signs():
    """Returns bundled sample signs for 1-click test demonstrations."""
    samples_dir = os.path.join(os.path.dirname(__file__), "samples")
    if not os.path.exists(samples_dir):
        return []

    items = []
    for f in sorted(os.listdir(samples_dir)):
        if f.lower().endswith((".jpg", ".jpeg", ".png")):
            name = f.split(".")[0].replace("_", " ").title()
            items.append({
                "id": f.split(".")[0],
                "name": name,
                "filename": f,
                "url": f"/api/samples/{f}",
            })
    return items


@app.get("/api/samples/{filename}")
def get_sample_image(filename: str):
    """Serves a static sample image."""
    samples_dir = os.path.join(os.path.dirname(__file__), "samples")
    file_path = os.path.join(samples_dir, filename)
    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Sample sign image not found")
    return FileResponse(file_path, media_type="image/jpeg")


@app.post("/api/predict")
@app.post("/predict")
async def predict_sign(
    file: UploadFile = File(...),
    model_mode: str = Form("yolov8n"),
    low_light: bool = Form(False),
    motion_blur: bool = Form(False),
    sensor_noise: bool = Form(False),
):
    """
    Classifies a Bangla Sign Language hand sign image under optional stress filters.
    Supports model_mode: 'yolov8n', 'mobilenetv2', 'efficientnetb0', or 'all' (ensemble).
    """
    if not sign_engine:
        raise HTTPException(status_code=503, detail="Inference engine is not initialized")

    if model_mode not in VALID_MODEL_MODES:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid model_mode '{model_mode}'. Must be one of: {', '.join(VALID_MODEL_MODES)}",
        )

    try:
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        img_rgb = np.array(pil_img)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")

    # Apply selected stress filters once before running inference
    degraded_rgb = apply_degradations(
        img_rgb,
        low_light=low_light,
        motion_blur=motion_blur,
        sensor_noise=sensor_noise,
    )

    degraded_b64 = encode_img_to_base64_jpeg(degraded_rgb)
    prediction = sign_engine.predict(degraded_rgb, model_mode=model_mode)

    return {
        **prediction,
        "degraded_image": degraded_b64,
        "applied_filters": {
            "low_light": low_light,
            "motion_blur": motion_blur,
            "sensor_noise": sensor_noise,
        },
    }
