import os
import io
import base64
from contextlib import asynccontextmanager
from typing import Optional, Dict, Any, List
import cv2
import numpy as np
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from model import SignModel
from filters import apply_degradations

# Global model reference
sign_model: Optional[SignModel] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes YOLOv8n-cls model on server startup and releases on shutdown."""
    global sign_model
    print("Initializing SignLens inference engine...")
    try:
        sign_model = SignModel("best.pt")
        print("Model initialized successfully.")
    except Exception as e:
        print(f"Warning: Failed to load model on startup: {e}")
    yield
    print("Shutting down SignLens server...")

app = FastAPI(
    title="SignLens AI Engine",
    description="Real-Time Sign Language Recognition API with Environmental Stress Simulation",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for local client development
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
        "version": "1.0.0"
    }

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": sign_model is not None
    }

@app.get("/api/info")
def get_model_info():
    """Returns model architecture parameters, input resolution, and class index mapping."""
    if not sign_model:
        raise HTTPException(status_code=503, detail="Classification model is not initialized")

    return {
        "model_name": "Augmented YOLOv8n-cls",
        "task": "Image Classification",
        "input_resolution": "128x128",
        "input_channels": "RGB (Converted to BGR for predict)",
        "num_classes": sign_model.num_classes,
        "classes": sign_model.names,
        "supported_stresses": [
            {"id": "low_light", "name": "Low-Light", "description": "50% Luminance Reduction (0.5x)"},
            {"id": "motion_blur", "name": "Motion Blur", "description": "32x32 Spatial Downsampling"},
            {"id": "sensor_noise", "name": "Sensor Noise", "description": "Gaussian Noise (std=25.5)"}
        ],
        "status": "ready"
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
                "url": f"/api/samples/{f}"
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
async def predict_sign(
    file: UploadFile = File(...),
    low_light: bool = Form(False),
    motion_blur: bool = Form(False),
    sensor_noise: bool = Form(False),
):
    """
    Classifies a hand sign image under specified environmental degradation stress.
    Applies real-time degradation pipeline and returns Top-1 & Top-5 predictions
    along with the base64-encoded degraded input image for side-by-side comparison.
    """
    if not sign_model:
        raise HTTPException(status_code=503, detail="Classification model is not initialized")

    # Read uploaded image bytes
    try:
        contents = await file.read()
        pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
        img_rgb = np.array(pil_img)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image file: {str(e)}")

    # Apply degradation filters sequentially as requested
    degraded_rgb = apply_degradations(
        img_rgb,
        low_light=low_light,
        motion_blur=motion_blur,
        sensor_noise=sensor_noise
    )

    # Encode degraded version for frontend side-by-side visualization
    degraded_b64 = encode_img_to_base64_jpeg(degraded_rgb)

    # Execute classification inference (imgsz=128)
    prediction = sign_model.predict(degraded_rgb)

    return {
        "top1_label": prediction["top1_label"],
        "top1_confidence": prediction["top1_confidence"],
        "top1_idx": prediction["top1_idx"],
        "top5": prediction["top5"],
        "inference_time_ms": prediction["inference_time_ms"],
        "degraded_image": degraded_b64,
        "applied_filters": {
            "low_light": low_light,
            "motion_blur": motion_blur,
            "sensor_noise": sensor_noise,
        }
    }
