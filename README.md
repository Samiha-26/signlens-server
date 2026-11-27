# SignLens — AI Inference Server

High-performance real-time inference server for sign language classification using an Augmented **YOLOv8n-cls** deep learning model. Built with **FastAPI**, **Ultralytics**, **OpenCV**, and **PyTorch**, featuring an integrated environmental degradation simulation pipeline.

---

## 🔬 Model & Architecture Specifications

| Parameter | Specification | Details |
| :--- | :--- | :--- |
| **Model Architecture** | YOLOv8n-cls | Lightweight convolutional neural network tailored for high-throughput classification |
| **Task Type** | Image Classification | Single-label classification across 38 distinct sign classes (no bounding box overhead) |
| **Input Resolution** | `128 × 128` pixels | Downscaled RGB tensor converted to BGR format for model evaluation |
| **Class Inventory** | 38 Classes | Numerically indexed vocabulary of hand signs |
| **Weights File** | `best.pt` | Trained on augmented hand sign dataset |
| **Average Latency** | ~6.8 ms (CPU) | High-throughput edge capability (>140 FPS) |

---

## 🌪️ Environmental Degradation Pipeline

To evaluate model resilience under adverse conditions, the server provides real-time degradation filters:

1. **Low-Light Exposure Simulation:**
   ```python
   def apply_low_light(img_rgb: np.ndarray) -> np.ndarray:
       """Reduces luminance by 50%."""
       return np.clip(img_rgb.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)
   ```

2. **Severe Motion Blur Simulation:**
   ```python
   def apply_motion_blur(img_rgb: np.ndarray) -> np.ndarray:
       """Simulates optical motion blur via 32x32 spatial downsampling."""
       h, w = img_rgb.shape[:2]
       small = cv2.resize(img_rgb, (32, 32))
       return cv2.resize(small, (w, h))
   ```

3. **Gaussian Sensor Noise Simulation:**
   ```python
   def apply_sensor_noise(img_rgb: np.ndarray) -> np.ndarray:
       """Injects Gaussian camera sensor noise (mean=0, std=25.5)."""
       noise = np.random.normal(0.0, 25.5, img_rgb.shape).astype(np.float32)
       return np.clip(img_rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)
   ```

---

## 🚀 Getting Started

### 1. Prerequisites
- Python 3.10+ (Recommended: Python 3.11)
- Git

### 2. Environment Setup
```bash
# Clone the repository
git clone https://github.com/Samiha-26/signlens-server.git
cd signlens-server

# Create virtual environment
python -m venv .venv

# Activate virtual environment
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Run Automated Tests
```bash
python test_server.py
```

### 4. Start the Inference Server
```bash
python -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
```

Once running, access the interactive API docs at:
- **Swagger UI:** [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)
- **ReDoc:** [http://127.0.0.1:8000/redoc](http://127.0.0.1:8000/redoc)

---

## 📡 API Reference

### `POST /api/predict`
Executes classification with optional degradation filters.
- **Form Data:**
  - `file`: Image binary (`.jpg`, `.jpeg`, `.png`)
  - `low_light`: `boolean` (default: `false`)
  - `motion_blur`: `boolean` (default: `false`)
  - `sensor_noise`: `boolean` (default: `false`)
- **Response:**
  ```json
  {
    "top1_label": "23",
    "top1_confidence": 96.42,
    "top1_idx": 16,
    "top5": [
      { "class_idx": 16, "label": "23", "confidence": 96.42 },
      { "class_idx": 13, "label": "20", "confidence": 1.82 },
      ...
    ],
    "inference_time_ms": 6.84,
    "degraded_image": "data:image/jpeg;base64,...",
    "applied_filters": {
      "low_light": true,
      "motion_blur": false,
      "sensor_noise": false
    }
  }
  ```

### `GET /api/info`
Returns model architecture, input resolution, and 38-class index mapping.

### `GET /api/samples`
Returns preset sample hand signs for 1-click test demonstrations.

### `GET /api/health`
Health check verifying model readiness and service availability.
