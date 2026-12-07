FROM python:3.11-slim

WORKDIR /app

# Install system dependencies required by OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Ensure Ultralytics writes settings to a writable directory in containers
ENV YOLO_CONFIG_DIR=/tmp/Ultralytics
ENV PYTHONUNBUFFERED=1

# Install CPU-optimized PyTorch first to keep image size small
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Install remaining backend dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code, sample images, and model weights
COPY main.py model.py filters.py ./
COPY samples/ ./samples/
COPY best.pt mobilenet_aug.keras efficientnet_aug.keras ./

# Default port 7860 (Hugging Face Spaces), overridable via $PORT (Railway/Render)
EXPOSE 7860

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
