import os
from contextlib import asynccontextmanager
from typing import Optional
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from model import SignModel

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
