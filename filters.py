import cv2
import numpy as np

def apply_low_light(img_rgb: np.ndarray) -> np.ndarray:
    """Reduces brightness by 50%."""
    return np.clip(img_rgb.astype(np.float32) * 0.5, 0, 255).astype(np.uint8)

def apply_motion_blur(img_rgb: np.ndarray) -> np.ndarray:
    """Simulates severe motion blur / detail loss via 32x32 downsampling."""
    h, w = img_rgb.shape[:2]
    small = cv2.resize(img_rgb, (32, 32))
    return cv2.resize(small, (w, h))

def apply_sensor_noise(img_rgb: np.ndarray) -> np.ndarray:
    """Adds Gaussian sensor noise (mean=0, std=25.5)."""
    noise = np.random.normal(0.0, 25.5, img_rgb.shape).astype(np.float32)
    return np.clip(img_rgb.astype(np.float32) + noise, 0, 255).astype(np.uint8)

def apply_degradations(
    img_rgb: np.ndarray,
    low_light: bool = False,
    motion_blur: bool = False,
    sensor_noise: bool = False
) -> np.ndarray:
    """
    Applies selected camera degradation filters in sequence.
    Can be used individually or combined to simulate severe environmental stress.
    """
    out = img_rgb.copy()
    if low_light:
        out = apply_low_light(out)
    if motion_blur:
        out = apply_motion_blur(out)
    if sensor_noise:
        out = apply_sensor_noise(out)
    return out
