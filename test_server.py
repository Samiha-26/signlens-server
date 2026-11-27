import os
import io
import unittest
import cv2
import numpy as np
from starlette.testclient import TestClient

from filters import (
    apply_low_light,
    apply_motion_blur,
    apply_sensor_noise,
    apply_degradations
)
from model import SignModel
from main import app
import main

class TestSignLensServer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        print("\n[Test Suite] Initializing SignModel for testing...")
        if main.sign_model is None:
            main.sign_model = SignModel("best.pt")
        cls.client = TestClient(app)

    def test_01_low_light_filter(self):
        """Verifies that low light filter reduces mean pixel brightness by ~50%."""
        img = np.full((128, 128, 3), 200, dtype=np.uint8)
        degraded = apply_low_light(img)
        self.assertEqual(degraded.shape, (128, 128, 3))
        self.assertEqual(degraded.dtype, np.uint8)
        self.assertTrue(np.isclose(degraded.mean(), 100.0, atol=1.0))

    def test_02_motion_blur_filter(self):
        """Verifies spatial downsampling and resizing preservation."""
        img = np.zeros((128, 128, 3), dtype=np.uint8)
        img[::2, ::2] = 255
        blurred = apply_motion_blur(img)
        self.assertEqual(blurred.shape, (128, 128, 3))
        self.assertEqual(blurred.dtype, np.uint8)
        self.assertFalse(np.array_equal(img, blurred))

    def test_03_sensor_noise_filter(self):
        """Verifies Gaussian noise injection and range boundary clipping."""
        img = np.full((128, 128, 3), 128, dtype=np.uint8)
        noisy = apply_sensor_noise(img)
        self.assertEqual(noisy.shape, (128, 128, 3))
        self.assertEqual(noisy.dtype, np.uint8)
        self.assertGreaterEqual(noisy.min(), 0)
        self.assertLessEqual(noisy.max(), 255)
        self.assertFalse(np.array_equal(img, noisy))

    def test_04_combined_degradations(self):
        """Verifies sequential combination of all three stress conditions."""
        img = np.full((128, 128, 3), 150, dtype=np.uint8)
        combined = apply_degradations(img, low_light=True, motion_blur=True, sensor_noise=True)
        self.assertEqual(combined.shape, (128, 128, 3))
        self.assertEqual(combined.dtype, np.uint8)

    def test_05_sign_model_inference(self):
        """Verifies model prediction output contract and latency measurement."""
        self.assertEqual(main.sign_model.num_classes, 38)
        test_img = np.full((128, 128, 3), 160, dtype=np.uint8)
        result = main.sign_model.predict(test_img)
        
        self.assertIn("top1_label", result)
        self.assertIn("top1_confidence", result)
        self.assertIn("top5", result)
        self.assertEqual(len(result["top5"]), 5)
        self.assertIn("inference_time_ms", result)
        self.assertGreater(result["inference_time_ms"], 0)
        self.assertGreaterEqual(result["top1_confidence"], 0.0)
        self.assertLessEqual(result["top1_confidence"], 100.0)

    def test_06_api_health_and_info(self):
        """Verifies /api/health and /api/info endpoints."""
        res_health = self.client.get("/api/health")
        self.assertEqual(res_health.status_code, 200)
        self.assertEqual(res_health.json()["status"], "healthy")
        
        res_info = self.client.get("/api/info")
        self.assertEqual(res_info.status_code, 200)
        data = res_info.json()
        self.assertEqual(data["num_classes"], 38)
        self.assertEqual(data["input_resolution"], "128x128")

    def test_07_api_predict_clean_and_stressed(self):
        """Verifies POST /api/predict with clean image and stressed image flags."""
        img = np.full((128, 128, 3), 180, dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", img)
        img_bytes = buf.tobytes()

        # Clean prediction
        res_clean = self.client.post(
            "/api/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
            data={"low_light": "false", "motion_blur": "false", "sensor_noise": "false"}
        )
        self.assertEqual(res_clean.status_code, 200)
        clean_data = res_clean.json()
        self.assertIn("top1_label", clean_data)
        self.assertIn("degraded_image", clean_data)
        self.assertTrue(clean_data["degraded_image"].startswith("data:image/jpeg;base64,"))

        # Stressed prediction
        res_stressed = self.client.post(
            "/api/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
            data={"low_light": "true", "motion_blur": "true", "sensor_noise": "true"}
        )
        self.assertEqual(res_stressed.status_code, 200)
        stressed_data = res_stressed.json()
        self.assertTrue(stressed_data["applied_filters"]["low_light"])
        self.assertTrue(stressed_data["applied_filters"]["motion_blur"])
        self.assertTrue(stressed_data["applied_filters"]["sensor_noise"])

    def test_08_api_samples(self):
        """Verifies /api/samples list and static image fetching."""
        res = self.client.get("/api/samples")
        self.assertEqual(res.status_code, 200)
        samples = res.json()
        self.assertGreater(len(samples), 0)
        first_url = samples[0]["url"]
        
        res_img = self.client.get(first_url)
        self.assertEqual(res_img.status_code, 200)
        self.assertGreater(len(res_img.content), 0)

if __name__ == "__main__":
    unittest.main(verbosity=2)
