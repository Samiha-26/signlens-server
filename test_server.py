import unittest
import cv2
import numpy as np
from starlette.testclient import TestClient

from filters import (
    apply_low_light,
    apply_motion_blur,
    apply_sensor_noise,
    apply_degradations,
)
from model import SignModelEngine
from main import app
import main


class TestSignLensServer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        print("\n[Test Suite] Initializing SignModelEngine (3 models) for testing...")
        if main.sign_engine is None:
            main.sign_engine = SignModelEngine(
                yolo_path="best.pt",
                mobilenet_path="mobilenet_aug.keras",
                efficientnet_path="efficientnet_aug.keras",
            )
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

    def test_05_single_model_modes(self):
        """Verifies single-model inference for yolov8n, mobilenetv2, and efficientnetb0."""
        self.assertEqual(main.sign_engine.num_classes, 38)
        test_img = np.full((128, 128, 3), 160, dtype=np.uint8)

        for mode in ("yolov8n", "mobilenetv2", "efficientnetb0"):
            result = main.sign_engine.predict(test_img, model_mode=mode)
            self.assertEqual(result["model_mode"], mode)
            self.assertIn("predicted_class", result)
            self.assertIn("confidence", result)
            self.assertIn("top3", result)
            self.assertEqual(len(result["top3"]), 3)
            self.assertGreater(result["inference_time_ms"], 0)
            self.assertGreaterEqual(result["confidence"], 0.0)
            self.assertLessEqual(result["confidence"], 100.0)

    def test_06_all_models_ensemble_mode(self):
        """Verifies 'all' mode returns all 3 models plus averaged ensemble and agreement."""
        test_img = np.full((128, 128, 3), 160, dtype=np.uint8)
        result = main.sign_engine.predict(test_img, model_mode="all")

        self.assertEqual(result["model_mode"], "all")
        self.assertIn("models", result)
        for mode in ("yolov8n", "mobilenetv2", "efficientnetb0"):
            self.assertIn(mode, result["models"])
            self.assertEqual(len(result["models"][mode]["top3"]), 3)

        self.assertIn("ensemble", result)
        ens = result["ensemble"]
        self.assertIn("predicted_class", ens)
        self.assertIn("confidence", ens)
        self.assertEqual(len(ens["top3"]), 3)
        self.assertIn(ens["agreement"], ("All 3 Agree", "2 of 3 Agree", "All 3 Disagree"))

    def test_07_api_health_and_info(self):
        """Verifies /api/health and /api/info endpoints."""
        res_health = self.client.get("/api/health")
        self.assertEqual(res_health.status_code, 200)
        self.assertEqual(res_health.json()["status"], "healthy")

        res_info = self.client.get("/api/info")
        self.assertEqual(res_info.status_code, 200)
        data = res_info.json()
        self.assertEqual(data["num_classes"], 38)
        self.assertEqual(data["input_resolution"], "128x128")
        self.assertEqual(len(data["models"]), 3)

    def test_08_api_predict_single_and_all(self):
        """Verifies POST /api/predict with single model, all models, and invalid mode."""
        img = np.full((128, 128, 3), 180, dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", img)
        img_bytes = buf.tobytes()

        # Single mode (mobilenetv2)
        res_single = self.client.post(
            "/api/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
            data={
                "model_mode": "mobilenetv2",
                "low_light": "true",
                "motion_blur": "false",
                "sensor_noise": "false",
            },
        )
        self.assertEqual(res_single.status_code, 200)
        single_data = res_single.json()
        self.assertEqual(single_data["model_mode"], "mobilenetv2")
        self.assertIn("predicted_class", single_data)
        self.assertTrue(single_data["degraded_image"].startswith("data:image/jpeg;base64,"))
        self.assertTrue(single_data["applied_filters"]["low_light"])

        # All models mode via /predict alias
        res_all = self.client.post(
            "/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
            data={
                "model_mode": "all",
                "low_light": "true",
                "motion_blur": "true",
                "sensor_noise": "true",
            },
        )
        self.assertEqual(res_all.status_code, 200)
        all_data = res_all.json()
        self.assertEqual(all_data["model_mode"], "all")
        self.assertIn("ensemble", all_data)
        self.assertIn("models", all_data)

        # Invalid mode
        res_bad = self.client.post(
            "/api/predict",
            files={"file": ("test.jpg", img_bytes, "image/jpeg")},
            data={"model_mode": "invalid_model"},
        )
        self.assertEqual(res_bad.status_code, 400)

    def test_09_api_samples(self):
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
