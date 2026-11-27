import cv2
import numpy as np
from filters import apply_low_light, apply_motion_blur, apply_sensor_noise, apply_degradations

def create_synthetic_hand_sign():
    """Generates a test image resembling a hand silhouette on neutral background."""
    img = np.full((256, 256, 3), 220, dtype=np.uint8) # light background
    # Draw palm
    cv2.circle(img, (128, 140), 55, (75, 120, 190), -1)
    # Draw fingers
    cv2.line(img, (100, 130), (90, 50), (75, 120, 190), 16)
    cv2.line(img, (120, 120), (120, 35), (75, 120, 190), 16)
    cv2.line(img, (140, 120), (145, 40), (75, 120, 190), 16)
    cv2.line(img, (160, 130), (170, 60), (75, 120, 190), 15)
    # Thumb
    cv2.line(img, (85, 160), (55, 130), (75, 120, 190), 16)
    # Add text label
    cv2.putText(img, "TEST SIGN", (55, 235), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2)
    return img

def main():
    print("Generating visual test image...")
    orig = create_synthetic_hand_sign()
    
    low_light = apply_low_light(orig)
    blur = apply_motion_blur(orig)
    noise = apply_sensor_noise(orig)
    combined = apply_degradations(orig, low_light=True, motion_blur=True, sensor_noise=True)

    # Label each image
    def add_tag(img, text):
        out = img.copy()
        cv2.rectangle(out, (0, 0), (256, 28), (0, 0, 0), -1)
        cv2.putText(out, text, (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        return out

    row1 = np.hstack([add_tag(orig, "1. Clean Original"), add_tag(low_light, "2. Low Light (50%)")])
    row2 = np.hstack([add_tag(blur, "3. Motion Blur (32x32)"), add_tag(noise, "4. Sensor Noise (s=25.5)")])
    row3 = np.hstack([add_tag(combined, "5. Combined (All 3)"), np.full_like(orig, 255)]) # blank cell
    
    grid = np.vstack([row1, row2, row3])
    output_path = "filters_demo_preview.jpg"
    cv2.imwrite(output_path, cv2.cvtColor(grid, cv2.COLOR_RGB2BGR))
    print(f"Success! Visual grid saved to: {output_path}")

if __name__ == "__main__":
    main()
