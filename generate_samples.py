import os
import cv2
import numpy as np

def generate_sample_signs():
    os.makedirs("samples", exist_ok=True)
    
    samples_data = [
        {"filename": "sign_23.jpg", "label": "Sign 23", "fingers": [1, 1, 1, 0, 0]},
        {"filename": "sign_04.jpg", "label": "Sign 04", "fingers": [0, 1, 1, 1, 1]},
        {"filename": "sign_15.jpg", "label": "Sign 15", "fingers": [1, 0, 0, 0, 0]},
        {"filename": "sign_32.jpg", "label": "Sign 32", "fingers": [1, 1, 0, 0, 0]},
    ]
    
    for s in samples_data:
        # 128x128 standard input canvas
        img = np.full((128, 128, 3), 235, dtype=np.uint8) # clean light background
        
        # Draw palm
        cv2.circle(img, (64, 75), 26, (60, 105, 175), -1)
        
        # Draw fingers according to configuration
        fingers = s["fingers"]
        tip_x = [38, 51, 64, 77, 90]
        tip_y = [42, 24, 20, 26, 44]
        for i, up in enumerate(fingers):
            if up:
                cv2.line(img, (tip_x[i], 70), (tip_x[i], tip_y[i]), (60, 105, 175), 7)
            else:
                cv2.circle(img, (tip_x[i], 65), 5, (50, 95, 160), -1)
                
        # Subtle gradient / shadow
        cv2.ellipse(img, (64, 118), (35, 8), 0, 0, 360, (215, 215, 215), -1)
        
        path = os.path.join("samples", s["filename"])
        cv2.imwrite(path, cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print(f"Created sample sign: {path}")

if __name__ == "__main__":
    generate_sample_signs()
