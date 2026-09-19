import cv2
import glob
import os
import sys
from pathlib import Path

# Add project root to sys.path to allow imports
project_root = Path('D:/1sustech/github_projects/electronic/EE318_Tennis_Trajectory')
sys.path.insert(0, str(project_root))

from src.tracknet_detector import TrackNetDetector

model_path = str(project_root / 'models' / 'tracknet.onnx')
img_dir = str(project_root / 'data' / 'Dataset' / 'game1' / 'Clip1')
output_path = str(project_root / 'data' / 'test_output.mp4')

print(f"Loading detector from {model_path}...")
try:
    detector = TrackNetDetector(model_path=model_path, device='cpu')
    print("Detector loaded successfully.")
except Exception as e:
    print(f"Failed to load detector: {e}")
    sys.exit(1)

images = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
if not images:
    print('No images found!')
    sys.exit(1)

# Get frame dimensions
first_frame = cv2.imread(images[0])
h, w = first_frame.shape[:2]

# Setup VideoWriter
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter(output_path, fourcc, 30.0, (w, h))

print(f'Processing {len(images)} frames...')
for i, img_path in enumerate(images):
    frame = cv2.imread(img_path)
    x, y = detector.process_frame(frame)
    
    if x is not None and y is not None:
        cv2.circle(frame, (int(x), int(y)), 10, (0, 165, 255), -1)
        cv2.putText(frame, f'Ball: ({int(x)}, {int(y)})', (int(x)+15, int(y)-15), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                    
    out.write(frame)
    if i % 50 == 0:
        print(f'Processed {i}/{len(images)} frames...')

out.release()
print(f'Done! Saved to {output_path}')

