import os
import sys
import torch
from PIL import Image

sys.path.insert(0, os.path.abspath('code/disaster_detection'))
from dataloaders.aider import squeeze_transforms
from model.squeeze_ernet import Squeeze_ErNET

m = torch.load('code/disaster_detection/weights/Squeeze-ernet.pt', map_location='cpu', weights_only=False)
m.eval()
classes = ['collapsed building', 'fire', 'flooded areas', 'normal', 'traffic incident']

found_images = {}
for root, dirs, files in os.walk('code'):
    if 'venv' in root or '.git' in root: continue
    for f in files:
        if f.lower().endswith(('.jpg', '.jpeg', '.png')) and not f.endswith('curve.png') and not f.endswith('matrix.png') and not f.endswith('plot.png'):
            p = os.path.join(root, f)
            try:
                im = Image.open(p).convert('RGB')
                t = squeeze_transforms(im).unsqueeze(0)
                with torch.no_grad():
                    out = m(t)
                    idx = out.argmax(1).item()
                    conf = out[0, idx].item() * 100
                    c_name = classes[idx]
                    if c_name not in found_images or conf > found_images[c_name][1]:
                        found_images[c_name] = (p, conf)
            except Exception:
                pass

print("\nBest images found per class for Squeeze-ernet.pt:")
for c in classes:
    if c in found_images:
        print(f"  Class: {c:<20} | Conf: {found_images[c][1]:5.1f}% | Path: {found_images[c][0]}")
    else:
        print(f"  Class: {c:<20} | None found")
