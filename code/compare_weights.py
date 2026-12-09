import os
import sys
import torch
from PIL import Image

sys.path.insert(0, os.path.abspath('code/disaster_detection'))
from dataloaders.aider import squeeze_transforms, aider_transforms
from model.ernet import ErNET
from model.squeeze_ernet import Squeeze_ErNET

weights = [f for f in os.listdir('code/disaster_detection/weights') if f.endswith('.pt')]
classes = ['collapsed building', 'fire', 'flooded areas', 'normal', 'traffic incident']

img_paths = {
    'flood': 'demo_presets/flood_sample.jpg',
    'fire': 'demo_presets/fire_sample.jpg',
    'collapse': 'demo_presets/collapse_sample.jpg',
    'traffic': 'demo_presets/traffic_sample.jpg',
    'normal': 'demo_presets/normal_sample.jpg'
}

print(f"{'Weight file':<35} | Predictions")
print("-" * 75)
for w in sorted(weights):
    try:
        w_path = os.path.join('code/disaster_detection/weights', w)
        ck = torch.load(w_path, map_location='cpu', weights_only=False)
        is_ernet = 'ernet.pt' in w.lower() and 'squeeze' not in w.lower()
        if isinstance(ck, torch.nn.Module):
            model = ck
        else:
            model = ErNET() if is_ernet else Squeeze_ErNET()
            if isinstance(ck, dict) and 'model_state_dict' in ck:
                model.load_state_dict(ck['model_state_dict'])
            else:
                model.load_state_dict(ck)
        model.eval()
        
        trans = aider_transforms if is_ernet else squeeze_transforms
        preds = []
        for name, p in img_paths.items():
            im = Image.open(p).convert('RGB')
            t = trans(im).unsqueeze(0)
            with torch.no_grad():
                out = model(t)
                prob = torch.softmax(out, dim=1)[0]
                idx = prob.argmax().item()
                conf = prob[idx].item() * 100
                preds.append(f"{name}:{classes[idx][:4]}({conf:.0f}%)")
        res_str = " | ".join(preds)
        print(f"{w:<35} | {res_str}")
    except Exception as e:
        print(f"{w:<35} | Error: {e}")
