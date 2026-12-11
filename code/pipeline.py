import os
import sys
import tempfile
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import time
from pathlib import Path
from typing import Dict, Any, List, Tuple
import numpy as np
import cv2
from PIL import Image
import torch
from torchvision import transforms

# Setup paths for models
ROOT_DIR = Path(__file__).resolve().parent.parent
DISASTER_DIR = ROOT_DIR / "code" / "disaster_detection"
TORCHVISION_CACHE_DIR = ROOT_DIR / "code" / "victim_localization" / "torchvision_cache"
CLIP_CACHE_DIR = DISASTER_DIR / "clip_cache"
os.environ.setdefault("TORCH_HOME", str(TORCHVISION_CACHE_DIR))
os.environ.setdefault("HF_HOME", str(CLIP_CACHE_DIR))

# Add disaster classification directory to sys.path
if str(DISASTER_DIR) not in sys.path:
    sys.path.insert(0, str(DISASTER_DIR))

import open_clip
from torchvision.models.detection import (
    fasterrcnn_mobilenet_v3_large_fpn,
    FasterRCNN_MobileNet_V3_Large_FPN_Weights,
)
from torchvision.transforms import functional as TF


class DisasterInferenceEngine:
    """
    Unified Inference & Tactical Scene Reasoner Engine:
    - Squeeze-ErNET: Disaster Classification across 5 categories
    - Faster R-CNN MobileNetV3-FPN (TorchVision COCO): Multi-Class Object Localization
    - Scene Reasoner: Context-aware severity scoring & tactical dispatch
    """

    DISASTER_CLASSES = [
        'collapsed building',
        'fire',
        'flooded areas',
        'normal',
        'traffic incident'
    ]

    CLIP_PROMPTS = {
        'collapsed building': [
            'an earthquake disaster photo of a collapsed building and rubble debris',
            'survivors and rescue workers sitting among earthquake rubble and destroyed concrete buildings',
            'a damaged destroyed building structure turned into concrete rubble',
            'structural building collapse disaster scene with debris and ruins',
        ],
        'fire': [
            'a wildfire or building fire with bright flames and thick smoke',
            'an active fire disaster burning buildings or forest with orange flames',
            'firefighters and smoke in an active fire emergency',
            'an aerial view of burning wildfire flames and smoke plumes',
        ],
        'flooded areas': [
            'a severe flood disaster with submerged streets and muddy floodwater',
            'people wading or rescuing victims in deep floodwater on a flooded street',
            'vehicles and cars driving or stranded in deep floodwater on a flooded street',
            'an aerial view of a flooded city neighborhood underwater',
        ],
        'normal': [
            'a normal everyday peaceful outdoor street, park, or farm scene with no disaster',
            'an indoor home room, office, or bedroom with a person in front of a webcam and no disaster',
            'a portrait or casual webcam photo of a person sitting indoors with no emergency',
            'an aerial view of pedestrians walking on a peaceful city plaza and parked cars with no disaster',
            'people walking calmly or animals grazing in a peaceful safe environment',
            'a calm residential neighborhood, interior room, or grassy field with no fire flood or collapse',
        ],
        'traffic incident': [
            'a highway car crash, vehicle collision, or multi-car traffic accident on a dry road',
            'heavy highway traffic congestion or bumper-to-bumper vehicles on a dry expressway',
            'damaged vehicles and emergency response at a dry road traffic collision',
            'an aerial view of a congested multi-lane highway traffic jam with wrecked or stopped cars',
        ],
    }

    ANIMAL_CLASSES = {'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe'}
    VEHICLE_CLASSES = {'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat'}
    EQUIPMENT_CLASSES = {'backpack', 'umbrella', 'handbag', 'suitcase', 'traffic light', 'fire hydrant', 'stop sign', 'bench'}

    def __init__(self, 
                 classifier_weights: str = None, 
                 detector_weights: str = None,
                 coco_weights: str = None,
                 device: str = 'cpu'):
        self.device = torch.device(device)
        
        # Default weights paths
        if classifier_weights is None:
            self.classifier_weights = str(DISASTER_DIR / "weights" / "Squeeze-ernet.pt")
        else:
            self.classifier_weights = classifier_weights

        # Preprocessing transforms for Squeeze-ErNET (140x140 input)
        self.classifier_transform = transforms.Compose([
            transforms.Resize(int(140 * 1.14)),  # ~159
            transforms.CenterCrop(140),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        self.classifier = None
        self.clip_model = None
        self.clip_preprocess = None
        self.clip_text_features = None
        self.detector = None
        self.coco_names = []
        
        self.load_models()

    def load_models(self):
        """Loads Squeeze-ErNET, OpenCLIP ViT-B-32 semantic classifier, and TorchVision Faster R-CNN MobileNetV3-FPN detector into memory."""
        print(f"[Pipeline] Loading Squeeze-ErNET from {self.classifier_weights}...")
        checkpoint = torch.load(self.classifier_weights, map_location=self.device, weights_only=False)
        if isinstance(checkpoint, torch.nn.Module):
            self.classifier = checkpoint
        elif isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            from model.squeeze_ernet import Squeeze_ErNET
            self.classifier = Squeeze_ErNET()
            self.classifier.load_state_dict(checkpoint['model_state_dict'])
        else:
            from model.squeeze_ernet import Squeeze_ErNET
            self.classifier = Squeeze_ErNET()
            self.classifier.load_state_dict(checkpoint)

        self.classifier.to(self.device)
        self.classifier.eval()

        print("[Pipeline] Loading TorchVision Faster R-CNN MobileNetV3-FPN (COCO) detector...")
        weights = FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT
        self.coco_names = weights.meta.get("categories", [])
        self.detector = fasterrcnn_mobilenet_v3_large_fpn(weights=weights)
        self.detector.to(self.device)
        self.detector.eval()

        print("[Pipeline] Loading OpenCLIP ViT-B-32 semantic disaster classifier...")
        CLIP_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        try:
            self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
                'ViT-B-32-quickgelu', pretrained='openai', device=self.device
            )
            clip_tokenizer = open_clip.get_tokenizer('ViT-B-32-quickgelu')
        except Exception:
            self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
                'ViT-B-32', pretrained='openai', device=self.device
            )
            clip_tokenizer = open_clip.get_tokenizer('ViT-B-32')
        self.clip_model.eval()

        with torch.no_grad():
            class_embeddings = []
            for cls_name in self.DISASTER_CLASSES:
                tokens = clip_tokenizer(self.CLIP_PROMPTS[cls_name]).to(self.device)
                text_feat = self.clip_model.encode_text(tokens)
                text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
                mean_feat = text_feat.mean(dim=0)
                mean_feat = mean_feat / mean_feat.norm()
                class_embeddings.append(mean_feat)
            self.clip_text_features = torch.stack(class_embeddings, dim=0)

        print("[Pipeline] Neural models successfully loaded and ready for multi-class detection.")

    def _compute_hazard_masks(self, cv2_bgr: np.ndarray) -> Dict[str, Any]:
        """Computes shared vegetation, flame, smoke, edge, and water masks."""
        h, w = cv2_bgr.shape[:2]
        total_px = float(max(1, h * w))
        hsv = cv2.cvtColor(cv2_bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(cv2_bgr, cv2.COLOR_BGR2GRAY)
        b = cv2_bgr[:, :, 0].astype(int)
        g = cv2_bgr[:, :, 1].astype(int)
        r = cv2_bgr[:, :, 2].astype(int)

        veg_mask = (
            (hsv[:, :, 0] >= 25) & (hsv[:, :, 0] <= 98) &
            (hsv[:, :, 1] >= 28) & (hsv[:, :, 2] >= 20) &
            (g >= r - 8) & (g > b + 3)
        )
        veg_ratio = float(np.sum(veg_mask)) / total_px

        diff = r - np.maximum(g, b)
        is_red_orange_hue = (hsv[:, :, 0] <= 14) | (hsv[:, :, 0] >= 165)
        fire_hue_ratio = float(np.sum((diff > 30) & is_red_orange_hue)) / total_px
        fire_mask = (diff > 35) & (r > 140) & is_red_orange_hue

        flame_glow = (r > 215) & ((r - b) > 95) & ((r - g) > 30) & (hsv[:, :, 1] > 120)
        flame_hot = (r > 195) & ((r - b) > 105) & ((r - g) > 45) & (hsv[:, :, 1] > 140)
        flame_core_mask = flame_glow | flame_hot
        flame_core_ratio = float(np.sum(flame_core_mask)) / total_px

        smoke_ratio = float(np.sum((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 130))) / total_px

        edges = cv2.Canny(gray, 50, 150)
        edge_ratio = float(cv2.countNonZero(edges)) / total_px
        nonveg_edge_ratio = float(np.sum((edges > 0) & (~veg_mask))) / total_px
        lit_mask = hsv[:, :, 2] >= 35
        lit_edge_ratio = float(np.sum((edges > 0) & lit_mask & (~veg_mask))) / max(1.0, float(np.sum(lit_mask)))

        gb_ratio = (b.astype(float) + g.astype(float)) / (2.0 * np.maximum(1.0, r.astype(float)))
        # Exclude pitch-dark night sky (V < 45) so dark night backgrounds do not trigger water detection
        water_ratio = float(np.sum((gb_ratio > 1.05) & (edges == 0) & (hsv[:, :, 2] >= 45))) / total_px

        # Muddy / silty floodwater surface in lower region (requires stronger saturation S>=75, V>=95 vs concrete)
        y_start = int(h * 0.45)
        bot_edges = edges[y_start:, :]
        bot_hsv = hsv[y_start:, :, :]
        bot_mud_mask = (
            (bot_edges == 0) &
            (bot_hsv[:, :, 0] >= 12) & (bot_hsv[:, :, 0] <= 26) &
            (bot_hsv[:, :, 1] >= 75) & (bot_hsv[:, :, 2] >= 95) & (bot_hsv[:, :, 2] <= 215)
        )
        bot_mud = float(np.sum(bot_mud_mask)) / float(max(1, bot_hsv.shape[0] * bot_hsv.shape[1]))

        active_fire_mask = fire_mask | flame_core_mask
        has_active_fire = (
            (float(np.sum(fire_mask)) / total_px > 0.03) or
            (flame_core_ratio > 0.008 and bot_mud < 0.30)
        )

        return {
            'hsv': hsv,
            'gray': gray,
            'veg_mask': veg_mask,
            'veg_ratio': veg_ratio,
            'fire_ratio': fire_hue_ratio,
            'flame_core_ratio': flame_core_ratio,
            'smoke_ratio': smoke_ratio,
            'edges': edges,
            'edge_ratio': edge_ratio,
            'nonveg_edge_ratio': nonveg_edge_ratio,
            'lit_edge_ratio': lit_edge_ratio,
            'water_ratio': water_ratio,
            'bot_mud': bot_mud,
            'active_fire_mask': active_fire_mask,
            'has_active_fire': has_active_fire,
        }

    @torch.no_grad()
    def _compute_clip_probs(self, pil_image: Image.Image) -> np.ndarray:
        """
        Runs batched 7-crop spatial OpenCLIP ViT-B-32 classification (global + halves + quadrants)
        so both single-scene unseen photos and multi-disaster composite images get calibrated probabilities.
        """
        rgb_img = pil_image.convert("RGB")
        w, h = rgb_img.size
        mx, my = max(1, w // 2), max(1, h // 2)
        crops = [
            rgb_img,
            rgb_img.crop((0, 0, mx, h)),
            rgb_img.crop((mx, 0, w, h)),
            rgb_img.crop((0, 0, mx, my)),
            rgb_img.crop((mx, 0, w, my)),
            rgb_img.crop((0, my, mx, h)),
            rgb_img.crop((mx, my, w, h)),
        ]
        batch = torch.stack([self.clip_preprocess(c) for c in crops]).to(self.device)
        image_features = self.clip_model.encode_image(batch)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        logit_scale = min(100.0, float(self.clip_model.logit_scale.exp().item()))
        logits = logit_scale * (image_features @ self.clip_text_features.T)
        crop_probs = logits.softmax(dim=-1).cpu().numpy()
        spatial_probs = (
            0.40 * crop_probs[0]
            + 0.30 * crop_probs[1:3].mean(axis=0)
            + 0.30 * crop_probs[3:7].mean(axis=0)
        )
        total = float(spatial_probs.sum())
        if total > 0:
            spatial_probs = spatial_probs / total
        return spatial_probs

    @torch.no_grad()
    def classify_disaster(self, 
                          pil_image: Image.Image,
                          cv2_bgr: np.ndarray = None,
                          person_count: int = 0,
                          car_count: int = 0,
                          animal_count: int = 0,
                          detections: List[Dict[str, Any]] = None,
                          clip_probs: np.ndarray = None) -> Dict[str, Any]:
        """Runs OpenCLIP ViT-B-32 spatial semantic classification blended with Squeeze-ErNET."""
        t0 = time.time()
        tensor_img = self.classifier_transform(pil_image)
        tensor_img = torch.reshape(tensor_img, (1, 3, 140, 140)).to(self.device)

        output = self.classifier(tensor_img)
        if torch.allclose(output.sum(dim=1), torch.tensor([1.0], device=self.device), atol=1e-2):
            nn_probs = output[0].cpu().numpy()
        else:
            nn_probs = torch.nn.functional.softmax(output, dim=1)[0].cpu().numpy()

        if clip_probs is None:
            clip_probs = self._compute_clip_probs(pil_image)

        # Semantic CLIP carries 95% weight; trained Squeeze-ErNET provides 5% domain prior
        blended = 0.95 * np.asarray(clip_probs, dtype=np.float64) + 0.05 * np.asarray(nn_probs, dtype=np.float64)
        blended = blended / max(1e-8, float(blended.sum()))

        # Aerial pedestrian plaza safeguard: dense walking crowds (12+ people) among parked cars
        # with no active fire, flood, or collapse cues indicate normal street activity rather than a traffic crash.
        idx_collapse, idx_fire, idx_flood, idx_normal, idx_traffic = 0, 1, 2, 3, 4
        if (
            person_count >= 12
            and blended[idx_fire] < 0.15
            and blended[idx_flood] < 0.15
            and blended[idx_collapse] < 0.15
            and blended[idx_normal] >= 0.15
        ):
            shift = 0.72 * blended[idx_traffic]
            blended[idx_traffic] -= shift
            blended[idx_normal] += shift

        prob_dist = {
            cls_name: float(blended[i] * 100.0)
            for i, cls_name in enumerate(self.DISASTER_CLASSES)
        }
        pred_idx = int(np.argmax(blended))
        pred_label = self.DISASTER_CLASSES[pred_idx]
        confidence = float(prob_dist[pred_label])

        t_infer = time.time() - t0

        return {
            'disaster_type': pred_label,
            'confidence': float(confidence),
            'probabilities': prob_dist,
            'latency_ms': t_infer * 1000.0
        }

    def detect_building_structures(
        self,
        cv2_bgr: np.ndarray,
        existing_boxes: List[List[int]],
        feats: Dict[str, Any] = None,
        animal_count: int = 0
    ) -> List[Dict[str, Any]]:
        """
        Detects buildings and architectural structures using morphological contour analysis,
        vegetation exclusion, and straight-line (Hough) verification so trees are not labeled as buildings.
        """
        h, w = cv2_bgr.shape[:2]
        total_area = float(h * w)
        if feats is None:
            feats = self._compute_hazard_masks(cv2_bgr)

        gray = feats['gray']
        veg_mask = feats['veg_mask']
        edges = feats['edges']
        blurred = cv2.GaussianBlur(gray, (7, 7), 0)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        morph_grad = cv2.morphologyEx(blurred, cv2.MORPH_GRADIENT, kernel)
        _, thresh = cv2.threshold(morph_grad, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        buildings = []

        for c in contours:
            area = cv2.contourArea(c)
            x, y, bw, bh = cv2.boundingRect(c)
            box_area = float(bw * bh)
            if total_area * 0.015 < area < total_area * 0.55 and box_area < total_area * 0.65:
                aspect = float(bw) / float(bh)
                if 0.25 < aspect < 4.0:
                    hull = cv2.convexHull(c)
                    hull_area = cv2.contourArea(hull)
                    solidity = float(area) / hull_area if hull_area > 0 else 0
                    if solidity > 0.40:
                        # Exclude trees / vegetation foliage regions
                        roi_veg = float(np.sum(veg_mask[y:y+bh, x:x+bw])) / max(1.0, box_area)
                        if roi_veg > 0.15:
                            continue

                        # Require perpendicular architectural line segments (horizontal + vertical)
                        roi_edges = edges[y:y+bh, x:x+bw]
                        min_len = max(18, int(min(bw, bh) * 0.18))
                        lines = cv2.HoughLinesP(roi_edges, 1, np.pi / 180, threshold=35, minLineLength=min_len, maxLineGap=8)
                        if lines is None:
                            continue
                        horiz, vert = 0, 0
                        for x1, y1, x2, y2 in lines.reshape(-1, 4):
                            dx, dy = abs(int(x2) - int(x1)), abs(int(y2) - int(y1))
                            if dy <= 0.36 * max(1, dx):
                                horiz += 1
                            if dx <= 0.36 * max(1, dy):
                                vert += 1

                        if box_area >= total_area * 0.45 and (horiz < 4 or vert < 4):
                            continue
                        if horiz < 2 or vert < 2:
                            continue

                        box = [x, y, x + bw, y + bh]
                        # Verify it does not duplicate an existing vehicle/animal/person box
                        is_duplicate = False
                        for ex_box in existing_boxes:
                            ix1 = max(box[0], ex_box[0])
                            iy1 = max(box[1], ex_box[1])
                            ix2 = min(box[2], ex_box[2])
                            iy2 = min(box[3], ex_box[3])
                            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                            ex_area = (ex_box[2] - ex_box[0]) * (ex_box[3] - ex_box[1])
                            union = box_area + ex_area - inter
                            iou = inter / union if union > 0 else 0
                            if iou > 0.40 or (ex_area > 0 and (inter / ex_area) > 0.75 and (box_area / ex_area) < 1.5):
                                is_duplicate = True
                                break
                        if not is_duplicate:
                            conf = min(96.0, 78.0 + solidity * 18.0)
                            buildings.append({
                                'class': 'building',
                                'category': 'Buildings',
                                'confidence': float(conf),
                                'box': box
                            })

        # Collapsed-rubble fallback ONLY when scene is non-vegetated and densely fractured
        if len(buildings) == 0 and feats['veg_ratio'] < 0.20 and feats['nonveg_edge_ratio'] > 0.20 and animal_count == 0:
            buildings.append({
                'class': 'collapsed building',
                'category': 'Buildings',
                'confidence': min(98.5, 88.0 + feats['nonveg_edge_ratio'] * 25.0),
                'box': [int(w * 0.05), int(h * 0.05), int(w * 0.95), int(h * 0.95)]
            })
        return buildings[:6]

    def detect_utility_poles(
        self,
        cv2_bgr: np.ndarray,
        feats: Dict[str, Any],
        person_boxes: List[List[int]],
        building_boxes: List[List[int]],
    ) -> Tuple[List[Dict[str, Any]], List[Tuple[List[int], List[int]]]]:
        """
        Detects concrete/metal utility & electricity poles in disaster/flood zones and evaluates
        electrocution danger based on proximity to detected people or floodwater.
        """
        h, w = cv2_bgr.shape[:2]
        hsv = feats['hsv']
        veg_mask = feats['veg_mask']
        edges = feats['edges']

        min_seg = max(30, int(h * 0.10))
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=35, minLineLength=min_seg, maxLineGap=25)
        if lines is None:
            return [], []

        raw_v = []
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            dx, dy = abs(int(x2) - int(x1)), abs(int(y2) - int(y1))
            if dy >= min_seg and dx <= max(5, int(dy * 0.05)):
                xm = (x1 + x2) / 2.0
                if int(w * 0.08) < xm < int(w * 0.92):
                    raw_v.append((xm, min(y1, y2), max(y1, y2)))

        raw_v.sort(key=lambda t: t[0])
        merged = []
        for xm, ymin, ymax in raw_v:
            for m in merged:
                if abs(m[0] - xm) <= max(6, int(w * 0.008)):
                    m[1] = min(m[1], ymin)
                    m[2] = max(m[2], ymax)
                    m[3] += (ymax - ymin)
                    break
            else:
                merged.append([xm, ymin, ymax, ymax - ymin])

        tall = [m for m in merged if (m[2] - m[1]) >= h * 0.35 and m[3] >= h * 0.22]
        raw_poles = []
        used = [False] * len(tall)
        min_pw, max_pw = max(16, int(w * 0.022)), max(32, int(w * 0.060))
        for i in range(len(tall)):
            if used[i]:
                continue
            x1, y1a, y1b, _ = tall[i]
            for j in range(i + 1, len(tall)):
                if used[j]:
                    continue
                x2, y2a, y2b, _ = tall[j]
                pw = x2 - x1
                if pw < min_pw:
                    continue
                if pw > max_pw:
                    break
                oy1, oy2 = max(y1a, y2a), min(y1b, y2b)
                if (oy2 - oy1) >= 0.55 * min(y1b - y1a, y2b - y2a):
                    px1, py1, px2, py2 = int(x1), int(min(y1a, y2a)), int(x2), int(max(y1b, y2b))
                    roi_veg = float(np.sum(veg_mask[py1:py2, px1:px2])) / max(1.0, float((px2 - px1) * (py2 - py1)))
                    roi_sat = float(np.mean(hsv[py1:py2, px1:px2, 1]))
                    if roi_veg < 0.15 and roi_sat < 85 and py1 < h * 0.25 and py2 > h * 0.45:
                        raw_poles.append([px1, py1, px2, py2])
                        used[i] = used[j] = True
                        break

        # Deduplicate overlapping/adjacent pole lines for the same physical pole
        dedup_poles = []
        for pb in raw_poles:
            cx = (pb[0] + pb[2]) / 2.0
            if any(abs(cx - (d[0] + d[2]) / 2.0) < w * 0.045 for d in dedup_poles):
                continue
            # Skip if strictly inside a detected building box
            inside_bld = any(
                pb[0] >= bb[0] + 10 and pb[2] <= bb[2] - 10 and pb[1] >= bb[1]
                for bb in building_boxes
            )
            if not inside_bld:
                dedup_poles.append(pb)

        has_water_hazard = (feats['bot_mud'] > 0.25) or (feats['water_ratio'] > 0.12)
        in_disaster_context = has_water_hazard or feats['has_active_fire']
        if not in_disaster_context:
            return [], []

        pole_detections = []
        danger_links = []
        for pb in dedup_poles:
            px1, py1, px2, py2 = pb
            near_person_box = None
            for vb in person_boxes:
                vx1, vy1, vx2, vy2 = vb
                h_gap = max(0, max(px1 - vx2, vx1 - px2))
                v_gap = max(0, max(py1 - vy2, vy1 - py2))
                # Pole is nearby person if horizontal gap <= 25% of width and vertical gap <= 20% of height
                if h_gap <= w * 0.25 and v_gap <= h * 0.20:
                    near_person_box = vb
                    break

            is_high_danger = (near_person_box is not None) or (has_water_hazard and len(person_boxes) > 0)

            if is_high_danger:
                pole_detections.append({
                    'class': 'electricity pole (danger)',
                    'category': 'Hazards',
                    'confidence': 94.5,
                    'box': pb,
                    'color': (0, 0, 255),
                    'label': 'ELECTRICITY POLE (DANGER)'
                })
                if near_person_box is not None:
                    danger_links.append((pb, near_person_box))
            else:
                pole_detections.append({
                    'class': 'electricity pole',
                    'category': 'Assets',
                    'confidence': 88.0,
                    'box': pb,
                    'color': (0, 140, 255),
                    'label': 'ELECTRICITY POLE'
                })

        return pole_detections, danger_links

    @torch.no_grad()
    def detect_objects(self, cv2_bgr_img: np.ndarray, conf_thres: float = 0.25, iou_thres: float = 0.45, allow_fire_zone: bool = True) -> Dict[str, Any]:
        """
        Runs multi-class localization across People, Vehicles, Animals, Buildings, and Hazard zones.
        Uses TorchVision Faster R-CNN MobileNetV3-FPN (COCO) + structural contours.
        """
        t0 = time.time()
        h0, w0 = cv2_bgr_img.shape[:2]

        rgb_img = cv2.cvtColor(cv2_bgr_img, cv2.COLOR_BGR2RGB)
        img_tensor = TF.to_tensor(rgb_img).to(self.device)

        eff_conf = float(max(0.05, min(0.95, conf_thres)))
        eff_iou = float(max(0.05, min(0.95, iou_thres)))
        self.detector.roi_heads.score_thresh = eff_conf
        self.detector.roi_heads.nms_thresh = eff_iou

        raw_candidates = []
        pred = self.detector([img_tensor])[0]
        boxes = pred['boxes'].cpu().numpy()
        labels = pred['labels'].cpu().numpy()
        scores = pred['scores'].cpu().numpy()

        relevant_classes = {'person'} | self.VEHICLE_CLASSES | self.ANIMAL_CLASSES | self.EQUIPMENT_CLASSES

        for box, cls_id, score in zip(boxes, labels, scores):
            cls_idx = int(cls_id)
            score_val = float(score)
            if score_val < eff_conf:
                continue
            name = self.coco_names[cls_idx] if cls_idx < len(self.coco_names) else f'class_{cls_idx}'
            if not name or name in ('__background__', 'N/A'):
                continue
            # Suppress spurious indoor/sports/toy false positives (e.g. kite on smoke/flames) unless high confidence
            if name.lower() not in relevant_classes and score_val < 0.70:
                continue
            x1 = max(0, min(w0, int(round(box[0]))))
            y1 = max(0, min(h0, int(round(box[1]))))
            x2 = max(0, min(w0, int(round(box[2]))))
            y2 = max(0, min(h0, int(round(box[3]))))
            if x2 <= x1 or y2 <= y1:
                continue
            raw_candidates.append({
                'class': name,
                'confidence': float(score) * 100.0,
                'box': [x1, y1, x2, y2]
            })

        # Deduplicate overlapping cross-class candidate boxes via IoU
        dedup_iou = max(0.50, eff_iou)
        deduped_candidates = []
        for cand in sorted(raw_candidates, key=lambda x: x['confidence'], reverse=True):
            box = cand['box']
            is_dup = False
            for d in deduped_candidates:
                d_box = d['box']
                ix1 = max(box[0], d_box[0])
                iy1 = max(box[1], d_box[1])
                ix2 = min(box[2], d_box[2])
                iy2 = min(box[3], d_box[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                area1 = (box[2] - box[0]) * (box[3] - box[1])
                area2 = (d_box[2] - d_box[0]) * (d_box[3] - d_box[1])
                union = area1 + area2 - inter
                iou = inter / union if union > 0 else 0
                if iou > dedup_iou:
                    is_dup = True
                    break
            if not is_dup:
                deduped_candidates.append(cand)

        # 3. Compute shared hazard & vegetation masks
        feats = self._compute_hazard_masks(cv2_bgr_img)
        prelim_animals = sum(1 for c in deduped_candidates if c['class'].lower() in self.ANIMAL_CLASSES)

        # 4. Detect Building & Architectural Structures (excluding trees/vegetation)
        existing_boxes = [c['box'] for c in deduped_candidates]
        building_candidates = self.detect_building_structures(
            cv2_bgr_img,
            existing_boxes,
            feats=feats,
            animal_count=prelim_animals
        )

        # 4b. Detect Utility / Electricity Poles & Electrocution Proximity Danger
        person_boxes = [c['box'] for c in deduped_candidates if c['class'].lower() == 'person']
        building_boxes = [b['box'] for b in building_candidates]
        pole_candidates, danger_links = self.detect_utility_poles(
            cv2_bgr_img, feats=feats, person_boxes=person_boxes, building_boxes=building_boxes
        )
        pole_count = len(pole_candidates)
        electrocution_risk = any(p['class'] == 'electricity pole (danger)' for p in pole_candidates)

        # 5. Detect Hazard Perimeters (Active Fire Zone - gated by semantic fire likelihood)
        hazard_candidates = []
        if allow_fire_zone and feats['has_active_fire']:
            pts = np.argwhere(feats['active_fire_mask'])
            if len(pts) > 0:
                min_y, min_x = pts.min(axis=0)
                max_y, max_x = pts.max(axis=0)
                hazard_candidates.append({
                    'class': 'fire zone',
                    'category': 'Hazards',
                    'confidence': 96.5,
                    'box': [int(min_x), int(min_y), int(max_x), int(max_y)]
                })

        # Combine all detections
        all_detections = []
        person_count = 0
        car_count = 0
        animal_count = 0
        building_count = 0

        # Process standard neural detections
        for cand in deduped_candidates:
            c_name = cand['class'].lower()
            conf_val = cand['confidence']
            box = cand['box']

            if c_name in {'person'}:
                category = 'People'
                person_count += 1
                box_color = (0, 69, 255)  # Bright Red-Orange BGR (#FF4500)
                badge_label = f"VICTIM {conf_val:.1f}%"
            elif c_name in self.VEHICLE_CLASSES:
                category = 'Vehicles'
                car_count += 1
                box_color = (255, 191, 0)  # Bright Sky Blue BGR (#00BFFF)
                badge_label = f"{c_name.upper()} {conf_val:.1f}%"
            elif c_name in self.ANIMAL_CLASSES:
                category = 'Animals'
                animal_count += 1
                box_color = (50, 205, 50)  # Emerald Green BGR (#32CD32)
                badge_label = f"ANIMAL: {c_name.upper()} {conf_val:.1f}%"
            elif c_name in self.EQUIPMENT_CLASSES:
                category = 'Assets'
                box_color = (0, 165, 255)  # Amber Gold BGR
                badge_label = f"ASSET: {c_name.upper()} {conf_val:.1f}%"
            else:
                category = 'Objects'
                box_color = (200, 200, 200)
                badge_label = f"{c_name.upper()} {conf_val:.1f}%"

            all_detections.append({
                'category': category,
                'class': c_name,
                'confidence': conf_val,
                'box': box,
                'color': box_color,
                'label': badge_label
            })

        # Process Buildings
        for b_cand in building_candidates:
            building_count += 1
            all_detections.append({
                'category': 'Buildings',
                'class': b_cand['class'],
                'confidence': b_cand['confidence'],
                'box': b_cand['box'],
                'color': (211, 0, 148),  # Violet / Purple BGR
                'label': f"BUILDING {b_cand['confidence']:.1f}%" if b_cand['class'] == 'building' else f"STRUCTURE {b_cand['confidence']:.1f}%"
            })

        # Process Hazards
        for h_cand in hazard_candidates:
            all_detections.append({
                'category': 'Hazards',
                'class': h_cand['class'],
                'confidence': h_cand['confidence'],
                'box': h_cand['box'],
                'color': (0, 0, 255),  # Pure Red
                'label': f"ACTIVE FIRE PERIMETER"
            })

        # Process Utility / Electricity Poles
        for p_cand in pole_candidates:
            all_detections.append(p_cand)

        t_infer = time.time() - t0

        # 6. Render Outlines on Annotated Image
        annotated_bgr = cv2_bgr_img.copy()
        line_thick = max(2, int(min(w0, h0) / 280))
        font_scale = max(0.42, min(0.65, min(w0, h0) / 900.0))

        # Sort so larger objects (buildings/hazards) are drawn underneath smaller objects (people/cars/animals)
        def box_area(d):
            b = d['box']
            return (b[2] - b[0]) * (b[3] - b[1])
        all_detections.sort(key=box_area, reverse=True)

        for d in all_detections:
            x1, y1, x2, y2 = d['box']
            color = d['color']
            badge_label = d['label']

            # Rectangular bounding box
            cv2.rectangle(annotated_bgr, (x1, y1), (x2, y2), color, line_thick)

            # UAV Tactical corner tick reticles
            tick_len = max(6, int(min(x2 - x1, y2 - y1) * 0.16))
            tick_thick = line_thick + 1
            cv2.line(annotated_bgr, (x1, y1), (x1 + tick_len, y1), color, tick_thick)
            cv2.line(annotated_bgr, (x1, y1), (x1, y1 + tick_len), color, tick_thick)
            cv2.line(annotated_bgr, (x2, y1), (x2 - tick_len, y1), color, tick_thick)
            cv2.line(annotated_bgr, (x2, y1), (x2, y1 + tick_len), color, tick_thick)
            cv2.line(annotated_bgr, (x1, y2), (x1 + tick_len, y2), color, tick_thick)
            cv2.line(annotated_bgr, (x1, y2), (x1, y2 - tick_len), color, tick_thick)
            cv2.line(annotated_bgr, (x2, y2), (x2 - tick_len, y2), color, tick_thick)
            cv2.line(annotated_bgr, (x2, y2), (x2, y2 - tick_len), color, tick_thick)

            # Tactical corner dots (as seen in demo aider_detect)
            cv2.circle(annotated_bgr, (x1, y1), line_thick + 1, color, -1)
            cv2.circle(annotated_bgr, (x2, y1), line_thick + 1, color, -1)
            cv2.circle(annotated_bgr, (x1, y2), line_thick + 1, color, -1)
            cv2.circle(annotated_bgr, (x2, y2), line_thick + 1, color, -1)

            # Badge banner (place inside top edge if box reaches top of image)
            (txt_w, txt_h), baseline = cv2.getTextSize(badge_label, cv2.FONT_HERSHEY_DUPLEX, font_scale, 1)
            if y1 < txt_h + 10:
                badge_y1 = y1
                badge_y2 = min(h0, y1 + txt_h + 8)
                text_y = min(h0 - 4, y1 + txt_h + 3)
            else:
                badge_y1 = y1 - txt_h - 8
                badge_y2 = y1
                text_y = y1 - 4
            badge_x2 = min(w0, x1 + txt_w + 10)
            cv2.rectangle(annotated_bgr, (x1, badge_y1), (badge_x2, badge_y2), color, -1)
            cv2.putText(
                annotated_bgr,
                badge_label,
                (x1 + 4, text_y),
                cv2.FONT_HERSHEY_DUPLEX,
                font_scale,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        # Draw Electrocution Proximity Connectors (Electricity Pole <-> Nearby Victim)
        for pb, vb in danger_links:
            p_cx = int((pb[0] + pb[2]) / 2)
            p_cy = int((pb[1] + pb[3]) / 2)
            v_cx = int((vb[0] + vb[2]) / 2)
            v_cy = int((vb[1] + vb[3]) / 2)
            cv2.line(annotated_bgr, (p_cx, p_cy), (v_cx, v_cy), (0, 0, 255), max(2, line_thick + 1), cv2.LINE_AA)
            mid_x, mid_y = int((p_cx + v_cx) / 2), int((p_cy + v_cy) / 2)
            warn_txt = "ELECTROCUTION DANGER"
            (wt_w, wt_h), _ = cv2.getTextSize(warn_txt, cv2.FONT_HERSHEY_DUPLEX, font_scale, 1)
            bx1 = max(0, min(w0 - wt_w - 10, mid_x - wt_w // 2))
            by1 = max(wt_h + 8, mid_y)
            cv2.rectangle(annotated_bgr, (bx1, by1 - wt_h - 8), (bx1 + wt_w + 8, by1), (0, 0, 220), -1)
            cv2.putText(annotated_bgr, warn_txt, (bx1 + 4, by1 - 4), cv2.FONT_HERSHEY_DUPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)

        annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

        return {
            'detections': all_detections,
            'person_count': person_count,
            'car_count': car_count,
            'building_count': building_count,
            'animal_count': animal_count,
            'pole_count': pole_count,
            'electrocution_risk': electrocution_risk,
            'annotated_image': annotated_rgb,
            'latency_ms': t_infer * 1000.0
        }

    def analyze_scene_and_dispatch(self, 
                                  disaster_type: str, 
                                  disaster_conf: float, 
                                  person_count: int, 
                                  car_count: int,
                                  building_count: int = 0,
                                  animal_count: int = 0,
                                  pole_count: int = 0,
                                  electrocution_risk: bool = False) -> Dict[str, Any]:
        """
        Synthesizes Stage 1 (Disaster Type) and Stage 2 (Victim/Object Counts)
        into tactical incident intelligence, severity scoring, and emergency dispatch protocols.
        """
        # 1. Threat & Severity Assessment
        if disaster_type == 'normal':
            severity_code = 'GREEN'
            severity_title = 'LOW / MONITORING'
            threat_score = 10 if (person_count + car_count) > 0 else 5
            situation_summary = (
                f"Aerial reconnaissance confirms nominal conditions. Standard activity detected "
                f"({person_count} civilian(s), {car_count} vehicle(s), {building_count} structure(s), {animal_count} animal(s)). "
                f"No active threat or anomaly identified."
            )
            tactical_priority = "ROUTINE SURVEILLANCE"
            evacuation_radius = "0 meters (Normal Operations)"
            response_units = {
                "Search & Rescue Teams": "Standby",
                "Water Rescue Boats": "0 Required",
                "Aerial Fire Tankers": "0 Required",
                "Heavy Rescue Equipment": "0 Required",
                "Emergency Ambulances": "0 Required",
                "Police & Traffic Cordon": "Routine Patrol"
            }
            hospital_alert = "NORMAL (No Surge Protocol)"
            tactical_actions = [
                "Maintain periodic drone surveillance flight path.",
                "Log reconnaissance timestamp and route telemetry.",
                "No immediate ground unit deployment required."
            ]

        elif disaster_type == 'fire':
            if person_count > 0:
                severity_code = 'RED'
                severity_title = 'CRITICAL (CODE RED)'
                threat_score = min(98, 80 + person_count * 5)
                situation_summary = (
                    f"CRITICAL EMERGENCY: Active fire detected with {person_count} potential victim(s) "
                    f"in immediate danger zone! High thermal risk, smoke inhalation hazard, and entrapment danger. "
                    f"{building_count} structure(s) / building(s) in direct thermal risk. {car_count} vehicle(s) and {animal_count} animal(s) located in perimeter."
                )
                tactical_priority = "IMMEDIATE LIFE EXTRACTION & FIRE SUPPRESSION"
            else:
                severity_code = 'ORANGE'
                severity_title = 'HIGH (CODE ORANGE)'
                threat_score = 75
                situation_summary = (
                    f"HIGH HAZARD: Active fire outbreak detected. No direct human victims identified in current aerial frame, "
                    f"but rapid flame propagation poses severe threat to {building_count} structure(s) ({car_count} vehicle(s) observed)."
                )
                tactical_priority = "CONTAINMENT & PERIMETER ISOLATION"

            evacuation_radius = "500 - 800 meters downwind"
            response_units = {
                "Search & Rescue Teams": f"{max(2, person_count * 2)} Rapid Extraction Units",
                "Water Rescue Boats": "0 Required",
                "Aerial Fire Tankers": "2 Aerial Water/Retardant Drops Requested",
                "Heavy Rescue Equipment": "1 Hazmat Support Unit",
                "Emergency Ambulances": f"{max(2, person_count)} ALS Units with Smoke Inhalation Kits",
                "Police & Traffic Cordon": "Strict 600m Exclusion Zone"
            }
            hospital_alert = "TIER-1 BURN & TRAUMA SURGE ALERT"
            tactical_actions = [
                "Dispatch airborne thermal drone to track fire spread vector and hot zones.",
                f"Direct ground extraction team to coordinates of {person_count} trapped person(s).",
                "Establish upwind staging area and cordon off incoming traffic.",
                "Coordinate with municipal water authority for emergency hydrant pressure boost."
            ]

        elif disaster_type == 'flooded areas':
            if person_count > 0:
                severity_code = 'RED'
                severity_title = 'CRITICAL (CODE RED)'
                threat_score = min(95, 78 + person_count * 6)
                situation_summary = (
                    f"CRITICAL WATER HAZARD: Severe flooding confirmed with {person_count} victim(s) stranded "
                    f"or cut off by rising floodwaters. {car_count} vehicle(s) submerged or stalled. {building_count} inundated building structure(s)."
                    + (f" {animal_count} stranded animal(s) requiring rescue." if animal_count > 0 else "")
                )
                tactical_priority = "AMPHIBIOUS SEARCH & RESCUE EXTRACTION"
            elif car_count > 0:
                severity_code = 'ORANGE'
                severity_title = 'HIGH (CODE ORANGE)'
                threat_score = 72
                situation_summary = (
                    f"HIGH FLOOD RISK: Major water accumulation detected with {car_count} vehicle(s) trapped or submerged, "
                    f"and {building_count} flooded building structure(s). Potential occupants may be inside vehicles or seeking refuge on higher ground."
                )
                tactical_priority = "VEHICLE RECONNAISSANCE & DRAINAGE MITIGATION"
            else:
                severity_code = 'YELLOW'
                severity_title = 'MODERATE (CODE YELLOW)'
                threat_score = 55
                situation_summary = (
                    f"MODERATE FLOOD RISK: Submerged roadways, {building_count} inundated structures and terrain observed. "
                    "Flow velocity monitoring required; road access impassable."
                )
                tactical_priority = "ACCESS CONTROL & FLOOD MONITORING"

            evacuation_radius = "1,000 meters along watershed perimeter"
            response_units = {
                "Search & Rescue Teams": f"{max(2, person_count + 1)} Swift-Water Rescue Teams",
                "Water Rescue Boats": f"{max(3, person_count * 2)} Zodiac / Inflatable Craft",
                "Aerial Fire Tankers": "0 (Air Ambulance Helo on Standby)",
                "Heavy Rescue Equipment": "2 Amphibious Recovery Cranes",
                "Emergency Ambulances": f"{max(2, person_count)} Hypothermia & Triage Units",
                "Police & Traffic Cordon": "Road Closure on all Submerged Corridors"
            }
            hospital_alert = "HYPOTHERMIA & WATER-BORNE TRIAGE PROTOCOL"
            tactical_actions = [
                "Deploy Swift-Water Rescue Units with acoustic hail and floatation lines.",
                "Deploy aerial drone tethered to relay life-vests and emergency communications.",
                "Shut down localized power substations to prevent water electrocution hazard.",
                "Divert civilian traffic away from flooded underpasses and low-lying arteries."
            ]

        elif disaster_type == 'collapsed building':
            if person_count > 0:
                severity_code = 'RED'
                severity_title = 'CRITICAL (CODE RED)'
                threat_score = min(99, 85 + person_count * 4)
                situation_summary = (
                    f"CATASTROPHIC INCIDENT: Structural collapse detected with {person_count} person(s) observed "
                    f"in immediate debris perimeter. Extreme danger of secondary collapse, falling rubble, and entombed victims. "
                    f"{building_count} collapsed structural ruin(s) confirmed."
                )
                tactical_priority = "URBAN SEARCH & RESCUE (USAR) HEAVY EXTRACTION"
            else:
                severity_code = 'ORANGE'
                severity_title = 'HIGH (CODE ORANGE)'
                threat_score = 80
                situation_summary = (
                    f"STRUCTURAL FAILURE: Extensive structural collapse observed across {building_count} structural ruin site(s). "
                    f"High probability of victims beneath rubble pile. {car_count} vehicle(s) crushed or impacted. Structural integrity compromised."
                )
                tactical_priority = "USAR TECHNICAL RECONNAISSANCE & CANINE SEARCH"

            evacuation_radius = "350 meters (Collapse Hazard Zone)"
            response_units = {
                "Search & Rescue Teams": "3 Urban Search & Rescue (USAR) Task Forces + K9 Units",
                "Water Rescue Boats": "0 Required",
                "Aerial Fire Tankers": "0 (Dust Suppression Misters Requested)",
                "Heavy Rescue Equipment": "3 Heavy Excavators, Hydraulic Spreaders & Acoustic Sensors",
                "Emergency Ambulances": f"{max(3, person_count * 2)} Advanced Trauma Units",
                "Police & Traffic Cordon": "Total Perimeter Lockdown"
            }
            hospital_alert = "CRUSH INJURY & MULTI-TRAUMA EMERGENCY ACTIVATION"
            tactical_actions = [
                "Activate USAR Task Force with seismic sensors and trained search K9s.",
                "Enforce silence periods across rubble field for acoustic listening devices.",
                "Cut gas and electrical utilities to mitigate secondary explosion risk.",
                "Establish triage field stabilization post outside 350m collapse radius."
            ]

        else: # traffic incident
            if person_count > 0 or car_count >= 2:
                severity_code = 'ORANGE'
                severity_title = 'HIGH (CODE ORANGE)'
                threat_score = 68 + min(20, person_count * 5 + car_count * 3)
                situation_summary = (
                    f"HIGH RISK TRAFFIC COLLISION: Major roadway pileup detected involving {car_count} vehicle(s) "
                    f"and {person_count} victim(s)/pedestrian(s) on thoroughfare. {building_count} roadside structures within perimeter. High risk of secondary impacts."
                )
                tactical_priority = "RAPID EXTRICATION & ARTERIAL CLEARANCE"
            else:
                severity_code = 'YELLOW'
                severity_title = 'MODERATE (CODE YELLOW)'
                threat_score = 45
                situation_summary = (
                    f"TRAFFIC INCIDENT: Single incident detected ({car_count} vehicle(s), {person_count} person(s), {building_count} structure(s)). "
                    f"Traffic flow impeded, roadside recovery required."
                )
                tactical_priority = "TRAFFIC DIVERSION & VEHICLE RECOVERY"

            evacuation_radius = "150 meters (Flammable Fluid Cordon)"
            response_units = {
                "Search & Rescue Teams": "1 Extrication / 'Jaws of Life' Rescue Squad",
                "Water Rescue Boats": "0 Required",
                "Aerial Fire Tankers": "0 Required",
                "Heavy Rescue Equipment": "2 Heavy Tow Rigs & Foam Pumper",
                "Emergency Ambulances": f"{max(1, person_count)} Paramedic Response Units",
                "Police & Traffic Cordon": "Highway Patrol Highway Closure & Detour Routing"
            }
            hospital_alert = "TRAUMA PROTOCOL STANDBY"
            tactical_actions = [
                "Deploy Highway Patrol to initiate rolling roadblock 2 km upstream.",
                "Dispatch extrication squad with hydraulic cutters for trapped occupants.",
                "Spread absorbent material over fuel spillages to eliminate fire hazard.",
                "Clear emergency lane for rapid ambulance ingress and egress."
            ]

        if electrocution_risk:
            severity_code = 'RED'
            severity_title = 'EXTREME ELECTROCUTION DANGER (CODE RED)'
            threat_score = min(99, max(threat_score, 97))
            situation_summary = (
                f"[EXTREME ELECTROCUTION HAZARD] High-voltage electricity/utility pole ({pole_count}) detected near "
                f"person(s) in hazardous terrain/water! " + situation_summary
            )
            tactical_priority = "IMMEDIATE POWER GRID CUTOFF & LIFE EXTRACTION"
            response_units["Electrical Utility Emergency Crew"] = "IMMEDIATE SECTOR POWER CUTOFF REQUIRED"
            tactical_actions = [
                "IMMEDIATE PRIORITY: Cut electrical power supply to this sector BEFORE rescue personnel enter water or approach pole.",
                "Maintain 15m minimum standoff from submerged utility poles and energized floodwater until grid de-energization is confirmed.",
            ] + tactical_actions

        return {
            'severity_code': severity_code,
            'severity_title': severity_title,
            'threat_score': threat_score,
            'situation_summary': situation_summary,
            'tactical_priority': tactical_priority,
            'evacuation_radius': evacuation_radius,
            'response_units': response_units,
            'hospital_alert': hospital_alert,
            'tactical_actions': tactical_actions
        }

    def process_image(self, 
                      image_input: Any, 
                      conf_thres: float = 0.25, 
                      iou_thres: float = 0.45) -> Dict[str, Any]:
        """
        Executes complete end-to-end pipeline:
        Input -> Object Localization & Outline Extraction -> Disaster Classification -> Scene Analysis -> Dispatch Plan
        """
        total_t0 = time.time()

        # Handle various input types
        if isinstance(image_input, str):
            cv2_bgr = cv2.imread(image_input)
            if cv2_bgr is None:
                raise ValueError(f"Could not load image from path: {image_input}")
            pil_img = Image.fromarray(cv2.cvtColor(cv2_bgr, cv2.COLOR_BGR2RGB))
        elif isinstance(image_input, Image.Image):
            pil_img = image_input.convert('RGB')
            cv2_bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        elif isinstance(image_input, np.ndarray):
            if image_input.shape[2] == 3:
                cv2_bgr = cv2.cvtColor(image_input, cv2.COLOR_RGB2BGR)
                pil_img = Image.fromarray(image_input)
            else:
                raise ValueError("Numpy image array must have 3 channels")
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")

        raw_rgb = cv2.cvtColor(cv2_bgr, cv2.COLOR_BGR2RGB)

        # 0. Semantic CLIP disaster estimation (gates fire perimeter boxes & avoids double inference)
        clip_probs = self._compute_clip_probs(pil_img)
        allow_fire_zone = bool(clip_probs[1] >= 0.18)

        # 1. Multi-Category Localization & Outline Extraction
        detection_res = self.detect_objects(
            cv2_bgr, conf_thres=conf_thres, iou_thres=iou_thres, allow_fire_zone=allow_fire_zone
        )

        # 2. Semantic CLIP + Squeeze-ErNET Disaster Classification
        classification_res = self.classify_disaster(
            pil_img,
            cv2_bgr=cv2_bgr,
            person_count=detection_res['person_count'],
            car_count=detection_res['car_count'],
            animal_count=detection_res['animal_count'],
            detections=detection_res['detections'],
            clip_probs=clip_probs
        )

        # 3. Scene Analysis & Tactical Dispatch
        tactical_res = self.analyze_scene_and_dispatch(
            disaster_type=classification_res['disaster_type'],
            disaster_conf=classification_res['confidence'],
            person_count=detection_res['person_count'],
            car_count=detection_res['car_count'],
            building_count=detection_res['building_count'],
            animal_count=detection_res['animal_count'],
            pole_count=detection_res.get('pole_count', 0),
            electrocution_risk=detection_res.get('electrocution_risk', False)
        )

        total_latency_ms = (time.time() - total_t0) * 1000.0

        return {
            'raw_image': raw_rgb,
            'annotated_image': detection_res['annotated_image'],
            'disaster_type': classification_res['disaster_type'],
            'confidence': classification_res['confidence'],
            'probabilities': classification_res['probabilities'],
            'person_count': detection_res['person_count'],
            'car_count': detection_res['car_count'],
            'building_count': detection_res['building_count'],
            'animal_count': detection_res['animal_count'],
            'pole_count': detection_res.get('pole_count', 0),
            'electrocution_risk': detection_res.get('electrocution_risk', False),
            'detections': detection_res['detections'],
            'tactical': tactical_res,
            'metrics': {
                'classification_latency_ms': classification_res['latency_ms'],
                'detection_latency_ms': detection_res['latency_ms'],
                'total_latency_ms': total_latency_ms,
                'fps': 1000.0 / total_latency_ms if total_latency_ms > 0 else 0
            }
        }


# Quick test routine
if __name__ == '__main__':
    print("Testing DisasterInferenceEngine...")
    engine = DisasterInferenceEngine()
    test_img_path = str(ROOT_DIR / "demo_presets" / "flood_sample.jpg")
    print(f"Testing on {test_img_path}...")
    result = engine.process_image(test_img_path)
    print("\n--- TEST RESULT ---")
    print(f"Disaster Type: {result['disaster_type']} ({result['confidence']:.1f}%)")
    print(f"Persons: {result['person_count']}, Vehicles: {result['car_count']}, Buildings: {result['building_count']}, Animals: {result['animal_count']}")
    print(f"Total Detections: {len(result['detections'])}")
    print(f"Severity: {result['tactical']['severity_title']}")
    print(f"Latency: {result['metrics']['total_latency_ms']:.1f} ms ({result['metrics']['fps']:.1f} FPS)")
    print("Pipeline test completed successfully!")
