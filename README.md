# Real-Time Disaster Management — UAV AI Surveillance & Localization

An end-to-end AI system for **real-time disaster classification**, **multi-category object localization**, and **automated emergency dispatch planning** from aerial and camera imagery.

---

## Key Features

- **5-Class Disaster Classification (`Squeeze-ErNET` + Hybrid Hazard Analysis)**
  - Classifies scenes into: `Fire`, `Flooded Areas`, `Collapsed Building`, `Traffic Incident`, and `Normal`.
  - Fuses lightweight Squeeze-ErNET inference with spectral flame/smoke, floodwater surface, and structural edge-entropy features for high accuracy on uploaded and aerial imagery.
- **Multi-Category Object Detection & Tactical Outlines (`TorchVision Faster R-CNN`)**
  - Replaced YOLO with **Faster R-CNN MobileNetV3-Large FPN** (`FasterRCNN_MobileNet_V3_Large_FPN_Weights.DEFAULT`, COCO 80-class backbone) running natively on PyTorch CPU.
  - Detects and outlines:
    - **People / Victims**
    - **Vehicles** (cars, trucks, buses, motorcycles, bicycles, boats, airplanes, trains)
    - **Animals** (dogs, cats, horses, cows, sheep, birds, etc.)
    - **Buildings & Structural Ruins** (via morphological contour & edge analysis)
    - **Active Fire Perimeters**
- **Interactive Command Dashboard (`Streamlit`)**
  - **Image Analysis & Demo Scenarios**: Instant analysis on image upload plus 5 one-click preset scenarios (`Fire`, `Flood`, `Collapse`, `Traffic`, `Normal`).
  - **Live Camera**: Capture live camera frames or preview simulated UAV aerial reconnaissance (`demo_video/disaster.gif`).
  - **Tactical Dispatch & Geospatial Mapping**: Generates severity levels, resource allocation matrices, recommended responder actions, interactive PyDeck maps, and downloadable `.txt` incident briefings.

---

## Tech Stack

- **Deep Learning**: PyTorch, TorchVision (`fasterrcnn_mobilenet_v3_large_fpn`), Squeeze-ErNET
- **Computer Vision**: OpenCV, Pillow, NumPy
- **Dashboard & Visualization**: Streamlit, Altair, PyDeck, Pandas

---

## Project Structure

```text
real-time-disaster-management/
├── app.py                     # Streamlit Command Center UI
├── launch.py                  # App launcher (starts server on localhost:8501)
├── assets/custom.css          # High-contrast light dashboard styling
├── .streamlit/config.toml     # Streamlit theme configuration
├── code/
│   ├── pipeline.py            # DisasterInferenceEngine (Squeeze-ErNET + Faster R-CNN + Scene Reasoner)
│   └── disaster_detection/    # Squeeze-ErNET model architecture & weights
├── demo_presets/              # Sample disaster test images
├── demo_video/disaster.gif    # Simulated UAV aerial feed
├── requirements-fyp.txt
└── requirements-fyp-objdet.txt
```

---

## Setup & Run Locally

### 1. Clone the repository
```bash
git clone https://github.com/dishan-git-jain/real-time-disaster-management.git
cd real-time-disaster-management
```

### 2. Create a virtual environment & install dependencies
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Linux / macOS:
# source venv/bin/activate

pip install -r requirements-fyp.txt
pip install -r requirements-fyp-objdet.txt
```

### 3. Launch the Dashboard
```bash
python launch.py
```
The dashboard will open at **http://localhost:8501**.

> **Note:** On the first run, TorchVision automatically caches the Faster R-CNN MobileNetV3-FPN COCO weights locally under `code/victim_localization/torchvision_cache/`.

---

## Credits & Attribution

- Extended from the original disaster detection research and baseline weights by Siraj Qazi (`qazi0`) and Maryam Sana (`MaryamSana-1998`), based on *EmergencyNet* (IEEE 2020) and the *AIDER* dataset.
- Customized and maintained by **Dishan Jain** ([`dishan-git-jain`](https://github.com/dishan-git-jain)).
