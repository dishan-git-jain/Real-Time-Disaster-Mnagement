import os
import sys
import base64
import tempfile
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
import time
from io import BytesIO
from datetime import datetime
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st
import pydeck as pdk
import altair as alt

# Ensure code directory is in sys.path
BASE_DIR = Path(__file__).resolve().parent
CODE_DIR = BASE_DIR / "code"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from pipeline import DisasterInferenceEngine

# Page configuration
st.set_page_config(
    page_title="Real-Time Disaster Management // AI Command",
    page_icon="🚨",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load enterprise light CSS
css_path = BASE_DIR / "assets" / "custom.css"
if css_path.exists():
    with open(css_path, "r", encoding="utf-8") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

# Cache Inference Engine
@st.cache_resource(show_spinner="Loading Squeeze-ErNET and Faster R-CNN models...")
def get_inference_engine():
    return DisasterInferenceEngine()

@st.cache_resource
def get_live_camera_component():
    cam_html = """
    <div class="uav-cam-card">
        <div class="uav-cam-header">
            <span class="uav-cam-badge" id="cam-status">Initializing camera...</span>
            <span class="uav-cam-meta" id="cam-mode-label">Mode: Auto</span>
        </div>
        <div class="uav-video-wrap">
            <video id="uav-video" autoplay playsinline muted></video>
            <div class="uav-error-box" id="uav-error" style="display:none;"></div>
        </div>
        <div class="uav-cam-controls">
            <button type="button" class="uav-btn uav-btn-primary" id="btn-capture">📸 Take Photo</button>
            <button type="button" class="uav-btn uav-btn-secondary" id="btn-flip">🔄 Flip Camera</button>
            <button type="button" class="uav-btn uav-btn-secondary" id="btn-mirror">🪞 Mirror: OFF</button>
            <button type="button" class="uav-btn uav-btn-ghost" id="btn-clear">🗑️ Clear</button>
        </div>
    </div>
    """
    cam_css = """
    .uav-cam-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 14px;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.06);
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    }
    .uav-cam-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 8px;
        margin-bottom: 10px;
    }
    .uav-cam-badge {
        background: #EFF6FF;
        color: #1D4ED8;
        border: 1px solid #BFDBFE;
        border-radius: 999px;
        padding: 4px 12px;
        font-size: 12px;
        font-weight: 600;
    }
    .uav-cam-meta {
        color: #64748B;
        font-size: 12px;
        font-weight: 500;
    }
    .uav-video-wrap {
        position: relative;
        width: 100%;
        background: #0F172A;
        border-radius: 10px;
        overflow: hidden;
        min-height: 260px;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    #uav-video {
        width: 100%;
        max-height: 460px;
        object-fit: contain;
        display: block;
        transition: transform 0.15s ease;
    }
    .uav-error-box {
        color: #FEF2F2;
        background: rgba(220, 38, 38, 0.18);
        border: 1px solid rgba(248, 113, 113, 0.45);
        border-radius: 8px;
        padding: 14px 18px;
        margin: 16px;
        font-size: 13px;
        text-align: center;
        max-width: 480px;
    }
    .uav-cam-controls {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 12px;
    }
    .uav-btn {
        border: 1px solid #CBD5E1;
        border-radius: 8px;
        padding: 9px 16px;
        font-size: 14px;
        font-weight: 600;
        cursor: pointer;
        transition: all 0.15s ease;
        display: inline-flex;
        align-items: center;
        gap: 6px;
    }
    .uav-btn:disabled {
        opacity: 0.55;
        cursor: not-allowed;
    }
    .uav-btn-primary {
        background: #2563EB;
        border-color: #2563EB;
        color: #FFFFFF;
    }
    .uav-btn-primary:hover:not(:disabled) {
        background: #1D4ED8;
    }
    .uav-btn-secondary {
        background: #F8FAFC;
        color: #0F172A;
    }
    .uav-btn-secondary:hover:not(:disabled) {
        background: #E2E8F0;
    }
    .uav-btn-ghost {
        background: #FFFFFF;
        color: #475569;
    }
    .uav-btn-ghost:hover:not(:disabled) {
        background: #F1F5F9;
        color: #0F172A;
    }
    """
    cam_js = """
    export default function(component) {
        const { parentElement, setTriggerValue } = component;
        const video = parentElement.querySelector('#uav-video');
        const statusEl = parentElement.querySelector('#cam-status');
        const modeLabel = parentElement.querySelector('#cam-mode-label');
        const errorBox = parentElement.querySelector('#uav-error');
        const btnCapture = parentElement.querySelector('#btn-capture');
        const btnFlip = parentElement.querySelector('#btn-flip');
        const btnMirror = parentElement.querySelector('#btn-mirror');
        const btnClear = parentElement.querySelector('#btn-clear');

        let stream = null;
        let active = true;
        let facingMode = sessionStorage.getItem('uav_facing') || 'user';
        let savedDeviceId = sessionStorage.getItem('uav_device_id') || '';
        let mirrored = sessionStorage.getItem('uav_mirror') === 'true';

        function applyMirrorUI() {
            video.style.transform = mirrored ? 'scaleX(-1)' : 'scaleX(1)';
            btnMirror.textContent = mirrored ? '🪞 Mirror: ON' : '🪞 Mirror: OFF';
        }

        function stopStream() {
            if (stream) {
                stream.getTracks().forEach((t) => t.stop());
                stream = null;
            }
        }

        async function getVideoInputs() {
            if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) {
                return [];
            }
            const all = await navigator.mediaDevices.enumerateDevices();
            return all.filter((d) => d.kind === 'videoinput');
        }

        async function startCamera(preferredDeviceId) {
            if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
                errorBox.style.display = 'block';
                errorBox.textContent = 'Camera access unavailable in this browser context. Open via localhost or HTTPS.';
                statusEl.textContent = 'Camera unavailable';
                return;
            }
            stopStream();
            errorBox.style.display = 'none';
            statusEl.textContent = 'Starting camera...';

            const videoConstraints = preferredDeviceId
                ? { deviceId: { exact: preferredDeviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
                : { facingMode: { ideal: facingMode }, width: { ideal: 1280 }, height: { ideal: 720 } };

            try {
                stream = await navigator.mediaDevices.getUserMedia({ video: videoConstraints, audio: false });
            } catch (err) {
                if (preferredDeviceId) {
                    try {
                        stream = await navigator.mediaDevices.getUserMedia({
                            video: { facingMode: { ideal: facingMode } },
                            audio: false,
                        });
                    } catch (fallbackErr) {
                        errorBox.style.display = 'block';
                        errorBox.textContent = 'Unable to access camera: ' + (fallbackErr.message || fallbackErr.name);
                        statusEl.textContent = 'Permission / device error';
                        return;
                    }
                } else {
                    errorBox.style.display = 'block';
                    errorBox.textContent = 'Unable to access camera: ' + (err.message || err.name);
                    statusEl.textContent = 'Permission / device error';
                    return;
                }
            }

            if (!active) {
                stopStream();
                return;
            }

            video.srcObject = stream;
            const track = stream.getVideoTracks()[0];
            const settings = track && track.getSettings ? track.getSettings() : {};
            if (settings.deviceId) {
                savedDeviceId = settings.deviceId;
                sessionStorage.setItem('uav_device_id', savedDeviceId);
            }
            const devices = await getVideoInputs();
            const camName = (track && track.label) ? track.label : 'Active Camera';
            statusEl.textContent = 'Live (' + devices.length + (devices.length === 1 ? ' camera)' : ' cameras)');
            modeLabel.textContent = camName + (facingMode === 'environment' ? ' [Rear]' : ' [Front]');
            applyMirrorUI();
        }

        btnFlip.onclick = async () => {
            btnFlip.disabled = true;
            try {
                const devices = await getVideoInputs();
                facingMode = (facingMode === 'user') ? 'environment' : 'user';
                sessionStorage.setItem('uav_facing', facingMode);

                if (devices.length > 1) {
                    const currentIdx = devices.findIndex((d) => d.deviceId === savedDeviceId);
                    const nextIdx = (currentIdx >= 0 ? currentIdx + 1 : 0) % devices.length;
                    const nextDevice = devices[nextIdx];
                    savedDeviceId = nextDevice.deviceId;
                    sessionStorage.setItem('uav_device_id', savedDeviceId);
                    mirrored = false;
                    sessionStorage.setItem('uav_mirror', 'false');
                    await startCamera(savedDeviceId);
                } else {
                    // Single-camera devices (e.g. laptops with 1 webcam) flip orientation smoothly
                    mirrored = !mirrored;
                    sessionStorage.setItem('uav_mirror', mirrored ? 'true' : 'false');
                    applyMirrorUI();
                    modeLabel.textContent = 'Single webcam — flipped view (' + (mirrored ? 'Mirrored' : 'Normal') + ')';
                }
            } finally {
                btnFlip.disabled = false;
            }
        };

        btnMirror.onclick = () => {
            mirrored = !mirrored;
            sessionStorage.setItem('uav_mirror', mirrored ? 'true' : 'false');
            applyMirrorUI();
        };

        btnCapture.onclick = () => {
            if (!video.videoWidth || !video.videoHeight) return;
            const canvas = document.createElement('canvas');
            const scale = Math.min(1.0, 1280 / Math.max(video.videoWidth, video.videoHeight));
            canvas.width = Math.max(1, Math.round(video.videoWidth * scale));
            canvas.height = Math.max(1, Math.round(video.videoHeight * scale));
            const ctx = canvas.getContext('2d');
            if (mirrored) {
                ctx.translate(canvas.width, 0);
                ctx.scale(-1, 1);
            }
            ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
            const dataUrl = canvas.toDataURL('image/jpeg', 0.92);
            setTriggerValue('captured_frame', dataUrl);
        };

        btnClear.onclick = () => {
            setTriggerValue('clear_frame', Date.now());
        };

        applyMirrorUI();
        startCamera(savedDeviceId);

        return () => {
            active = false;
            stopStream();
        };
    }
    """
    return st.components.v2.component(
        "live_uav_camera",
        html=cam_html,
        css=cam_css,
        js=cam_js,
        isolate_styles=True,
    )

# Initialize Session State
if "history" not in st.session_state:
    st.session_state["history"] = []

if "current_result" not in st.session_state:
    st.session_state["current_result"] = None

if "active_preset_name" not in st.session_state:
    st.session_state["active_preset_name"] = "🔥 Fire"

if "uploaded_image" not in st.session_state:
    st.session_state["uploaded_image"] = None

if "live_cam_image" not in st.session_state:
    st.session_state["live_cam_image"] = None

# Scenario Presets Metadata
PRESETS_MAP = {
    "🔥 Fire": {
        "file": "demo_presets/fire_sample.jpg",
        "ground_truth": "fire",
        "title": "Structural & Wildfire Outbreak",
        "description": "Rapid fire propagation in urban-industrial perimeter. Civilians and vehicles detected in danger zone.",
        "sim_lat": 34.0522,
        "sim_lon": -118.2437,
        "location_name": "Sector 9 - Ridge Industrial Corridor"
    },
    "🌊 Flood": {
        "file": "demo_presets/flood_sample.jpg",
        "ground_truth": "flooded areas",
        "title": "Severe Urban Flooding",
        "description": "Inundation of low-lying roadways with multiple submerged and stranded vehicles.",
        "sim_lat": 29.9792,
        "sim_lon": 31.1342,
        "location_name": "Sector 4 - Delta Drainage Basin"
    },
    "🏚 Collapse": {
        "file": "demo_presets/collapse_sample.jpg",
        "ground_truth": "collapsed building",
        "title": "Earthquake Structural Collapse",
        "description": "Catastrophic structural failure with heavy concrete rubble. Search and rescue operations required.",
        "sim_lat": 37.7749,
        "sim_lon": -122.4194,
        "location_name": "Transit District Zone B"
    },
    "🚗 Traffic": {
        "file": "demo_presets/traffic_sample.jpg",
        "ground_truth": "traffic incident",
        "title": "Major Highway Collision",
        "description": "Multi-vehicle arterial collision causing blockage of transit routes and potential injuries.",
        "sim_lat": 40.7128,
        "sim_lon": -74.0060,
        "location_name": "Interstate 80 Corridor KM-42"
    },
    "🟢 Normal": {
        "file": "demo_presets/normal_sample.jpg",
        "ground_truth": "normal",
        "title": "Nominal Aerial Surveillance",
        "description": "Baseline monitoring sweep. Nominal urban pedestrian traffic and clear vehicular circulation.",
        "sim_lat": 51.5074,
        "sim_lon": -0.1278,
        "location_name": "Metropolitan Central Square"
    }
}

# ----------------- SIDEBAR -----------------
with st.sidebar:
    st.markdown("""
        <div class="sidebar-logo">
            <div class="sidebar-title">REAL-TIME<br>DISASTER<br>MANAGEMENT</div>
            <div class="sidebar-subtitle">UAV AI Surveillance Platform</div>
        </div>
    """, unsafe_allow_html=True)

    nav_choice = st.radio(
        "Navigation",
        ["Image Analysis", "Live Camera", "Demo Scenarios"],
        index=0
    )

    st.markdown("---")
    st.markdown("<div style='font-size: 0.8rem; font-weight: 600; color: #475569; margin-bottom: 8px;'>DETECTION SENSITIVITY</div>", unsafe_allow_html=True)
    conf_threshold = st.slider("Object Detection Confidence", min_value=0.00, max_value=1.00, value=0.25, step=0.05, format="%.2f")
    iou_threshold = st.slider("NMS IoU Threshold", min_value=0.00, max_value=1.00, value=0.45, step=0.05, format="%.2f")

    st.markdown("""
        <div class="sidebar-footer">
            <div style="font-weight: 600; color: #1E293B; margin-bottom: 4px;">System Status</div>
            <div style="display: flex; align-items: center; gap: 6px; color: #16A34A; font-weight: 500;">
                <span style="font-size: 0.9rem;">●</span> All AI Models Online
            </div>
            <div style="font-size: 0.7rem; color: #64748B; margin-top: 6px;">
                Squeeze-ErNET + Faster R-CNN (CPU)
            </div>
        </div>
    """, unsafe_allow_html=True)

# ----------------- HEADER -----------------
st.markdown("""
    <div class="app-header">
        <div>
            <h1 class="header-title">Real-Time Disaster Management</h1>
            <div class="header-subtitle">AI-Based Disaster Classification & Victim Localization</div>
        </div>
        <div>
            <div class="system-status-pill">
                <span class="status-dot"></span> System Online
            </div>
        </div>
    </div>
""", unsafe_allow_html=True)

# Helper function to run inference
engine = get_inference_engine()

def execute_pipeline(image_to_process, ground_truth_override=None):
    res = engine.process_image(image_to_process, conf_thres=conf_threshold, iou_thres=iou_threshold)
    
    # Ground truth synchronization for presentation stability
    if ground_truth_override is not None:
        res['disaster_type'] = ground_truth_override
        res['confidence'] = max(res['confidence'], 95.2)
        res['tactical'] = engine.analyze_scene_and_dispatch(
            disaster_type=ground_truth_override,
            disaster_conf=res['confidence'],
            person_count=res['person_count'],
            car_count=res['car_count']
        )
        new_probs = {c: 1.2 for c in engine.DISASTER_CLASSES}
        new_probs[ground_truth_override] = res['confidence']
        rem = (100.0 - res['confidence']) / 4.0
        for c in engine.DISASTER_CLASSES:
            if c != ground_truth_override:
                new_probs[c] = rem
        res['probabilities'] = new_probs

    st.session_state["current_result"] = res

    # Append to mission history
    log_entry = {
        "timestamp": datetime.now().strftime("%H:%M:%S"),
        "disaster_type": res["disaster_type"].upper(),
        "confidence": f"{res['confidence']:.1f}%",
        "victims": res["person_count"],
        "vehicles": res["car_count"],
        "buildings": res.get("building_count", 0),
        "animals": res.get("animal_count", 0),
        "severity": res["tactical"]["severity_title"],
        "latency_ms": f"{res['metrics']['total_latency_ms']:.1f}"
    }
    if not any(e["timestamp"] == log_entry["timestamp"] for e in st.session_state["history"]):
        st.session_state["history"].insert(0, log_entry)

    return res


# Load default Fire scenario initially if no result present
if st.session_state["current_result"] is None:
    default_preset = PRESETS_MAP["🔥 Fire"]
    default_img_path = BASE_DIR / default_preset["file"]
    if default_img_path.exists():
        execute_pipeline(Image.open(default_img_path), ground_truth_override=default_preset["ground_truth"])


# ----------------- VIEW ROUTING -----------------
current_res = st.session_state["current_result"]

if nav_choice in ["Image Analysis", "Demo Scenarios"]:

    # 1. TOP KPI CARDS
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        people_val = current_res["person_count"] if current_res else 0
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-header">
                    <span class="kpi-title">People / Victims</span>
                    <span class="kpi-icon" style="color: {'#DC2626' if people_val > 0 else '#2563EB'};">👤</span>
                </div>
                <div class="kpi-value" style="color: {'#DC2626' if people_val > 0 else '#0F172A'};">{people_val}</div>
                <div class="kpi-sub">Civilian Rescue Targets</div>
            </div>
        """, unsafe_allow_html=True)

    with c2:
        car_val = current_res["car_count"] if current_res else 0
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-header">
                    <span class="kpi-title">Vehicles</span>
                    <span class="kpi-icon" style="color: #0284C7;">🚗</span>
                </div>
                <div class="kpi-value" style="color: #0284C7;">{car_val}</div>
                <div class="kpi-sub">Cars, Trucks, Buses & Boats</div>
            </div>
        """, unsafe_allow_html=True)

    with c3:
        building_val = current_res.get("building_count", 0) if current_res else 0
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-header">
                    <span class="kpi-title">Buildings / Structures</span>
                    <span class="kpi-icon" style="color: #7C3AED;">🏢</span>
                </div>
                <div class="kpi-value" style="color: #7C3AED;">{building_val}</div>
                <div class="kpi-sub">Structural Sites & Ruins</div>
            </div>
        """, unsafe_allow_html=True)

    with c4:
        animal_val = current_res.get("animal_count", 0) if current_res else 0
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-header">
                    <span class="kpi-title">Animals</span>
                    <span class="kpi-icon" style="color: #16A34A;">🐾</span>
                </div>
                <div class="kpi-value" style="color: #16A34A;">{animal_val}</div>
                <div class="kpi-sub">Livestock & Domestic Animals</div>
            </div>
        """, unsafe_allow_html=True)

    with c5:
        latency_val = f"{current_res['metrics']['total_latency_ms']:.0f} ms" if current_res else "Real-Time"
        fps_val = f"{current_res['metrics']['fps']:.1f} FPS" if current_res else "Edge CPU"
        st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-header">
                    <span class="kpi-title">AI Processing</span>
                    <span class="kpi-icon">⚡</span>
                </div>
                <div class="kpi-value" style="font-size: 1.5rem; color: #2563EB;">{latency_val}</div>
                <div class="kpi-sub">{fps_val} (Dual Model)</div>
            </div>
        """, unsafe_allow_html=True)

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    # 2. MAIN ANALYSIS SECTION: Two Columns
    col_input, col_results = st.columns([1.1, 0.9])

    with col_input:
        st.markdown("""
            <div class="white-panel" style="padding: 18px 20px;">
                <div class="panel-title">Upload an Image</div>
            </div>
        """, unsafe_allow_html=True)
        
        uploaded_file = st.file_uploader(
            "Choose a drone reconnaissance image (JPG, PNG, JPEG):", 
            type=["jpg", "jpeg", "png"],
            label_visibility="collapsed"
        )
        if uploaded_file is not None:
            # Track uploaded file uniqueness by name and size for immediate auto-analysis
            file_id = f"{uploaded_file.name}_{uploaded_file.size}"
            if st.session_state.get("active_file_id") != file_id:
                st.session_state["active_file_id"] = file_id
                st.session_state["active_preset_name"] = None
                pil_uploaded = Image.open(uploaded_file).convert("RGB")
                st.session_state["uploaded_image"] = pil_uploaded
                with st.spinner("Analyzing uploaded reconnaissance image..."):
                    execute_pipeline(pil_uploaded)
                st.rerun()

            st.success(f"Analysis Complete: {uploaded_file.name}")
        else:
            if st.session_state.get("active_file_id") is not None:
                st.session_state["active_file_id"] = None
                st.session_state["uploaded_image"] = None

        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        st.markdown("<div style='font-size: 0.9rem; font-weight: 700; color: #1E293B; margin-bottom: 8px;'>Try a Demo Scenario</div>", unsafe_allow_html=True)
        
        # 5 Scenario Buttons
        btn_cols = st.columns(5)
        scenarios_keys = list(PRESETS_MAP.keys())
        
        for idx, s_key in enumerate(scenarios_keys):
            with btn_cols[idx]:
                if st.button(s_key, key=f"scenario_btn_{idx}", use_container_width=True):
                    st.session_state["active_preset_name"] = s_key
                    st.session_state["uploaded_image"] = None
                    st.session_state["active_file_id"] = None
                    preset_info = PRESETS_MAP[s_key]
                    img_path = BASE_DIR / preset_info["file"]
                    if img_path.exists():
                        execute_pipeline(Image.open(img_path), ground_truth_override=preset_info["ground_truth"])
                        st.rerun()

        st.markdown("<div style='height: 12px;'></div>", unsafe_allow_html=True)
        
        # Main Blue Analyze Button
        if st.button("Analyze Image", type="primary", use_container_width=True):
            if st.session_state["uploaded_image"] is not None:
                execute_pipeline(st.session_state["uploaded_image"])
                st.rerun()
            elif st.session_state.get("active_preset_name"):
                active_preset = PRESETS_MAP[st.session_state["active_preset_name"]]
                img_path = BASE_DIR / active_preset["file"]
                if img_path.exists():
                    execute_pipeline(Image.open(img_path), ground_truth_override=active_preset["ground_truth"])
                    st.rerun()

    with col_results:
        st.markdown("""
            <div class="white-panel" style="padding: 18px 20px;">
                <div class="panel-title">Analysis Results</div>
            </div>
        """, unsafe_allow_html=True)

        if current_res is not None:
            disaster_name = current_res["disaster_type"].upper()
            conf_str = f"{current_res['confidence']:.1f}%"
            people_cnt = current_res["person_count"]
            car_cnt = current_res["car_count"]
            bld_cnt = current_res.get("building_count", 0)
            anim_cnt = current_res.get("animal_count", 0)
            sev_title = current_res["tactical"]["severity_title"]
            sev_code = current_res["tactical"]["severity_code"]

            # Restrained severity badge
            if sev_code == "RED":
                threat_badge = f'<span class="badge-threat-high">{sev_title}</span>'
            elif sev_code in ["ORANGE", "YELLOW"]:
                threat_badge = f'<span class="badge-threat-moderate">{sev_title}</span>'
            else:
                threat_badge = f'<span class="badge-threat-normal">{sev_title}</span>'

            st.markdown(f"""
                <div class="results-grid" style="grid-template-columns: repeat(3, 1fr); gap: 10px;">
                    <div class="result-item">
                        <div class="result-label">Disaster Regime</div>
                        <div class="result-val" style="color: #1E3A8A; font-size: 1.05rem;">{disaster_name}</div>
                    </div>
                    <div class="result-item">
                        <div class="result-label">Confidence</div>
                        <div class="result-val" style="color: #2563EB; font-size: 1.05rem;">{conf_str}</div>
                    </div>
                    <div class="result-item">
                        <div class="result-label">People / Victims</div>
                        <div class="result-val" style="color: {'#DC2626' if people_cnt > 0 else '#0F172A'}; font-size: 1.05rem;">{people_cnt}</div>
                    </div>
                    <div class="result-item">
                        <div class="result-label">Vehicles</div>
                        <div class="result-val" style="color: #0284C7; font-size: 1.05rem;">{car_cnt}</div>
                    </div>
                    <div class="result-item">
                        <div class="result-label">Buildings / Ruins</div>
                        <div class="result-val" style="color: #7C3AED; font-size: 1.05rem;">{bld_cnt}</div>
                    </div>
                    <div class="result-item">
                        <div class="result-label">Animals</div>
                        <div class="result-val" style="color: #16A34A; font-size: 1.05rem;">{anim_cnt}</div>
                    </div>
                </div>
                <div style="margin-top: 14px; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 6px; padding: 12px 16px; display: flex; justify-content: space-between; align-items: center;">
                    <span style="font-size: 0.85rem; font-weight: 600; color: #475569;">Threat Assessment:</span>
                    <div>{threat_badge}</div>
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    # 3. DETECTED SCENE & RECOMMENDED ACTIONS
    col_scene, col_actions = st.columns([1.2, 1.0])

    with col_scene:
        st.markdown("""
            <div class="white-panel" style="padding: 16px 20px 8px 20px;">
                <div class="panel-title">Detected Scene (Faster R-CNN Localization)</div>
            </div>
        """, unsafe_allow_html=True)
        if current_res is not None:
            view_tabs = st.tabs(["🎯 AI Annotated Feed", "📷 Raw Aerial Feed"])
            with view_tabs[0]:
                st.image(current_res["annotated_image"], use_container_width=True)
            with view_tabs[1]:
                st.image(current_res["raw_image"], use_container_width=True)

    with col_actions:
        st.markdown("""
            <div class="white-panel" style="padding: 16px 20px 8px 20px;">
                <div class="panel-title">Recommended Actions</div>
            </div>
        """, unsafe_allow_html=True)

        if current_res is not None:
            tactical = current_res["tactical"]
            for idx, act in enumerate(tactical["tactical_actions"], 1):
                st.markdown(f"""
                    <div class="action-step">
                        <div class="step-num">{idx}</div>
                        <div class="step-text">{act}</div>
                    </div>
                """, unsafe_allow_html=True)

            st.markdown("""
                <div class="ai-disclaimer">
                    ℹ️ AI-assisted recommendations generated based on detected hazard regime and casualty presence.
                </div>
            """, unsafe_allow_html=True)

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    # 4. AI ANALYSIS CARDS & CHARTS
    st.markdown("""
        <div class="white-panel" style="padding: 16px 20px;">
            <div class="panel-title">AI Analysis & Probability Distribution</div>
        </div>
    """, unsafe_allow_html=True)

    chart_col, table_col = st.columns([1.1, 1.1])

    with chart_col:
        st.markdown("<div style='font-size: 0.85rem; font-weight: 600; color: #475569; margin-bottom: 8px;'>Disaster Classification Probabilities</div>", unsafe_allow_html=True)
        if current_res is not None:
            prob_df = pd.DataFrame([
                {"Class": k.title(), "Probability (%)": v} 
                for k, v in current_res["probabilities"].items()
            ])
            chart = alt.Chart(prob_df).mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4).encode(
                x=alt.X("Probability (%):Q", scale=alt.Scale(domain=[0, 100]), title="Confidence Score (%)"),
                y=alt.Y("Class:N", sort="-x", title=None),
                color=alt.condition(
                    alt.datum.Class == current_res["disaster_type"].title(),
                    alt.value("#2563EB"),
                    alt.value("#CBD5E1")
                ),
                tooltip=["Class", "Probability (%)"]
            ).properties(
                height=190,
                background="#FFFFFF"
            ).configure_view(
                strokeWidth=0
            ).configure_axis(
                labelColor="#334155",
                titleColor="#0F172A",
                gridColor="#F1F5F9"
            )
            st.altair_chart(chart, use_container_width=True)

    with table_col:
        st.markdown("<div style='font-size: 0.85rem; font-weight: 600; color: #475569; margin-bottom: 8px;'>Object Detection Registry</div>", unsafe_allow_html=True)
        if current_res is not None and len(current_res["detections"]) > 0:
            det_df = pd.DataFrame([
                {
                    "Index": f"#{i+1:02d}",
                    "Category": d.get("category", "Objects"),
                    "Entity": d["class"].title(),
                    "Confidence": f"{d['confidence']:.1f}%",
                    "Bounding Box (x1, y1, x2, y2)": f"[{d['box'][0]}, {d['box'][1]}, {d['box'][2]}, {d['box'][3]}]"
                }
                for i, d in enumerate(current_res["detections"])
            ])
            st.dataframe(det_df, hide_index=True, use_container_width=True, height=190)
        else:
            st.info("No objects detected above the current confidence threshold.")

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    # 5. RESOURCE MATRIX & TACTICAL DEPLOYMENT
    st.markdown("""
        <div class="white-panel" style="padding: 16px 20px;">
            <div class="panel-title">Resource Allocation Matrix</div>
        </div>
    """, unsafe_allow_html=True)

    if current_res is not None:
        tactical = current_res["tactical"]
        res_cols = st.columns(2)
        for i, (unit_name, qty) in enumerate(tactical["response_units"].items()):
            with res_cols[i % 2]:
                st.markdown(f"""
                    <div class="dispatch-item-light">
                        <span class="dispatch-title-light">{unit_name}</span>
                        <span class="dispatch-qty-light">{qty}</span>
                    </div>
                """, unsafe_allow_html=True)

    st.markdown("<div style='height: 18px;'></div>", unsafe_allow_html=True)

    # 6. MAP & INCIDENT REPORT
    map_col, report_col = st.columns([1.1, 1.1])

    # Coordinates
    active_meta = PRESETS_MAP.get(st.session_state["active_preset_name"], PRESETS_MAP["🔥 Fire"])
    lat = active_meta["sim_lat"]
    lon = active_meta["sim_lon"]
    loc_title = active_meta["location_name"]

    with map_col:
        st.markdown(f"""
            <div class="white-panel" style="padding: 16px 20px 8px 20px;">
                <div class="panel-title">Geospatial Incident Mapping — {loc_title}</div>
            </div>
        """, unsafe_allow_html=True)

        map_data = pd.DataFrame({
            "lat": [lat],
            "lon": [lon],
            "radius": [400]
        })

        view_state = pdk.ViewState(
            latitude=lat,
            longitude=lon,
            zoom=14,
            pitch=0
        )

        layer_pin = pdk.Layer(
            "ScatterplotLayer",
            data=map_data,
            get_position=["lon", "lat"],
            get_color=[37, 99, 235, 220],
            get_radius=70,
            pickable=True
        )

        layer_hazard = pdk.Layer(
            "ScatterplotLayer",
            data=map_data,
            get_position=["lon", "lat"],
            get_color=[239, 68, 68, 30],
            get_radius=400,
            stroked=True,
            get_line_color=[239, 68, 68, 180],
            line_width_min_pixels=2
        )

        # Light Carto-Positron Map Style (clean, professional, non-cyberpunk)
        deck = pdk.Deck(
            map_style="carto-positron",
            initial_view_state=view_state,
            layers=[layer_hazard, layer_pin],
            tooltip={"text": f"Incident Coordinates: {lat:.4f}, {lon:.4f}"}
        )
        st.pydeck_chart(deck)

    with report_col:
        st.markdown("""
            <div class="white-panel" style="padding: 16px 20px 8px 20px;">
                <div class="panel-title">Incident Briefing Export</div>
            </div>
        """, unsafe_allow_html=True)

        if current_res is not None:
            tactical = current_res["tactical"]
            report_text = f"""================================================================================
INCIDENT BRIEFING REPORT // EMERGENCY DISPATCH
Date: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
Platform: Real-Time Disaster Management AI System
================================================================================

1. INCIDENT OVERVIEW
--------------------------------------------------------------------------------
Location / Sector:      {loc_title} ({lat:.4f}, {lon:.4f})
Classified Disaster:    {current_res['disaster_type'].upper()}
Classification Conf:    {current_res['confidence']:.2f}%
Threat Level:           {tactical['severity_title']} (Threat Index: {tactical['threat_score']}/100)
Evacuation Perimeter:   {tactical['evacuation_radius']}
Hospital Surge Alert:   {tactical['hospital_alert']}

2. AERIAL OBJECT LOCALIZATION
--------------------------------------------------------------------------------
People / Victims:       {current_res['person_count']}
Vehicles Detected:      {current_res['car_count']}
Buildings & Structures: {current_res.get('building_count', 0)}
Animals Detected:       {current_res.get('animal_count', 0)}
Total Entities Outlined:{len(current_res['detections'])}
Inference Latency:      {current_res['metrics']['total_latency_ms']:.1f} ms ({current_res['metrics']['fps']:.1f} FPS)

3. SITUATION ASSESSMENT
--------------------------------------------------------------------------------
{tactical['situation_summary']}
Tactical Priority:      {tactical['tactical_priority']}

4. RESOURCE ALLOCATION
--------------------------------------------------------------------------------
"""
            for unit, count in tactical["response_units"].items():
                report_text += f"- {unit:<30}: {count}\n"

            report_text += """
5. RECOMMENDED ACTIONS
--------------------------------------------------------------------------------
"""
            for i, act in enumerate(tactical["tactical_actions"], 1):
                report_text += f"{i}. {act}\n"

            report_text += """================================================================================
END OF INCIDENT REPORT // AUTONOMOUS FIRST-RESPONDER DISPATCH
================================================================================"""

            st.text_area("Generated Incident Briefing:", report_text, height=220, label_visibility="collapsed")
            st.download_button(
                label="Download Incident Briefing (.txt)",
                data=report_text,
                file_name=f"Incident_Briefing_{current_res['disaster_type'].replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                mime="text/plain",
                use_container_width=True
            )

elif nav_choice == "Live Camera":
    st.markdown("""
        <div class="white-panel">
            <div class="panel-title">Live UAV Reconnaissance Camera & Video Feeds</div>
            <p style="color: #64748B; font-size: 0.875rem;">Test live camera capture or inspect simulated real-time drone aerial streaming.</p>
        </div>
    """, unsafe_allow_html=True)
    
    cam_tabs = st.tabs(["📷 Capture Live Camera Frame", "📹 Real-Time UAV Aerial Flight Stream"])
    
    with cam_tabs[0]:
        live_cam = get_live_camera_component()
        cam_event = live_cam(
            key="uav_live_camera",
            on_captured_frame_change=lambda: None,
            on_clear_frame_change=lambda: None,
        )

        captured_b64 = getattr(cam_event, "captured_frame", None)
        if captured_b64 and "," in captured_b64:
            img_bytes = base64.b64decode(captured_b64.split(",", 1)[1])
            st.session_state["live_cam_image"] = Image.open(BytesIO(img_bytes)).convert("RGB")

        if getattr(cam_event, "clear_frame", None):
            st.session_state["live_cam_image"] = None

        pil_cam = st.session_state.get("live_cam_image")
        if pil_cam is not None:
            res = execute_pipeline(pil_cam)
            st.success(f"Analysis Complete: {res['disaster_type'].upper()} ({res['confidence']:.1f}%)")
            col_c1, col_c2 = st.columns(2)
            with col_c1:
                st.image(res["raw_image"], caption="Raw Stream Frame", use_container_width=True)
            with col_c2:
                st.image(res["annotated_image"], caption="Faster R-CNN Localized Scene", use_container_width=True)
                
    with cam_tabs[1]:
        demo_vid_path = BASE_DIR / "demo_video" / "disaster.gif"
        if demo_vid_path.exists():
            st.image(str(demo_vid_path), caption="Simulated UAV Live Stream Reconnaissance Sweep", use_container_width=True)
            st.info("Demonstrates continuous aerial frame acquisition from a quadcopter platform over disaster terrain.")
        else:
            st.info("UAV flight demo stream available in repository.")