import streamlit as st
import cv2
import time
import os
import tempfile
import collections
from models.model_loader import load_models
from utils.detection import process_frame
from utils.dashboard import update_dashboard

# =========================================================
# Setup
# =========================================================
st.set_page_config(page_title="🎦 Smart Surveillance System", layout="wide")
st.title("🎦 Real-Time Surveillance")

# Load models (this will initialize when the app runs)
yolo_general, yolo_fire, clip_model, processor = load_models()

# Sidebar
st.sidebar.markdown("<h2 style='text-align:center; color:#00c3ff;'>SurveilX — AI Surveillance</h2>", unsafe_allow_html=True)
st.sidebar.markdown("---")

detection_mode = st.sidebar.selectbox("🎯 Detection Mode", ["Fight / Loitering / Person", "Fire & Smoke"])
query_text = st.sidebar.text_input("🔍 Text Query (optional)")
blur_privacy = st.sidebar.checkbox("🕶️ Privacy Mode (Blur Faces)", value=True)
conf_threshold = st.sidebar.slider("🎯 YOLO Confidence", 0.1, 1.0, 0.55, 0.05)
fps_mode = st.sidebar.selectbox("⏱️ Playback Speed", ["Fast ⚡", "Normal ⚙️", "Slow 🐢"])
speed_factor = {"Fast ⚡": 0.01, "Normal ⚙️": 0.03, "Slow 🐢": 0.08}[fps_mode]

source_type = st.sidebar.radio("📷 Input Source", ["Webcam", "Upload Video"])
uploaded_file = None
if source_type == "Upload Video":
    uploaded_file = st.sidebar.file_uploader("Upload a video file", type=["mp4", "avi", "mov"])

start_btn = st.sidebar.button("🚀 Start Detection", use_container_width=True)
stop_btn = st.sidebar.button("🛑 Stop", use_container_width=True)

st.sidebar.info("Developed by **Rajababu Ray**")

# Dashboard
col1, col2 = st.columns([3, 2])
frame_placeholder = col1.empty()
col2.subheader("📊 Detection Dashboard")
env_box, fps_box, chart_box, nodetect_box = col2.empty(), col2.empty(), col2.empty(), col2.empty()

alerts_log = collections.deque(maxlen=50)
history = []

# =========================================================
# Video Functions
# =========================================================
def run_stream(source):
    cap = cv2.VideoCapture(source)
    prev_time = time.time()

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        annotated_frame, alerts, class_counter = process_frame(frame, query_text, blur_privacy, conf_threshold,
                                                              detection_mode, yolo_general, yolo_fire, processor, clip_model)

        fps = 1 / (time.time() - prev_time)
        prev_time = time.time()

        update_dashboard(env_box, fps_box, chart_box, class_counter, fps, history)
        if len(class_counter) == 0:
            nodetect_box.warning("❌ No detections found.")
        else:
            nodetect_box.empty()

        frame_placeholder.image(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB), channels="RGB")
        time.sleep(speed_factor)

    cap.release()


def run_uploaded_video(uploaded_file):
    tfile = tempfile.NamedTemporaryFile(delete=False)
    tfile.write(uploaded_file.read())
    run_stream(tfile.name)
    os.remove(tfile.name)

# =========================================================
# Main Logic
# =========================================================
if start_btn:
    if source_type == "Webcam"
        run_stream(0)
    elif uploaded_file:
        run_uploaded_video(uploaded_file)
    else:
        st.warning("Please upload a video or select Webcam mode.")

if stop_btn:
    st.success("🛑 Detection stopped successfully.")
