import streamlit as st
from ultralytics import YOLO
from PIL import Image
import cv2
import tempfile
import os
import subprocess
import shutil

# =========================================
# PAGE CONFIGURATION
# =========================================
st.set_page_config(
    page_title="Military Vision",
    page_icon="🎯",
    layout="wide"
)

# =========================================
# MODEL
# =========================================
@st.cache_resource
def load_model():
    return YOLO("best.pt")

model = load_model()

# =========================================
# FFMPEG PATH
# =========================================
# Automatically finds FFmpeg on the hosting server
FFMPEG_PATH = shutil.which("ffmpeg")

# =========================================
# CUSTOM CSS
# =========================================
st.markdown("""
<style>

.stApp {
    background-color: #080808;
    color: white;
}

header[data-testid="stHeader"] {
    background-color: #080808;
}

.block-container {
    max-width: 1100px;
    padding-top: 3rem;
}

h1, h2, h3, p, label {
    color: white !important;
}

.main-title {
    text-align: center;
    color: #e50914;
    font-size: 42px;
    font-weight: 900;
    letter-spacing: 3px;
}

.sub-title {
    text-align: center;
    color: #888888;
    font-size: 13px;
    letter-spacing: 4px;
    margin-bottom: 35px;
}

div[data-testid="stFileUploader"] {
    background: #151515;
    border: 2px dashed #8b1118;
    border-radius: 15px;
    padding: 25px;
}

div.stButton > button {
    background: #c40012;
    color: white;
    border: none;
    border-radius: 8px;
    height: 48px;
    font-size: 16px;
    font-weight: bold;
    width: 100%;
}

div.stButton > button:hover {
    background: #f00018;
    color: white;
}

div[data-testid="stMetric"] {
    background: #151515;
    border: 1px solid #8b1118;
    border-radius: 10px;
    padding: 15px;
}

hr {
    border-color: #501014;
}

</style>
""", unsafe_allow_html=True)

# =========================================
# HEADER
# =========================================
st.markdown(
    '<div class="main-title">MILITARY VISION</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">YOLOv8 OBJECT DETECTION SYSTEM</div>',
    unsafe_allow_html=True
)

st.markdown("---")

# =========================================
# UPLOAD
# =========================================
st.markdown(
    "<h3 style='text-align:center;'>UPLOAD IMAGE OR VIDEO</h3>",
    unsafe_allow_html=True
)

uploaded_file = st.file_uploader(
    "Choose an image or video",
    type=["jpg", "jpeg", "png", "mp4", "avi", "mov", "mkv"],
    label_visibility="collapsed"
)

confidence = st.slider(
    "CONFIDENCE THRESHOLD",
    min_value=0.0,
    max_value=1.0,
    value=0.50,
    step=0.05
)

# =========================================
# DETECTION
# =========================================
if uploaded_file is not None:

    extension = os.path.splitext(uploaded_file.name)[1].lower()

    is_image = extension in [".jpg", ".jpeg", ".png"]

    st.markdown(f"**Selected file:** `{uploaded_file.name}`")

    if is_image:
        image = Image.open(uploaded_file).convert("RGB")
        st.image(image, caption="Uploaded Image", width="stretch")

    else:
        video_bytes = uploaded_file.getvalue()
        st.video(video_bytes)

    # =====================================
    # RUN DETECTION BUTTON
    # =====================================
    if st.button("RUN DETECTION", type="primary"):

        # =================================
        # IMAGE DETECTION
        # =================================
        if is_image:

            with st.spinner("Detecting objects..."):

                results = model.predict(
                    source=image,
                    conf=confidence,
                    verbose=False
                )

                annotated = cv2.cvtColor(
                    results[0].plot(),
                    cv2.COLOR_BGR2RGB
                )

            st.markdown("---")
            st.markdown("### DETECTION RESULT")

            st.image(
                annotated,
                width="stretch"
            )

            boxes = results[0].boxes

            if boxes is not None and len(boxes) > 0:

                st.success(
                    f"{len(boxes)} object(s) detected."
                )

                for box in boxes:

                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    score = float(box.conf[0])

                    st.write(
                        f"**{class_name}** — "
                        f"Confidence: {score:.2%}"
                    )

            else:
                st.warning("No objects detected.")

        # =================================
        # VIDEO DETECTION
        # =================================
        else:

            input_path = None
            output_path = None
            h264_path = None
            cap = None
            writer = None

            try:

                # Check FFmpeg
                if not FFMPEG_PATH:
                    raise FileNotFoundError(
                        "FFmpeg is not installed or is not available in PATH. "
                        "Install FFmpeg in the deployment environment."
                    )

                # Save uploaded video
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=extension
                ) as temp_input:

                    temp_input.write(video_bytes)
                    input_path = temp_input.name

                # Open video
                cap = cv2.VideoCapture(input_path)

                if not cap.isOpened():
                    raise ValueError(
                        "Unable to open the uploaded video."
                    )

                fps = cap.get(cv2.CAP_PROP_FPS)

                if not fps or fps <= 0:
                    fps = 25.0

                width = int(
                    cap.get(cv2.CAP_PROP_FRAME_WIDTH)
                )

                height = int(
                    cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
                )

                total_frames = int(
                    cap.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                if width <= 0 or height <= 0:
                    raise ValueError(
                        "Invalid video dimensions."
                    )

                # Temporary output video
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_output:

                    output_path = temp_output.name

                # Create video writer
                writer = cv2.VideoWriter(
                    output_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    fps,
                    (width, height)
                )

                if not writer.isOpened():
                    raise ValueError(
                        "Unable to create output video."
                    )

                # Processing interface
                st.markdown("---")
                st.markdown("### PROCESSING VIDEO")

                progress = st.progress(0)
                status = st.empty()

                frame_count = 0
                detection_count = 0
                class_counts = {}

                # Process frames
                while True:

                    ret, frame = cap.read()

                    if not ret:
                        break

                    results = model.predict(
                        source=frame,
                        conf=confidence,
                        verbose=False
                    )

                    annotated_frame = results[0].plot()

                    writer.write(annotated_frame)

                    boxes = results[0].boxes

                    if boxes is not None:

                        for class_id in boxes.cls.tolist():

                            name = model.names[int(class_id)]

                            class_counts[name] = (
                                class_counts.get(name, 0) + 1
                            )

                            detection_count += 1

                    frame_count += 1

                    if total_frames > 0:

                        progress.progress(
                            min(frame_count / total_frames, 1.0)
                        )

                    status.write(
                        f"Processing frame "
                        f"{frame_count} / {total_frames}"
                    )

                # Release video resources
                cap.release()
                writer.release()

                cap = None
                writer = None

                # =================================
                # CONVERT TO H.264
                # =================================
                h264_path = output_path.replace(
                    ".mp4",
                    "_h264.mp4"
                )

                status.write(
                    "Converting video to browser-compatible format..."
                )

                conversion = subprocess.run(
                    [
                        FFMPEG_PATH,
                        "-y",
                        "-i", output_path,
                        "-c:v", "libx264",
                        "-preset", "ultrafast",
                        "-pix_fmt", "yuv420p",
                        "-movflags", "+faststart",
                        "-an",
                        h264_path
                    ],
                    capture_output=True,
                    text=True
                )

                if conversion.returncode != 0:
                    raise RuntimeError(
                        "FFmpeg conversion failed:\n"
                        + conversion.stderr[-2000:]
                    )

                if not os.path.exists(h264_path):
                    raise RuntimeError(
                        "Converted video file was not created."
                    )

                # =================================
                # DISPLAY RESULT
                # =================================
                with open(h264_path, "rb") as video_file:
                    processed_video = video_file.read()

                st.markdown("---")
                st.markdown("### PROCESSED VIDEO")

                st.video(
                    processed_video,
                    format="video/mp4"
                )

                st.download_button(
                    label="DOWNLOAD PROCESSED VIDEO",
                    data=processed_video,
                    file_name="detection_result.mp4",
                    mime="video/mp4"
                )

                # =================================
                # SUMMARY
                # =================================
                st.markdown("---")
                st.markdown("### DETECTION SUMMARY")

                col1, col2 = st.columns(2)

                col1.metric(
                    "PROCESSED FRAMES",
                    frame_count
                )

                col2.metric(
                    "TOTAL DETECTIONS",
                    detection_count
                )

                for name, count in class_counts.items():

                    st.write(
                        f"**{name}:** {count}"
                    )

                status.success(
                    "Video detection completed successfully!"
                )

            except Exception as error:

                st.error(
                    f"Video processing failed: {error}"
                )

            finally:

                if cap is not None:
                    cap.release()

                if writer is not None:
                    writer.release()

                # Remove temporary files
                for path in [
                    input_path,
                    output_path,
                    h264_path
                ]:

                    if path and os.path.exists(path):
                        os.remove(path)

# =========================================
# EMPTY STATE
# =========================================
else:

    st.markdown(
        """
        <div style="
            text-align:center;
            color:#777;
            padding:45px 10px;
            border:1px solid #501014;
            border-radius:12px;
            background:#111;
            margin-top:20px;">

            <div style="
                font-size:45px;
                color:#c40012;">
                +
            </div>

            <p>Upload an image or video to start detection</p>

        </div>
        """,
        unsafe_allow_html=True
    )