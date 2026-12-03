import av
import cv2
import streamlit as st
from streamlit_webrtc import WebRtcMode, webrtc_streamer
from ultralytics import YOLO

st.set_page_config(page_title="YOLO Object Detection", page_icon="🎯", layout="wide")

CLASS_NAMES = {
    0: "People",
    56: "Chairs",
    66: "Keyboard",
    53: "Pizza",
    20: "Elephant",
}
CLASS_IDS = list(CLASS_NAMES.keys())


@st.cache_resource
def load_model():
    """Load the YOLO model once and reuse it across Streamlit reruns."""
    return YOLO("yolov8n.pt")


class YOLOVideoProcessor:
    def __init__(self, model, confidence):
        self.model = model
        self.confidence = confidence

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        image = frame.to_ndarray(format="bgr24")

        results = self.model(
            image,
            conf=self.confidence,
            classes=CLASS_IDS,
            verbose=False,
        )

        annotated = image.copy()
        counts = {name: 0 for name in CLASS_NAMES.values()}
        total_objects = 0

        for result in results:
            total_objects = len(result.boxes)

            for box in result.boxes:
                class_id = int(box.cls[0])
                class_name = CLASS_NAMES.get(class_id)
                if class_name:
                    counts[class_name] += 1

            # Draw YOLO bounding boxes and labels.
            annotated = result.plot()

        # Add the same object-count information as the notebook.
        lines = [
            f"Total Objects: {total_objects}",
            f"People: {counts['People']}",
            f"Chairs: {counts['Chairs']}",
            f"Keyboard: {counts['Keyboard']}",
            f"Pizza: {counts['Pizza']}",
            f"Elephant: {counts['Elephant']}",
        ]

        y = 30
        for line in lines:
            cv2.putText(
                annotated,
                line,
                (20, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            y += 32

        return av.VideoFrame.from_ndarray(annotated, format="bgr24")


st.title("🎯 Real-Time YOLO Object Detection")
st.write("Allow camera access to detect and count objects in the live video.")

with st.sidebar:
    st.header("Detection Settings")
    confidence = st.slider(
        "Confidence threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.40,
        step=0.05,
    )
    st.caption("The app uses the pretrained YOLOv8n model.")

try:
    model = load_model()
    st.success("YOLOv8 model loaded successfully.")

    webrtc_streamer(
        key="yolo-object-detection",
        mode=WebRtcMode.SENDRECV,
        video_processor_factory=lambda: YOLOVideoProcessor(model, confidence),
        media_stream_constraints={"video": True, "audio": False},
        async_processing=True,
    )

except Exception as error:
    st.error(f"Could not start the object detector: {error}")
    st.info(
        "Check that the dependencies are installed and that your browser "
        "has permission to use the camera."
    )

st.markdown("---")
st.caption(
    "Detected classes: person, chair, keyboard, pizza and elephant. "
    "The first run may take longer because YOLO downloads yolov8n.pt."
)
