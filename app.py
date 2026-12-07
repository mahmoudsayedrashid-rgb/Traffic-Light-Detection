import cv2
import numpy as np
import streamlit as st
from PIL import Image, ImageOps
from ultralytics import YOLO

TRAFFIC_LIGHT_CLASS = 9  # "traffic light" in COCO
BOX_COLORS = {"Red": (255, 0, 0), "Yellow": (255, 200, 0),
              "Green": (0, 200, 0), "Unknown": (128, 128, 128)}


@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")  # downloaded automatically on first run


def light_color(crop_rgb):
    """Estimate the lit color by counting bright, saturated pixels."""
    hsv = cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    lit = (s > 90) & (v > 150)
    counts = {
        "Red": np.sum(lit & ((h <= 10) | (h >= 160))),
        "Yellow": np.sum(lit & (h > 10) & (h <= 35)),
        "Green": np.sum(lit & (h >= 40) & (h <= 100)),
    }
    best = max(counts, key=counts.get)
    return best if counts[best] > 0.01 * h.size else "Unknown"


st.set_page_config(page_title="Traffic Light Detection", page_icon="🚦")
st.title("🚦 Traffic Light Detection")

confidence = st.sidebar.slider("Confidence", 0.05, 0.95, 0.25, 0.05)
source = st.sidebar.radio("Input", ["Upload image", "Camera"])

if source == "Upload image":
    file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])
else:
    file = st.camera_input("Take a photo")

if file:
    image = np.array(ImageOps.exif_transpose(Image.open(file)).convert("RGB"))
    # Ultralytics expects BGR for NumPy input
    result = load_model().predict(
        image[..., ::-1].copy(), conf=confidence,
        classes=[TRAFFIC_LIGHT_CLASS], verbose=False)[0]

    output = image.copy()
    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            continue
        color = light_color(crop)
        score = float(box.conf[0])
        cv2.rectangle(output, (x1, y1), (x2, y2), BOX_COLORS[color], 3)
        cv2.putText(output, f"{color} {score:.2f}", (x1, max(y1 - 8, 20)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, BOX_COLORS[color], 2)
        detections.append({"Color": color, "Confidence": round(score, 2)})

    st.image(output)
    if detections:
        st.table(detections)
    else:
        st.warning("No traffic lights found. Try lowering the confidence.")
