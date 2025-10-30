import streamlit as st
from PIL import Image
import cv2
import numpy as np
import io

st.set_page_config(page_title="Face Detection", layout="wide")

st.title("Face Detection — Streamlit")
st.write("Use the camera widget or upload an image to detect faces and extract them.")

source = st.radio("Image source", ("Camera", "Upload"))

uploaded_image = None
if source == "Camera":
    picture = st.camera_input("Take a picture")
    if picture:
        try:
            uploaded_image = Image.open(picture)
        except Exception as e:
            st.error(f"Could not open camera image: {e}")

else:
    file = st.file_uploader("Upload an image", type=["png","jpg","jpeg"])
    if file:
        try:
            uploaded_image = Image.open(file)
        except Exception as e:
            st.error(f"Could not open uploaded file: {e}")

if uploaded_image is not None:
    st.subheader("Original image")
    st.image(uploaded_image, use_column_width=True)

    # Convert to OpenCV format
    img_cv = cv2.cvtColor(np.array(uploaded_image.convert('RGB')), cv2.COLOR_RGB2BGR)

    # Choose detector
    detector = st.selectbox("Face detector", ("MediaPipe (recommended)", "Haar Cascade"))
    img_out = img_cv.copy()

    if detector.startswith("MediaPipe"):
        # Use MediaPipe Face Detection (handles multiple faces reliably)
        try:
            import mediapipe as mp
            mp_face = mp.solutions.face_detection
            mp_drawing = mp.solutions.drawing_utils

            conf = st.slider("Detection confidence", 0.3, 0.95, 0.6)
            # convert to RGB for mediapipe
            img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
            with mp_face.FaceDetection(model_selection=0, min_detection_confidence=conf) as detector_mp:
                results = detector_mp.process(img_rgb)

            faces = []
            if results.detections:
                h, w, _ = img_cv.shape
                for det in results.detections:
                    bbox = det.location_data.relative_bounding_box
                    x1 = int(bbox.xmin * w)
                    y1 = int(bbox.ymin * h)
                    bw = int(bbox.width * w)
                    bh = int(bbox.height * h)
                    # clamp
                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    bw = max(1, bw)
                    bh = max(1, bh)
                    faces.append((x1, y1, bw, bh))
                    # draw rectangle
                    cv2.rectangle(img_out, (x1, y1), (x1 + bw, y1 + bh), (0, 255, 0), 2)
            st.write(f"Faces detected: {len(faces)}")

        except Exception as e:
            st.error(f"MediaPipe not available or failed: {e}. Falling back to Haar.")
            detector = "Haar Cascade"

    if detector == "Haar Cascade":
        # Load Haar cascade and tune parameters
        cascade = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        face_cascade = cv2.CascadeClassifier(cascade)
        st.write("Cascade loaded (empty()):", face_cascade.empty())

        gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
        scale = st.slider("Haar scaleFactor", 1.01, 1.5, 1.08)
        neighbors = st.slider("Haar minNeighbors", 1, 10, 3)
        min_size = st.slider("Haar minSize (px)", 10, 200, 30)

        faces = face_cascade.detectMultiScale(gray, scaleFactor=scale, minNeighbors=neighbors, minSize=(min_size, min_size))
        st.write(f"Faces detected: {len(faces)}")
        for (x, y, w, h) in faces:
            cv2.rectangle(img_out, (x, y), (x + w, y + h), (0, 255, 0), 2)

    st.subheader("Processed image")
    st.image(cv2.cvtColor(img_out, cv2.COLOR_BGR2RGB), use_column_width=True)

    # Extract faces thumbnails
    if len(faces) > 0:
        st.subheader("Extracted faces")
        cols = st.columns(min(len(faces), 6))
        for i, (x, y, w, h) in enumerate(faces):
            # ensure positive and within bounds
            x1, y1 = max(0, x), max(0, y)
            x2, y2 = min(img_cv.shape[1], x1 + w), min(img_cv.shape[0], y1 + h)
            face = img_cv[y1:y2, x1:x2]
            if face.size == 0:
                continue
            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face_pil = Image.fromarray(face_rgb)
            with cols[i % len(cols)]:
                st.image(face_pil, caption=f"face_{i+1}", use_column_width=True)
    else:
        st.info("No faces found. Try a clearer, frontal photo or lower lighting.")

st.markdown("---")
st.markdown("If camera doesn't work: open the app in a normal browser tab (not VS Code preview), allow camera permission, and use `localhost` URL.")