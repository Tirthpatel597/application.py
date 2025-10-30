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

    # Load Haar cascade
    cascade = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
    face_cascade = cv2.CascadeClassifier(cascade)
    st.write("Cascade loaded (empty()):", face_cascade.empty())

    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)

    # Detect faces
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30,30))
    st.write(f"Faces detected: {len(faces)}")

    # Draw rectangles
    img_out = img_cv.copy()
    for (x, y, w, h) in faces:
        cv2.rectangle(img_out, (x,y), (x+w, y+h), (0,255,0), 2)

    st.subheader("Processed image")
    st.image(cv2.cvtColor(img_out, cv2.COLOR_BGR2RGB), use_column_width=True)

    if len(faces) > 0:
        st.subheader("Extracted faces")
        cols = st.columns(min(len(faces), 6))
        # load eye cascade (optional)
        eye_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_eye.xml')
        for i, (x, y, w, h) in enumerate(faces):
            face = img_cv[y:y+h, x:x+w]
            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face_pil = Image.fromarray(face_rgb)
            with cols[i % len(cols)]:
                st.image(face_pil, caption=f"face_{i+1}", use_column_width=True)

            # detect eyes inside the face ROI and draw on the processed image
            try:
                roi_gray = gray[y:y+h, x:x+w]
                roi_color = img_out[y:y+h, x:x+w]
                eyes = eye_cascade.detectMultiScale(roi_gray, scaleFactor=1.1, minNeighbors=5)
                for (ex, ey, ew, eh) in eyes:
                    cv2.rectangle(roi_color, (ex, ey), (ex + ew, ey + eh), (255, 0, 0), 2)
            except Exception:
                # ignore eye detection errors
                pass
    else:
        st.info("No faces found. Try a clearer, frontal photo or lower lighting.")

st.markdown("---")
st.markdown("If camera doesn't work: open the app in a normal browser tab (not VS Code preview), allow camera permission, and use `localhost` URL.")