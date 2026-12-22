import streamlit as st
import tensorflow as tf
import numpy as np
from PIL import Image

st.set_page_config(
    page_title="LeafLens",
    page_icon="🌿"
)

st.title("🌿 LeafLens")
st.subheader("Under Changing Light")

st.write(
    "Upload a leaf image to predict its category."
)

MODEL_PATH = "models/leaflens_model.keras"

class_names = [
    "curling_pattern",
    "healthy_appearance",
    "spot_pattern",
    "yellowing_pattern"
]

@st.cache_resource
def load_model():
    return tf.keras.models.load_model(MODEL_PATH)

uploaded_file = st.file_uploader(
    "Upload Leaf Image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    st.image(image, caption="Uploaded Leaf")

    if st.button("Predict Leaf"):
        model = load_model()

        image = image.resize((128, 128))
        image_array = np.array(image)
        image_array = np.expand_dims(image_array, axis=0)

        prediction = model.predict(image_array)

        predicted_class = class_names[
            np.argmax(prediction[0])
        ]

        confidence = 100 * np.max(prediction[0])

        st.success("Prediction Completed!")
        st.write("Leaf Category:", predicted_class)
        st.write("Confidence:", round(float(confidence), 2), "%")