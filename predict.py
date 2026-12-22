import tensorflow as tf
import numpy as np
from pathlib import Path

# Load trained model
MODEL_PATH = "models/leaflens_model.keras"

model = tf.keras.models.load_model(MODEL_PATH)

# Image settings
IMG_SIZE = (128, 128)

# Class names
DATA_DIR = Path("data/raw")

class_names = sorted([
    folder.name
    for folder in DATA_DIR.iterdir()
    if folder.is_dir()
])

print("LeafLens Model Loaded Successfully!")

# Image prediction function
def predict_leaf(image_path):

    img = tf.keras.utils.load_img(
        image_path,
        target_size=IMG_SIZE
    )

    img_array = tf.keras.utils.img_to_array(img)

    img_array = tf.expand_dims(img_array, 0)

    predictions = model.predict(img_array, verbose=0)

    score = predictions[0]

    predicted_class = class_names[np.argmax(score)]

    confidence = 100 * np.max(score)

    print("\nLeafLens Prediction")
    print("-------------------")
    print("Leaf Category:", predicted_class)
    print("Confidence:", round(float(confidence), 2), "%")


# Enter image path
image_path = input("Enter leaf image path: ")

if Path(image_path).is_file():
    predict_leaf(image_path)
else:
    print("Error: Image not found!")