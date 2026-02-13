from flask import Flask, render_template, request
import tensorflow as tf
from PIL import Image
import numpy as np
import os

app = Flask(__name__)

# ----------------- Load the trained model -----------------
model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dr_5class_model.h5")
model = tf.keras.models.load_model(model_path)
print(f"Model loaded from: {model_path}")

# 5 DR classes
class_names = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]

# ----------------- Preprocess uploaded image -----------------
def preprocess_image(image):
    image = image.resize((224, 224))  # model input size
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# ----------------- Flask Route -----------------
@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None

    if request.method == "POST":
        file = request.files["file"]  # matches <input name="file">
        original_img = Image.open(file).convert("RGB")
        image = preprocess_image(original_img)

        # Make prediction
        preds = model.predict(image)
        predicted_class = np.argmax(preds, axis=1)[0]
        prediction = class_names[predicted_class]

    return render_template("index.html", prediction=prediction)

# ----------------- Run App -----------------
if __name__ == "__main__":
    app.run(debug=True)
