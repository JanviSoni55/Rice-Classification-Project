from flask import Flask, render_template, request
import tensorflow as tf
from tensorflow.keras.preprocessing import image
import numpy as np
import os

app = Flask(__name__)

# Load model
model = tf.keras.models.load_model("training/model.h5")

# Classes (dataset ke folders ke naam same hone chahiye)
classes = ['Arborio', 'Basmati', 'Jasmine', 'Karacadag', 'Ipsala']

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    file = request.files['file']
    
    if file:
        filepath = os.path.join("static", file.filename)
        file.save(filepath)

        img = image.load_img(filepath, target_size=(224, 224))
        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        prediction = model.predict(img_array)
        result = classes[np.argmax(prediction)]

        return render_template('result.html', prediction=result)

    return "No file uploaded"

if __name__ == '__main__':
    app.run(debug=True)