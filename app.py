from flask import Flask, render_template, request
import numpy as np
import pickle
import os

app = Flask(__name__)

# Get current folder path (important)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load model files
model = pickle.load(open(os.path.join(BASE_DIR, "model.pkl"), "rb"))
scaler = pickle.load(open(os.path.join(BASE_DIR, "scaler.pkl"), "rb"))
label = pickle.load(open(os.path.join(BASE_DIR, "label.pkl"), "rb"))

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get input values
        values = [float(x) for x in request.form.values()]
        data = np.array(values).reshape(1, -1)

        # Scale input
        data = scaler.transform(data)

        # Predict
        prediction = model.predict(data)
        result = label.inverse_transform(prediction)[0]

        # Select image based on prediction
        if "setosa" in result.lower():
            img = "https://upload.wikimedia.org/wikipedia/commons/5/56/Iris_setosa.jpg"
        elif "versicolor" in result.lower():
            img = "https://upload.wikimedia.org/wikipedia/commons/4/41/Iris_versicolor_3.jpg"
        else:
            img = "https://upload.wikimedia.org/wikipedia/commons/9/9f/Iris_virginica.jpg"

        return render_template(
            "index.html",
            prediction_text=f"Predicted Flower: {result}",
            flower_image=img
        )

    except:
        return render_template("index.html", prediction_text="Invalid input!")

if __name__ == "__main__":
    app.run(debug=True)