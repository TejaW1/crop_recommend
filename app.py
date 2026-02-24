from flask import Flask, request, render_template
import pickle
import numpy as np
import os

app = Flask(__name__)

# ---------- Load pickle files safely ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

model_path = os.path.join(BASE_DIR, "model.pkl")
sc_path = os.path.join(BASE_DIR, "standscaler.pkl")
mx_path = os.path.join(BASE_DIR, "minmaxscaler.pkl")

model = pickle.load(open(model_path, "rb"))
sc = pickle.load(open(sc_path, "rb"))
mx = pickle.load(open(mx_path, "rb"))

# ---------- Routes ----------
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    # Get form data and convert to float
    N = float(request.form["N"])
    P = float(request.form["P"])
    K = float(request.form["K"])
    temperature = float(request.form["temperature"])
    humidity = float(request.form["humidity"])
    ph = float(request.form["ph"])
    rainfall = float(request.form["rainfall"])

    features = [N, P, K, temperature, humidity, ph, rainfall]
    features_array = np.array(features).reshape(1, -1)

    # Preprocess features
    mx_features = mx.transform(features_array)
    scaled_features = sc.transform(mx_features)

    # Predict
    prediction = int(model.predict(scaled_features)[0])

    # Map prediction to crop name
    crop_dict = {
        1: "Rice", 2: "Maize", 3: "Jute", 4: "Cotton", 5: "Coconut",
        6: "Papaya", 7: "Orange", 8: "Apple", 9: "Muskmelon", 10: "Watermelon",
        11: "Grapes", 12: "Mango", 13: "Banana", 14: "Pomegranate", 15: "Lentil",
        16: "Blackgram", 17: "Mungbean", 18: "Mothbeans", 19: "Pigeonpeas",
        20: "Kidneybeans", 21: "Chickpea", 22: "Coffee"
    }

    crop_name = crop_dict.get(prediction, "Unknown Crop")
    result = f"Recommended Crop: {crop_name}"

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)
