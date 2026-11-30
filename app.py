from flask import Flask, request, jsonify
import joblib

# Create Flask application
app = Flask(__name__)

# Load trained Random Forest model
model = joblib.load("iris_model.pkl")

# Home page
@app.route("/")
def home():
    return "Iris Flower Prediction API is Running!"

# Prediction API
@app.route("/predict", methods=["POST"])
def predict():

    data = request.json
    features = data["features"]

    prediction = model.predict([features])

    return jsonify({
        "prediction": int(prediction[0])
    })

# Run application
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)

