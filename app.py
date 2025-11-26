from flask import Flask, render_template, request
import numpy as np
import pickle
import os

app = Flask(__name__)

# Load trained model and scaler
MODEL_PATH = "model/model.pkl"
SCALER_PATH = "model/scaler.pkl"

try:
    model = pickle.load(open(MODEL_PATH, "rb"))
    scaler = pickle.load(open(SCALER_PATH, "rb"))
except FileNotFoundError:
    print("Error: Model files not found. Please run train_model.py first.")
    model = None
    scaler = None

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    confidence = None
    error = None

    if request.method == "POST":
        if model is None or scaler is None:
            error = "Model not loaded. Please train the model first."
        else:
            try:
                # Collect input features
                features = [
                    float(request.form.get("texts_per_day", 0)),
                    float(request.form.get("initiates_conversation", 0)),
                    float(request.form.get("response_time_minutes", 0)),
                    float(request.form.get("emoji_usage", 0)),
                    float(request.form.get("left_on_read", 0)),
                    float(request.form.get("asked_you_out", 0)),
                    float(request.form.get("plans_date", 0)),
                    float(request.form.get("remembers_details", 0)),
                    float(request.form.get("compliments_you", 0))
                ]

                # Prepare data for prediction
                input_array = np.array([features])
                scaled_input = scaler.transform(input_array)
                
                # Make prediction
                pred = model.predict(scaled_input)[0]
                
                # Get probability if available
                if hasattr(model, 'predict_proba'):
                    proba = model.predict_proba(scaled_input)[0]
                    confidence = round(max(proba) * 100, 1)
                
                prediction = "YES ❤️ She likes you!" if pred == 1 else "NO 💔 She doesn't like you."
                
            except Exception as e:
                error = f"Prediction error: {str(e)}"

    return render_template("index.html", 
                         prediction=prediction, 
                         confidence=confidence,
                         error=error)

@app.route("/about")
def about():
    return render_template("about.html")

if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)