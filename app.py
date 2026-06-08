from flask import Flask, render_template, request
import numpy as np
import joblib

app = Flask(__name__)

# Load trained model and scaler
model = joblib.load('models/breast_cancer_model.pkl')
scaler = joblib.load('scaler.pkl')


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:

        # Get form values
        radius_mean = float(request.form['radius_mean'])
        texture_mean = float(request.form['texture_mean'])
        perimeter_mean = float(request.form['perimeter_mean'])
        area_mean = float(request.form['area_mean'])
        smoothness_mean = float(request.form['smoothness_mean'])
        compactness_mean = float(request.form['compactness_mean'])

        # Create feature array
        features = np.array([
            [
                radius_mean,
                texture_mean,
                perimeter_mean,
                area_mean,
                smoothness_mean,
                compactness_mean
            ]
        ])

        # Scale features
        scaled_features = scaler.transform(features)

        # Predict
        prediction = model.predict(scaled_features)[0]

        # Prediction probability
        probability = model.predict_proba(scaled_features)[0]
        confidence = round(max(probability) * 100, 2)

        if prediction == 1:
            diagnosis = "Malignant"
            result_class = "danger"
        else:
            diagnosis = "Benign"
            result_class = "success"

        return render_template(
            'index.html',
            prediction_text=diagnosis,
            confidence=confidence,
            result_class=result_class
        )

    except Exception as e:
        return render_template(
            'index.html',
            prediction_text=f"Error: {str(e)}",
            confidence=0,
            result_class="danger"
        )


if __name__ == '__main__':
    app.run(debug=True)