from flask import Flask, request, render_template
import pickle
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# Initialize Flask app
app = Flask(__name__)

# Load pre-trained model (ensure you've saved the model as 'model.pkl')
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit([[45, 25, 120, 140]], [1])  # Placeholder model fitting for this example

# Define the main route
@app.route('/')
def home():
    return render_template('index.html')  # HTML form for patient input

# Route for prediction
@app.route('/predict', methods=['POST'])
def predict():
    # Extract input data from form
    age = float(request.form['age'])
    bmi = float(request.form['bmi'])
    blood_pressure = float(request.form['blood_pressure'])
    glucose_level = float(request.form['glucose_level'])

    # Create a DataFrame for the input
    input_data = pd.DataFrame([[age, bmi, blood_pressure, glucose_level]],
                              columns=['Age', 'BMI', 'BloodPressure', 'GlucoseLevel'])

    # Predict using the model
    prediction = model.predict(input_data)[0]
    result = "Diabetes" if prediction == 1 else "No Diabetes"

    return render_template('result.html', result=result)

if __name__ == '__main__':
    app.run(debug=True)
