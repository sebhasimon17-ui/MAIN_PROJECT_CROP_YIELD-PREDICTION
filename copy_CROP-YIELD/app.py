from flask import Flask, render_template, request
import pandas as pd
import joblib
import os

app = Flask(__name__)

# Home Page
@app.route('/')
def home():
    return render_template('index.html')


# About Page
@app.route('/about')
def about():
    return render_template('about.html')


# Crop Details Page
@app.route('/details', methods=['POST'])
def details():

    crop = request.form.get('crop')

    if not crop:
        return "Please select a crop"

    return render_template(
        'details.html',
        crop=crop
    )


# Prediction Route
@app.route('/predict', methods=['POST'])
def predict():

    crop = request.form.get('crop')

    if not crop:
        return "Please select a crop"

    # Select the correct model
    model_path = os.path.join(
        'models',
        crop.lower() + '_model.pkl'
    )

    if not os.path.exists(model_path):
        return "Model file not found: " + model_path

    try:

        # Load Selected Crop Model
        model = joblib.load(model_path)

        # Collect User Inputs
        input_details = {
            'Nitrogen': request.form.get('N'),
            'Phosphorus': request.form.get('P'),
            'Potassium': request.form.get('K'),
            'Soil pH': request.form.get('Soil_pH'),
            'Soil Moisture': request.form.get('Soil_Moisture'),
            'Organic Carbon': request.form.get('Organic_Carbon'),
            'Soil Type': request.form.get('Soil_Type'),
            'Temperature': request.form.get('Temperature'),
            'Humidity': request.form.get('Humidity'),
            'Rainfall': request.form.get('Rainfall'),
            'Sunlight Hours': request.form.get('Sunlight_Hours'),
            'Wind Speed': request.form.get('Wind_Speed'),
            'Region': request.form.get('Region'),
            'Altitude': request.form.get('Altitude'),
            'Season': request.form.get('Season'),
            'Irrigation Type': request.form.get('Irrigation_Type'),
            'Fertilizer Used': request.form.get('Fertilizer_Used'),
            'Pesticide Used': request.form.get('Pesticide_Used')
        }

        # Convert Numeric Values
        numeric_columns = [
            'Nitrogen',
            'Phosphorus',
            'Potassium',
            'Soil pH',
            'Soil Moisture',
            'Organic Carbon',
            'Temperature',
            'Humidity',
            'Rainfall',
            'Sunlight Hours',
            'Wind Speed',
            'Altitude',
            'Fertilizer Used',
            'Pesticide Used'
        ]

        for column in numeric_columns:

            if input_details[column] is None or input_details[column] == '':
                if column in ('Humidity', 'Wind Speed', 'Altitude'):
                    input_details[column] = float('nan')
                    continue
                return "Please enter " + column

            input_details[column] = float(input_details[column])

        # Prepare Input Data for ML Model
        input_data = pd.DataFrame([{
            'N': input_details['Nitrogen'],
            'P': input_details['Phosphorus'],
            'K': input_details['Potassium'],
            'Soil_pH': input_details['Soil pH'],
            'Soil_Moisture': input_details['Soil Moisture'],
            'Organic_Carbon': input_details['Organic Carbon'],
            'Soil_Type': input_details['Soil Type'],
            'Temperature': input_details['Temperature'],
            'Humidity': input_details['Humidity'],
            'Rainfall': input_details['Rainfall'],
            'Sunlight_Hours': input_details['Sunlight Hours'],
            'Wind_Speed': input_details['Wind Speed'],
            'Region': input_details['Region'],
            'Altitude': input_details['Altitude'],
            'Season': input_details['Season'],
            'Irrigation_Type': input_details['Irrigation Type'],
            'Fertilizer_Used': input_details['Fertilizer Used'],
            'Pesticide_Used': input_details['Pesticide Used']
        }])

        # Predict Crop Yield
        prediction = model.predict(input_data)[0]

        result_details = {
            'N': input_details['Nitrogen'],
            'P': input_details['Phosphorus'],
            'K': input_details['Potassium'],
            'Fertilizer Used': input_details['Fertilizer Used'],
            'Pesticide Used': input_details['Pesticide Used'],
            'Irrigation Type': input_details['Irrigation Type'],
            'Season': input_details['Season']
        }

        # Result Page
        return render_template(
            'result.html',
            crop=crop,
            prediction=float(prediction),
            input_details=result_details
        )

    except ValueError as e:
        return "Please enter valid numeric values. " + str(e)

    except Exception as e:
        return "Prediction Error: " + str(e)


if __name__ == '__main__':
    app.run(debug=True)

