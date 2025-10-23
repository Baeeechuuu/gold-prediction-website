from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import os
from datetime import datetime

app = Flask(__name__)

# Load model and scalers if they exist
MODEL_PATH = 'model.pkl'
SCALER_X_PATH = 'scaler_x.pkl'
SCALER_Y_PATH = 'scaler_y.pkl'

model = None
scaler_x = None
scaler_y = None
feature_columns = None

def load_model():
    global model, scaler_x, scaler_y, feature_columns
    try:
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH, 'rb') as f:
                model = pickle.load(f)
            with open(SCALER_X_PATH, 'rb') as f:
                scaler_x = pickle.load(f)
            with open(SCALER_Y_PATH, 'rb') as f:
                scaler_y = pickle.load(f)
            with open('feature_columns.pkl', 'rb') as f:
                feature_columns = pickle.load(f)
            print("Model loaded successfully!")
            return True
    except Exception as e:
        print(f"Error loading model: {e}")
    return False

# Try to load model on startup
load_model()

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict')
def predict_page():
    return render_template('predict.html')

@app.route('/about')
def about():
    return render_template('about.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        if model is None:
            return jsonify({
                'error': 'Model belum dilatih. Silakan latih model terlebih dahulu.'
            }), 400
        
        data = request.get_json()
        
        # Extract features from request
        features = {
            'SPX': float(data.get('spx', 0)),
            'USO': float(data.get('uso', 0)),
            'SLV': float(data.get('slv', 0)),
            'EUR/USD': float(data.get('eurusd', 0))
        }
        
        # Create DataFrame with features
        input_df = pd.DataFrame([features])
        
        # Ensure columns match training data
        for col in feature_columns:
            if col not in input_df.columns:
                input_df[col] = 0
        
        input_df = input_df[feature_columns]
        
        # Scale features
        input_scaled = scaler_x.transform(input_df)
        
        # Make prediction
        prediction_scaled = model.predict(input_scaled)
        
        # Inverse transform to get actual price
        prediction = scaler_y.inverse_transform(prediction_scaled.reshape(-1, 1))[0][0]
        
        # Convert numpy float32 to Python float
        prediction_value = float(prediction)
        
        return jsonify({
            'prediction': round(prediction_value, 2),
            'success': True
        })
    
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'error': f'Error saat melakukan prediksi: {str(e)}',
            'success': False
        }), 400

@app.route('/api/train', methods=['POST'])
def train_model():
    try:
        from model_training import train_and_save_model
        
        result = train_and_save_model()
        
        if result['success']:
            load_model()
            return jsonify(result)
        else:
            return jsonify(result), 400
    
    except Exception as e:
        return jsonify({
            'error': f'Error saat melatih model: {str(e)}',
            'success': False
        }), 400

@app.route('/api/data-stats')
def data_stats():
    try:
        data = pd.read_csv('gld_price_data.csv')
        
        stats = {
            'total_records': len(data),
            'date_range': {
                'start': data['Date'].min(),
                'end': data['Date'].max()
            },
            'gld_stats': {
                'min': float(data['GLD'].min()),
                'max': float(data['GLD'].max()),
                'mean': float(data['GLD'].mean()),
                'current': float(data['GLD'].iloc[-1])
            },
            'features': list(data.columns)
        }
        
        return jsonify(stats)
    
    except Exception as e:
        return jsonify({
            'error': f'Error membaca data: {str(e)}'
        }), 400

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)

