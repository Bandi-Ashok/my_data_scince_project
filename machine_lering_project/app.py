# app.py
from flask import Flask, request, jsonify
import pandas as pd
import joblib
import pickle

app = Flask(__name__)

# Load model at startup
model = joblib.load('return_prediction_model.pkl')
with open('feature_columns.pkl', 'rb') as f:
    feature_columns = pickle.load(f)

def preprocess_single_order(order_data):
    """Preprocess single order data for prediction"""
    df = pd.DataFrame([order_data])
    
    # Convert to datetime
    df['OrderDate'] = pd.to_datetime(df['OrderDate'])
    
    # Add engineered features
    df['OrderDayOfWeek'] = df['OrderDate'].dt.dayofweek
    df['IsWeekend'] = (df['OrderDayOfWeek'] >= 5).astype(int)
    df['OrderMonth'] = df['OrderDate'].dt.month
    df['OrderQuarter'] = df['OrderDate'].dt.quarter
    df['DiscountAmount'] = df['DiscountApplied'] * df['PricePerUnit']
    
    # Handle missing categorical columns by filling with 0
    X = df[feature_columns]
    return X

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get JSON data from request
        order_data = request.json
        
        # Preprocess
        X = preprocess_single_order(order_data)
        
        # Predict
        prediction = model.predict(X)[0]
        probability = model.predict_proba(X)[0][1]
        
        # Return result
        result = {
            'prediction': int(prediction),
            'probability': float(probability),
            'risk_level': 'High' if probability > 0.7 else 'Medium' if probability > 0.3 else 'Low',
            'message': 'This order is likely to be returned' if prediction == 1 else 'This order is likely to be kept'
        }
        
        return jsonify(result)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/predict_batch', methods=['POST'])
def predict_batch():
    try:
        # Get batch of orders
        orders = request.json
        
        results = []
        for order in orders:
            X = preprocess_single_order(order)
            prediction = model.predict(X)[0]
            probability = model.predict_proba(X)[0][1]
            
            results.append({
                'order_id': order.get('OrderID'),
                'prediction': int(prediction),
                'probability': float(probability)
            })
        
        return jsonify(results)
    
    except Exception as e:
        return jsonify({'error': str(e)}), 400

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'healthy', 'model_loaded': True})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)