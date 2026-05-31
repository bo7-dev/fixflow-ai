"""
FixFlow ML Prediction Service
Flask API for predicting technician assignment success probability
"""

import os
import logging
from datetime import datetime
from typing import List, Dict, Any

from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

app = Flask(__name__)
CORS(app)

# Configuration
MODEL_PATH = os.getenv('MODEL_PATH', 'model.pkl')
DB_URL = os.getenv('DATABASE_URL', 'postgresql://postgres:ahmed@localhost:5432/fixflow_db')

# Load model at startup
model = None
feature_columns = [
    'availability',
    'current_workload_norm',
    'criticality_norm',
    'duration_hours_norm',
    'success_rate_norm',
    'is_principal'
]

def load_model():
    """Load the trained model from disk"""
    global model
    try:
        if os.path.exists(MODEL_PATH):
            model_data = joblib.load(MODEL_PATH)
            # Model is saved as dict with 'model' key
            if isinstance(model_data, dict) and 'model' in model_data:
                model = model_data['model']
                logger.info(f"Model loaded successfully from {MODEL_PATH}")
            else:
                model = model_data  # Direct model save
                logger.info(f"Model loaded directly from {MODEL_PATH}")
        else:
            logger.warning(f"Model file not found at {MODEL_PATH}, predictions will fail")
            model = None
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        model = None

@app.before_request
def ensure_model():
    """Ensure model is loaded before each request"""
    global model
    if model is None:
        load_model()

@app.route('/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'timestamp': datetime.now().isoformat()
    })

@app.route('/predict', methods=['POST'])
def predict_single():
    """
    Predict success probability for a single technician assignment
    
    Request body:
    {
        "availability": true,
        "current_workload": 2,
        "criticality": 3,
        "duration_hours": 4.5,
        "success_rate": 0.85,
        "is_principal": true
    }
    """
    if model is None:
        return jsonify({
            'error': 'Model not loaded',
            'message': 'The ML model is not available. Please train the model first.'
        }), 503
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Extract features
        features = extract_features(data)
        
        # Make prediction
        features_array = np.array(features).reshape(1, -1)
        prediction = model.predict_proba(features_array)[0]
        success_probability = float(prediction[1])  # Probability of class 1 (success)
        
        logger.info(f"Single prediction: {success_probability:.4f}")
        
        return jsonify({
            'success_probability': success_probability,
            'prediction': 1 if success_probability >= 0.5 else 0,
            'confidence': max(success_probability, 1 - success_probability),
            'features_used': dict(zip(feature_columns, features))
        })
        
    except Exception as e:
        logger.error(f"Prediction error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/predict/batch', methods=['POST'])
def predict_batch():
    """
    Predict success probabilities for multiple technician assignments
    
    Request body:
    {
        "assignments": [
            {
                "technician_id": "uuid-1",
                "availability": true,
                "current_workload": 2,
                "criticality": 3,
                "duration_hours": 4.5,
                "success_rate": 0.85,
                "is_principal": true
            },
            ...
        ]
    }
    """
    if model is None:
        return jsonify({
            'error': 'Model not loaded',
            'message': 'The ML model is not available. Please train the model first.'
        }), 503
    
    try:
        data = request.get_json()
        if not data or 'assignments' not in data:
            return jsonify({'error': 'No assignments provided'}), 400
        
        assignments = data['assignments']
        if not assignments:
            return jsonify({'error': 'Empty assignments list'}), 400
        
        results = []
        features_list = []
        
        for assignment in assignments:
            features = extract_features(assignment)
            features_list.append(features)
        
        # Batch prediction
        features_array = np.array(features_list)
        predictions = model.predict_proba(features_array)
        
        for i, assignment in enumerate(assignments):
            success_probability = float(predictions[i][1])
            results.append({
                'technician_id': assignment.get('technician_id'),
                'success_probability': success_probability,
                'prediction': 1 if success_probability >= 0.5 else 0,
                'confidence': max(success_probability, 1 - success_probability)
            })
        
        logger.info(f"Batch prediction: {len(results)} assignments processed")
        
        return jsonify({
            'predictions': results,
            'count': len(results)
        })
        
    except Exception as e:
        logger.error(f"Batch prediction error: {e}")
        return jsonify({'error': str(e)}), 500

def extract_features(data: Dict[str, Any]) -> List[float]:
    """Extract and normalize features from input data"""
    availability = 1.0 if data.get('availability', True) else 0.0
    current_workload = float(data.get('current_workload', 0))
    criticality = float(data.get('criticality', 1))
    duration_hours = float(data.get('duration_hours', 0))
    success_rate = float(data.get('success_rate', 0.5))
    is_principal = 1.0 if data.get('is_principal', False) else 0.0
    
    # Normalize features (simple scaling)
    # Workload: 0-10 range
    normalized_workload = min(current_workload / 10.0, 1.0)
    
    # Criticality: 1-5 range  
    normalized_criticality = (criticality - 1) / 4.0
    
    # Duration: 0-24 hours range
    normalized_duration = min(duration_hours / 24.0, 1.0)
    
    # Success rate is already 0-1
    normalized_success_rate = max(0.0, min(success_rate, 1.0))
    
    return [
        availability,
        normalized_workload,
        normalized_criticality,
        normalized_duration,
        normalized_success_rate,
        is_principal
    ]

if __name__ == '__main__':
    load_model()
    port = int(os.getenv('PORT', 5000))
    debug = os.getenv('FLASK_DEBUG', 'false').lower() == 'true'
    
    logger.info(f"Starting ML Prediction Service on port {port}")
    app.run(host='0.0.0.0', port=port, debug=debug)
