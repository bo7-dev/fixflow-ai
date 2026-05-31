"""
FixFlow ML Model Training Script
Trains a RandomForest classifier to predict technician assignment success
"""

import os
import logging
from typing import Tuple, List

import pandas as pd
import numpy as np
from sqlalchemy import create_engine, text
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
import joblib
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()

# Configuration
DB_URL = os.getenv('DATABASE_URL', 'postgresql://postgres:ahmed@localhost:5432/fixflow_db')
MODEL_PATH = os.getenv('MODEL_PATH', 'model.pkl')


def load_training_data(engine) -> pd.DataFrame:
    """
    Load training data from PostgreSQL
    
    Features:
    - availability: from technician_machine_assignments
    - current_workload: from technician_status
    - criticality: from machines
    - duration: from repair_reports (end_time - start_time)
    - success_rate: technician's historical success rate (calculated per technician)
    - is_principal: from technician_machine_assignments
    
    Target:
    - success: 1 if repair_reports.status = 'COMPLETED', 0 otherwise
    """
    logger.info("Loading training data from database...")
    
    query = text("""
        WITH tech_stats AS (
            SELECT 
                technician_id,
                COUNT(*) AS total_repairs,
                COUNT(*) FILTER (WHERE status = 'COMPLETED') AS completed_repairs,
                CASE 
                    WHEN COUNT(*) > 0 
                    THEN COUNT(*) FILTER (WHERE status = 'COMPLETED')::FLOAT / COUNT(*)::FLOAT
                    ELSE 0.5 
                END AS success_rate
            FROM repair_reports
            GROUP BY technician_id
        )
        SELECT 
            tma.availability,
            ts.current_workload,
            m.criticality,
            EXTRACT(EPOCH FROM (rr.end_time - rr.start_time)) / 3600.0 AS duration_hours,
            COALESCE(ts2.success_rate, 0.5) AS success_rate,
            tma.is_principal,
            rr.status,
            rr.start_time,
            rr.end_time,
            rr.technician_id,
            rr.id as report_id
        FROM repair_reports rr
        JOIN users u ON rr.technician_id = u.id
        JOIN defauts d ON rr.defaut_id = d.id
        JOIN machines m ON d.machine_id = m.id
        LEFT JOIN technician_status ts ON u.id = ts.technician_id
        LEFT JOIN technician_machine_assignments tma 
            ON u.id = tma.technician_id AND m.id = tma.machine_id
        LEFT JOIN tech_stats ts2 ON u.id = ts2.technician_id
    """)
    
    with engine.connect() as conn:
        df = pd.read_sql(query, conn)
    
    logger.info(f"Loaded {len(df)} records from database")
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer features from raw data"""
    logger.info("Engineering features...")
    
    # Create a copy to avoid modifying original
    data = df.copy()
    
    # Handle missing values
    data['availability'] = data['availability'].fillna(True).astype(bool)
    data['current_workload'] = data['current_workload'].fillna(0)
    data['criticality'] = data['criticality'].fillna(1)
    data['success_rate'] = data['success_rate'].fillna(0.5)
    data['is_principal'] = data['is_principal'].fillna(False).astype(bool)
    
    # Calculate duration in hours
    data['start_time'] = pd.to_datetime(data['start_time'])
    data['end_time'] = pd.to_datetime(data['end_time'])
    data['duration_hours'] = (data['end_time'] - data['start_time']).dt.total_seconds() / 3600
    data['duration_hours'] = data['duration_hours'].fillna(0)
    
    # Create target variable (success = 1 if COMPLETED, 0 otherwise)
    data['success'] = (data['status'] == 'COMPLETED').astype(int)
    
    # Convert boolean to int for ML
    data['availability'] = data['availability'].astype(int)
    data['is_principal'] = data['is_principal'].astype(int)
    
    logger.info(f"Feature engineering complete. Success rate: {data['success'].mean():.2%}")
    
    return data


def normalize_features(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize features for ML model"""
    data = df.copy()
    
    # Normalize workload (0-10 range)
    data['current_workload_norm'] = data['current_workload'].clip(0, 10) / 10.0
    
    # Normalize criticality (1-5 range)
    data['criticality_norm'] = (data['criticality'].clip(1, 5) - 1) / 4.0
    
    # Normalize duration (0-24 hours range)
    data['duration_hours_norm'] = data['duration_hours'].clip(0, 24) / 24.0
    
    # Success rate is already 0-1
    data['success_rate_norm'] = data['success_rate'].clip(0, 1)
    
    return data


def prepare_training_data(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Prepare final training data"""
    feature_columns = [
        'availability',
        'current_workload_norm',
        'criticality_norm',
        'duration_hours_norm',
        'success_rate_norm',
        'is_principal'
    ]
    
    X = df[feature_columns].values
    y = df['success'].values
    
    return X, y, feature_columns


def train_model(X: np.ndarray, y: np.ndarray) -> RandomForestClassifier:
    """Train RandomForest classifier"""
    logger.info("Training RandomForest model...")
    
    n_samples = len(X)
    
    # Handle small datasets
    if n_samples < 5:
        logger.warning(f"Very small dataset ({n_samples} samples). Using simple training without split.")
        # Train on all data, no evaluation split
        model = RandomForestClassifier(
            n_estimators=50,
            max_depth=5,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=42
        )
        model.fit(X, y)
        logger.info("Model trained on all available data (small dataset)")
        return model
    
    # For larger datasets, use train/test split
    if n_samples < 10:
        test_size = 0.1  # Smaller test set for medium datasets
    else:
        test_size = 0.2
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y if len(np.unique(y)) > 1 else None
    )
    
    # Train model
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        class_weight='balanced'
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    logger.info("\n" + "="*50)
    logger.info("Model Performance:")
    logger.info("="*50)
    logger.info(f"\nConfusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
    logger.info(f"\nClassification Report:\n{classification_report(y_test, y_pred)}")
    logger.info(f"ROC AUC Score: {roc_auc_score(y_test, y_pred_proba):.4f}")
    
    return model


def save_model(model: RandomForestClassifier, feature_columns: List[str]):
    """Save trained model to disk"""
    model_data = {
        'model': model,
        'feature_columns': feature_columns
    }
    joblib.dump(model_data, MODEL_PATH)
    logger.info(f"Model saved to {MODEL_PATH}")


def main():
    """Main training pipeline"""
    logger.info("="*50)
    logger.info("FixFlow ML Model Training")
    logger.info("="*50)
    
    # Create database engine
    engine = create_engine(DB_URL)
    
    try:
        # Load data
        raw_data = load_training_data(engine)
        
        if len(raw_data) == 0:
            logger.error("No training data found in database!")
            return
        
        # Engineer features
        engineered_data = engineer_features(raw_data)
        
        # Normalize features
        normalized_data = normalize_features(engineered_data)
        
        # Prepare training data
        X, y, feature_columns = prepare_training_data(normalized_data)
        
        logger.info(f"Training with {len(X)} samples, {len(feature_columns)} features")
        logger.info(f"Features: {feature_columns}")
        
        # Train model
        model = train_model(X, y)
        
        # Save model
        save_model(model, feature_columns)
        
        logger.info("="*50)
        logger.info("Training complete!")
        logger.info("="*50)
        
    except Exception as e:
        logger.error(f"Training failed: {e}")
        raise


if __name__ == '__main__':
    main()
