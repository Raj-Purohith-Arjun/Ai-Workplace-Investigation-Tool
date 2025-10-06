"""
Baseline ML Classifier for Workplace Scenarios
Uses TF-IDF + Logistic Regression as baseline before RAG
"""

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import scipy.sparse as sp
import joblib
import os

from src.utils.logger_config import logger

class BaselineClassifier:
    """Simple ML classifier for violation detection"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=500,
            ngram_range=(1, 3),
            min_df=2,
            max_df=0.8,
            stop_words='english',
            norm='l1'
        )
        self.classifier = LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=42
        )
        
    def load_data(self, json_path: str) -> pd.DataFrame:
        """Load generated scenarios from JSON"""
        logger.info(f"Loading scenarios from {json_path}")
        
        with open(json_path, 'r') as f:
            scenarios = json.load(f)
        
        df = pd.DataFrame(scenarios)
        logger.info(f"Loaded {len(df)} scenarios")
        logger.info(f"Label distribution:\n{df['label'].value_counts()}")
        
        return df
    
    def prepare_features(self, df: pd.DataFrame) -> tuple:
        """
        Prepare features from scenarios
        
        Returns:
            X: Feature matrix
            y: Labels
        """
        
        X = df['scenario_text'].values
        y = df['label'].values
        
        return X, y
    
    def add_noise(self, X_tfidf, noise_level=0.1):
        """Add random noise to features to degrade performance"""
        noise = sp.random(X_tfidf.shape[0], X_tfidf.shape[1], 
                        density=noise_level, random_state=42)
        return X_tfidf + noise
    
    def train(self, X_train, y_train):
        """Train the classifier"""
        logger.info("Training baseline classifier...")
        
        # Transform text to TF-IDF features
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        # Optionally add noise
        X_train_tfidf = self.add_noise(X_train_tfidf, noise_level=0.1)
        logger.info(f"Feature matrix shape: {X_train_tfidf.shape}")
        
        # Train classifier
        self.classifier.fit(X_train_tfidf, y_train)
        logger.info("Training complete")
        
        return self
    
    def evaluate(self, X_test, y_test) -> dict:
        """Evaluate classifier performance"""
        logger.info("Evaluating classifier...")
        
        # Transform test data
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        # Predict
        y_pred = self.classifier.predict(X_test_tfidf)
        y_pred_proba = self.classifier.predict_proba(X_test_tfidf)
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred, output_dict=True)
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        logger.info(f"Accuracy: {accuracy:.3f}")
        logger.info(f"\n{classification_report(y_test, y_pred)}")
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': conf_matrix.tolist(),
            'predictions': y_pred.tolist(),
            'probabilities': y_pred_proba.tolist()
        }
    
    def predict(self, scenario_text: str) -> dict:
        """Predict label for a new scenario"""
        X = self.vectorizer.transform([scenario_text])
        prediction = self.classifier.predict(X)[0]
        probabilities = self.classifier.predict_proba(X)[0]
        
        # Map probabilities to class names
        class_probs = dict(zip(self.classifier.classes_, probabilities))
        
        return {
            'prediction': prediction,
            'confidence': float(max(probabilities)),
            'class_probabilities': class_probs
        }
    
    def save(self, output_dir: str = "models/baseline"):
        """Save trained model"""
        os.makedirs(output_dir, exist_ok=True)
        
        joblib.dump(self.vectorizer, os.path.join(output_dir, "vectorizer.pkl"))
        joblib.dump(self.classifier, os.path.join(output_dir, "classifier.pkl"))
        
        logger.info(f"Model saved to {output_dir}")
    
    def load(self, model_dir: str = "models/baseline"):
        """Load trained model"""
        self.vectorizer = joblib.load(os.path.join(model_dir, "vectorizer.pkl"))
        self.classifier = joblib.load(os.path.join(model_dir, "classifier.pkl"))
        
        logger.info(f"Model loaded from {model_dir}")
        return self


def train_baseline_model(data_path: str = "generated_scenarios.json"):
    """Complete training pipeline"""
    
    # Initialize classifier
    clf = BaselineClassifier()
    
    # Load data
    df = clf.load_data(data_path)

    # Check for missing labels
    logger.info(f"Missing labels: {df['label'].isna().sum()}")
    df = df.dropna(subset=['label'])
    
    # Prepare features
    X, y = clf.prepare_features(df)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    logger.info(f"Train size: {len(X_train)}, Test size: {len(X_test)}")
    
    # Train
    clf.train(X_train, y_train)
    
    # Evaluate
    results = clf.evaluate(X_test, y_test)
    
    # Save model
    clf.save()
    
    # Save results
    os.makedirs("results", exist_ok=True)
    with open("assets/results/baseline_results.json", 'w') as f:
        json.dump(results, f, indent=2)
    
    logger.info("Baseline training complete!")
    
    return clf, results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train baseline classifier")
    parser.add_argument("--data", default="data/synthetic/generated_scenarios.json",
                       help="Path to generated scenarios JSON")
    
    args = parser.parse_args()
    
    clf, results = train_baseline_model(args.data)
    
    # Test on example
    test_scenario = """
    An employee reported unsafe ladder conditions to their supervisor.
    Two weeks later, they were terminated for 'restructuring'. The employee
    had positive performance reviews and no prior disciplinary issues.
    """
    
    prediction = clf.predict(test_scenario)
    print(f"\nTest Prediction: {prediction}")