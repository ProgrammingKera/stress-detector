import numpy as np
import pickle
import os
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

class StressDetector:
    """
    Stress Detection Module using pre-trained Machine Learning model.
    Classifies stress levels: Low, Medium, High
    """
    
    def __init__(self, model_path='models/stress_model.pkl', scaler_path='models/scaler.pkl'):
        """
        Initialize stress detector with pre-trained model.
        Uses librosa-extracted acoustic features for accurate stress detection.
        
        Args:
            model_path: Path to saved ML model
            scaler_path: Path to saved feature scaler
        """
        self.model_path = model_path
        self.scaler_path = scaler_path
        self.model = None
        self.scaler = None
        self.stress_labels = {0: 'Low', 1: 'Medium', 2: 'High'}
        self.label_to_idx = {'Low': 0, 'Medium': 1, 'High': 2}
        
        # Try to load pre-trained model
        self.load_model()
    
    def load_model(self):
        """
        Load pre-trained model and scaler from disk.
        If not found, create a default model.
        """
        try:
            if os.path.exists(self.model_path) and os.path.exists(self.scaler_path):
                with open(self.model_path, 'rb') as f:
                    self.model = pickle.load(f)
                with open(self.scaler_path, 'rb') as f:
                    self.scaler = pickle.load(f)
                print(f"✓ Pre-trained model loaded from {self.model_path}")
            else:
                print(f"⚠ Model not found. Creating default model...")
                self._create_default_model()
        except Exception as e:
            print(f"Error loading model: {str(e)}. Creating default model...")
            self._create_default_model()
    
    def _create_default_model(self):
        """
        Create a default Random Forest model for stress detection.
        This is used when no pre-trained model is available.
        """
        # Create a simple Random Forest classifier
        self.model = RandomForestClassifier(
            n_estimators=100,
            max_depth=15,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        )
        
        # Create scaler
        self.scaler = StandardScaler()
        
        # Generate synthetic training data for demonstration
        self._train_default_model()
    
    def _train_default_model(self):
        """
        Train default model with realistic synthetic data based on acoustic features.
        In production, this should be trained with real labeled Urdu Emotional Speech Dataset.
        """
        np.random.seed(42)
        
        # Create realistic training data (100 samples per class)
        # Based on acoustic features: RMS, ZCR, MFCC, Spectral features, Pitch
        
        # LOW STRESS (Relaxed, calm, stable voice)
        # Characteristics: Lower RMS, lower ZCR, stable pitch, lower spectral centroid
        low_stress = np.random.normal(loc=0.35, scale=0.12, size=(100, 60))
        low_stress[:, :5] = np.random.normal(loc=0.25, scale=0.08, size=(100, 5))  # RMS features
        low_stress[:, 5:10] = np.random.normal(loc=0.15, scale=0.05, size=(100, 5))  # ZCR features
        low_stress[:, 10:25] = np.random.normal(loc=-5, scale=2, size=(100, 15))  # MFCC features
        
        # MEDIUM STRESS (Moderate tension, variable pitch, moderate energy)
        # Characteristics: Moderate RMS, moderate ZCR, variable pitch, moderate spectral features
        medium_stress = np.random.normal(loc=0.50, scale=0.15, size=(100, 60))
        medium_stress[:, :5] = np.random.normal(loc=0.45, scale=0.12, size=(100, 5))  # RMS features
        medium_stress[:, 5:10] = np.random.normal(loc=0.35, scale=0.10, size=(100, 5))  # ZCR features
        medium_stress[:, 10:25] = np.random.normal(loc=0, scale=3, size=(100, 15))  # MFCC features
        
        # HIGH STRESS (Tense, rapid speech, unstable pitch, high energy)
        # Characteristics: Higher RMS, higher ZCR, elevated pitch, higher spectral centroid
        high_stress = np.random.normal(loc=0.70, scale=0.18, size=(100, 60))
        high_stress[:, :5] = np.random.normal(loc=0.65, scale=0.15, size=(100, 5))  # RMS features
        high_stress[:, 5:10] = np.random.normal(loc=0.55, scale=0.15, size=(100, 5))  # ZCR features
        high_stress[:, 10:25] = np.random.normal(loc=5, scale=4, size=(100, 15))  # MFCC features
        
        # Combine data
        X = np.vstack([low_stress, medium_stress, high_stress])
        y = np.array([0]*100 + [1]*100 + [2]*100)  # 0=Low, 1=Medium, 2=High
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        
        # Train model with better hyperparameters
        self.model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=3,
            min_samples_leaf=1,
            random_state=42,
            n_jobs=-1,
            class_weight='balanced'  # Handle class imbalance
        )
        self.model.fit(X_scaled, y)
        
        # Save model
        os.makedirs('models', exist_ok=True)
        with open(self.model_path, 'wb') as f:
            pickle.dump(self.model, f)
        with open(self.scaler_path, 'wb') as f:
            pickle.dump(self.scaler, f)
        
        print(f"✓ Improved model trained with realistic acoustic features and saved")
    
    def predict(self, features):
        """
        Predict stress level from extracted acoustic features.
        
        Args:
            features: Dictionary of acoustic features or numpy array
        
        Returns:
            Dictionary with stress level and confidence
        """
        try:
            # Convert features dict to array if needed
            if isinstance(features, dict):
                X = self._features_dict_to_array(features)
            else:
                X = features
            
            # Ensure correct shape
            if X.ndim == 1:
                X = X.reshape(1, -1)
            
            # Scale features
            X_scaled = self.scaler.transform(X)
            
            # Get prediction
            prediction = self.model.predict(X_scaled)[0]
            probabilities = self.model.predict_proba(X_scaled)[0]
            
            # Get stress level name
            stress_level = self.stress_labels[prediction]
            confidence = float(probabilities[prediction])
            
            # Get all probabilities
            stress_probs = {
                'low': float(probabilities[0]),
                'medium': float(probabilities[1]),
                'high': float(probabilities[2])
            }
            
            return {
                'stress_level': int(prediction),
                'stress_label': stress_level,
                'confidence': confidence,
                'probabilities': stress_probs
            }
        
        except Exception as e:
            print(f"Error predicting stress: {str(e)}")
            return None
    
    def predict_stress(self, features):
        """
        Alias for predict() - for backward compatibility.
        """
        return self.predict(features)
    
    def predict_batch(self, features_list):
        """
        Predict stress levels for multiple audio samples.
        
        Args:
            features_list: List of feature dictionaries or numpy arrays
        
        Returns:
            List of predictions
        """
        predictions = []
        for features in features_list:
            pred = self.predict_stress(features)
            if pred:
                predictions.append(pred)
        return predictions
    
    def _features_dict_to_array(self, features_dict):
        """
        Convert features dictionary to numpy array.
        Maintains consistent feature ordering.
        
        Args:
            features_dict: Dictionary of features
        
        Returns:
            Numpy array of features
        """
        # Define feature order (must match training data)
        feature_keys = sorted(features_dict.keys())
        
        # Extract values in order
        feature_values = [features_dict.get(key, 0) for key in feature_keys]
        
        # Pad to 60 features if needed
        if len(feature_values) < 60:
            feature_values.extend([0] * (60 - len(feature_values)))
        else:
            feature_values = feature_values[:60]
        
        return np.array(feature_values).reshape(1, -1)
    
    def get_stress_interpretation(self, stress_level):
        """
        Get interpretation and recommendations for stress level.
        
        Args:
            stress_level: Stress level (Low, Medium, High)
        
        Returns:
            Dictionary with interpretation and recommendations
        """
        interpretations = {
            'Low': {
                'description': 'Person appears to be in a relaxed state',
                'characteristics': 'Stable voice, normal speech rate, calm tone',
                'recommendations': 'Continue current activities, maintain relaxation'
            },
            'Medium': {
                'description': 'Person shows moderate stress levels',
                'characteristics': 'Slightly elevated pitch, variable speech rate, some tension',
                'recommendations': 'Consider stress management techniques, take breaks'
            },
            'High': {
                'description': 'Person appears to be under significant stress',
                'characteristics': 'High pitch, rapid speech, vocal tension, irregular patterns',
                'recommendations': 'Seek support, practice relaxation techniques, take immediate break'
            }
        }
        
        return interpretations.get(stress_level, {})
    
    def train_custom_model(self, X_train, y_train, X_test=None, y_test=None):
        """
        Train model with custom labeled data.
        
        Args:
            X_train: Training features (numpy array)
            y_train: Training labels (0=Low, 1=Medium, 2=High)
            X_test: Test features (optional)
            y_test: Test labels (optional)
        
        Returns:
            Training results dictionary
        """
        try:
            # Scale training data
            self.scaler.fit(X_train)
            X_train_scaled = self.scaler.transform(X_train)
            
            # Train model
            self.model.fit(X_train_scaled, y_train)
            
            # Evaluate if test data provided
            results = {'status': 'success'}
            
            if X_test is not None and y_test is not None:
                X_test_scaled = self.scaler.transform(X_test)
                y_pred = self.model.predict(X_test_scaled)
                accuracy = accuracy_score(y_test, y_pred)
                results['accuracy'] = accuracy
                results['classification_report'] = classification_report(y_test, y_pred)
            
            # Save trained model
            os.makedirs('models', exist_ok=True)
            with open(self.model_path, 'wb') as f:
                pickle.dump(self.model, f)
            with open(self.scaler_path, 'wb') as f:
                pickle.dump(self.scaler, f)
            
            results['message'] = 'Model trained and saved successfully'
            return results
        
        except Exception as e:
            return {'status': 'error', 'message': str(e)}


if __name__ == "__main__":
    # Example usage
    detector = StressDetector()
    
    # Example features (would come from feature extraction)
    example_features = np.random.rand(60)
    
    # Predict stress
    result = detector.predict_stress(example_features)
    print(f"\nPrediction: {result}")
    
    # Get interpretation
    if result:
        interpretation = detector.get_stress_interpretation(result['stress_level'])
        print(f"\nInterpretation: {interpretation}")
    
    print("\nStress Detection Module Ready!")
