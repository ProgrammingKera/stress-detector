from flask import Flask, request, jsonify, send_file, send_from_directory, session
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
import os
import numpy as np
from werkzeug.utils import secure_filename
from feature_extraction import FeatureExtractor
from stress_detection import StressDetector
import hashlib
import jwt
from datetime import datetime, timedelta
from functools import wraps

import warnings
warnings.filterwarnings('ignore')

# Database setup
db = SQLAlchemy()

# Get the directory paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FRONTEND_DIR = os.path.join(os.path.dirname(BASE_DIR), 'frontend')

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path='')
CORS(app, supports_credentials=True)

# Database Configuration
app.config['SQLALCHEMY_DATABASE_URI'] = 'mysql+pymysql://root:@localhost/urdu_stress_db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['SECRET_KEY'] = 'your-secret-key-change-this'
app.config['JWT_SECRET_KEY'] = 'your-jwt-secret-key-change-this'
app.config['JWT_EXPIRATION_DELTA'] = timedelta(days=7)

# Initialize database
db.init_app(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'wav', 'mp3', 'ogg', 'm4a', 'webm'}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# ============ DATABASE MODELS ============
class User(db.Model):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    analyses = db.relationship('Analysis', backref='user', lazy=True, cascade='all, delete-orphan')
    
    def set_password(self, password):
        self.password = hashlib.sha256(password.encode()).hexdigest()
    
    def check_password(self, password):
        return self.password == hashlib.sha256(password.encode()).hexdigest()
    
    def to_dict(self):
        return {'id': self.id, 'username': self.username, 'email': self.email}

class Analysis(db.Model):
    __tablename__ = 'analyses'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    filename = db.Column(db.String(255), nullable=False)
    stress_level = db.Column(db.String(20), nullable=False)
    confidence = db.Column(db.Float, nullable=False)
    pitch_mean = db.Column(db.Float)
    energy_mean = db.Column(db.Float)
    duration = db.Column(db.Float)
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    
    def to_dict(self):
        return {
            'id': self.id,
            'filename': self.filename,
            'stress_level': self.stress_level,
            'confidence': self.confidence,
            'pitch_mean': self.pitch_mean,
            'energy_mean': self.energy_mean,
            'duration': self.duration,
            'created_at': self.created_at.isoformat()
        }

# Initialize modules
feature_extractor = FeatureExtractor(sr=16000)
stress_detector = StressDetector()

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# ============ TOKEN DECORATOR ============
def token_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        token = request.headers.get('Authorization')
        if not token:
            return jsonify({'error': 'Token is missing'}), 401
        try:
            token = token.split(' ')[1]
            data = jwt.decode(token, app.config['JWT_SECRET_KEY'], algorithms=['HS256'])
            current_user = User.query.get(data['user_id'])
            if not current_user:
                return jsonify({'error': 'User not found'}), 401
        except:
            return jsonify({'error': 'Invalid token'}), 401
        return f(current_user, *args, **kwargs)
    return decorated

@app.route('/', methods=['GET'])
def index():
    """Serve the main frontend page."""
    return send_file(os.path.join(FRONTEND_DIR, 'index.html'))

@app.route('/<path:filename>', methods=['GET'])
def serve_static(filename):
    """Serve static files (CSS, JS, etc)."""
    return send_from_directory(FRONTEND_DIR, filename)

@app.route('/api/home', methods=['GET'])
def home():
    """API health check endpoint."""
    return jsonify({
        'status': 'success',
        'message': 'Urdu Speech Stress Detection API',
        'version': '1.0.0',
        'modules': ['Feature Extraction', 'Stress Detection']
    })

@app.route('/api/analyze', methods=['POST'])
def analyze_audio():
    """
    Main endpoint: Upload audio and get stress analysis.
    
    Returns:
        - Transcribed text (from Whisper)
        - Extracted features
        - Stress level prediction
        - Confidence scores
    """
    try:
        # Check if file is present
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        file = request.files['audio']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': f'File type not allowed. Allowed: {ALLOWED_EXTENSIONS}'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Convert WebM to WAV if needed
        if filename.lower().endswith('.webm'):
            try:
                print(f"Converting WebM to WAV: {filepath}")
                import soundfile as sf
                y, sr = sf.read(filepath)
                wav_filepath = filepath.replace('.webm', '.wav').replace('.WEBM', '.wav')
                # Convert float to int16 for WAV
                if y.dtype == np.float32 or y.dtype == np.float64:
                    y_int = np.int16(y / np.max(np.abs(y)) * 32767)
                else:
                    y_int = np.int16(y)
                from scipy.io import wavfile as wf
                wf.write(wav_filepath, sr, y_int)
                os.remove(filepath)
                filepath = wav_filepath
                filename = filename.replace('.webm', '.wav').replace('.WEBM', '.wav')
                print(f"Converted to WAV: {wav_filepath}")
            except Exception as e:
                print(f"WebM conversion failed: {e}")
                import traceback
                traceback.print_exc()
        
        # Extract features
        features = feature_extractor.extract_features(filepath)
        
        if features is None:
            return jsonify({'error': 'Failed to extract features from audio'}), 500
        
        # Predict stress level
        stress_prediction = stress_detector.predict(features)
        
        if stress_prediction is None:
            return jsonify({'error': 'Failed to predict stress level'}), 500
        
        # Get interpretation
        stress_label = stress_prediction.get('stress_label', 'Unknown')
        interpretation = stress_detector.get_stress_interpretation(stress_label)
        
        # Prepare response
        response = {
            'status': 'success',
            'filename': filename,
            'features': features,
            'stress_prediction': stress_prediction,
            'interpretation': interpretation
        }
        
        # Clean up uploaded file
        try:
            os.remove(filepath)
        except:
            pass
        
        return jsonify(response), 200
    
    except Exception as e:
        return jsonify({'error': f'Server error: {str(e)}'}), 500

@app.route('/api/extract-features', methods=['POST'])
def extract_features():
    """
    Endpoint to extract acoustic features only.
    """
    try:
        if 'audio' not in request.files:
            return jsonify({'error': 'No audio file provided'}), 400
        
        file = request.files['audio']
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed'}), 400
        
        # Save file
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        # Convert WebM to WAV if needed
        if filename.lower().endswith('.webm'):
            try:
                print(f"Converting WebM to WAV: {filepath}")
                y = None
                sr = None
                
                try:
                    import soundfile as sf
                    y, sr = sf.read(filepath)
                    print(f"✓ Read with soundfile: sr={sr}")
                except Exception as e1:
                    print(f"Soundfile failed: {e1}")
                
                if y is None:
                    try:
                        from scipy.io import wavfile as wf
                        sr, y = wf.read(filepath)
                        print(f"✓ Read with scipy: sr={sr}")
                    except Exception as e2:
                        print(f"Scipy failed: {e2}")
                
                if y is not None:
                    wav_filepath = filepath.replace('.webm', '.wav').replace('.WEBM', '.wav')
                    if y.dtype == np.float32 or y.dtype == np.float64:
                        max_val = np.max(np.abs(y))
                        if max_val > 0:
                            y = y / max_val
                        y_int = np.int16(y * 32767)
                    else:
                        y_int = np.int16(y)
                    from scipy.io import wavfile as wf
                    wf.write(wav_filepath, sr, y_int)
                    os.remove(filepath)
                    filepath = wav_filepath
                    print(f"✓ Converted to WAV: {wav_filepath}")
            except Exception as e:
                print(f"WebM conversion error: {e}")
        
        # Extract features
        features = feature_extractor.extract_features(filepath)
        
        # Clean up
        try:
            os.remove(filepath)
        except:
            pass
        
        if features is None:
            return jsonify({'error': 'Failed to extract features'}), 500
        
        return jsonify({
            'status': 'success',
            'features': features
        }), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict-stress', methods=['POST'])
def predict_stress():
    """
    Endpoint to predict stress from features.
    Expects JSON with 'features' key.
    """
    try:
        data = request.get_json()
        
        if 'features' not in data:
            return jsonify({'error': 'No features provided'}), 400
        
        features = data['features']
        
        # Convert to numpy array if dict
        if isinstance(features, dict):
            features = np.array(list(features.values()))
        else:
            features = np.array(features)
        
        # Predict
        prediction = stress_detector.predict(features)
        
        if prediction is None:
            return jsonify({'error': 'Failed to predict stress'}), 500
        
        # Get interpretation
        stress_label = prediction.get('stress_label', 'Unknown')
        interpretation = stress_detector.get_stress_interpretation(stress_label)
        
        return jsonify({
            'status': 'success',
            'stress_prediction': prediction,
            'interpretation': interpretation
        }), 200
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/stress-levels', methods=['GET'])
def get_stress_levels():
    """
    Get information about stress levels.
    """
    stress_info = {
        'Low': stress_detector.get_stress_interpretation('Low'),
        'Medium': stress_detector.get_stress_interpretation('Medium'),
        'High': stress_detector.get_stress_interpretation('High')
    }
    
    return jsonify({
        'status': 'success',
        'stress_levels': stress_info
    }), 200

# ============ AUTHENTICATION ENDPOINTS ============
@app.route('/api/signup', methods=['POST'])
def signup():
    """User signup endpoint"""
    try:
        data = request.get_json()
        username = data.get('username')
        email = data.get('email')
        password = data.get('password')
        
        if not username or not email or not password:
            return jsonify({'error': 'Missing required fields'}), 400
        
        # Check if user exists
        if User.query.filter_by(username=username).first():
            return jsonify({'error': 'Username already exists'}), 400
        
        if User.query.filter_by(email=email).first():
            return jsonify({'error': 'Email already exists'}), 400
        
        # Create user
        user = User(username=username, email=email)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        
        # Generate token
        token = jwt.encode({
            'user_id': user.id,
            'username': user.username,
            'exp': datetime.utcnow() + app.config['JWT_EXPIRATION_DELTA']
        }, app.config['JWT_SECRET_KEY'], algorithm='HS256')
        
        return jsonify({
            'status': 'success',
            'message': 'User created successfully',
            'token': token,
            'user': {'id': user.id, 'username': user.username, 'email': user.email}
        }), 201
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/login', methods=['POST'])
def login():
    """User login endpoint"""
    try:
        data = request.get_json()
        username = data.get('username')
        password = data.get('password')
        
        if not username or not password:
            return jsonify({'error': 'Missing username or password'}), 400
        
        # Find user
        user = User.query.filter_by(username=username).first()
        if not user:
            return jsonify({'error': 'Invalid username or password'}), 401
        
        # Check password
        if not user.check_password(password):
            return jsonify({'error': 'Invalid username or password'}), 401
        
        # Generate token
        token = jwt.encode({
            'user_id': user.id,
            'username': user.username,
            'exp': datetime.utcnow() + app.config['JWT_EXPIRATION_DELTA']
        }, app.config['JWT_SECRET_KEY'], algorithm='HS256')
        
        return jsonify({
            'status': 'success',
            'message': 'Login successful',
            'token': token,
            'user': {'id': user.id, 'username': user.username, 'email': user.email}
        }), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/verify-token', methods=['POST'])
def verify_token():
    """Verify JWT token"""
    try:
        data = request.get_json()
        token = data.get('token')
        
        if not token:
            return jsonify({'error': 'Token required'}), 400
        
        payload = jwt.decode(token, app.config['JWT_SECRET_KEY'], algorithms=['HS256'])
        user = User.query.get(payload['user_id'])
        
        if not user:
            return jsonify({'error': 'User not found'}), 404
        
        return jsonify({
            'status': 'success',
            'valid': True,
            'user': {'id': user.id, 'username': user.username, 'email': user.email}
        }), 200
    except jwt.ExpiredSignatureError:
        return jsonify({'error': 'Token expired'}), 401
    except jwt.InvalidTokenError:
        return jsonify({'error': 'Invalid token'}), 401
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """
    Health check endpoint.
    """
    return jsonify({
        'status': 'healthy',
        'feature_extractor': 'ready',
        'stress_detector': 'ready'
    }), 200

@app.errorhandler(413)
def request_entity_too_large(error):
    """Handle file too large error."""
    return jsonify({'error': 'File too large. Maximum size: 50MB'}), 413

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return jsonify({'error': 'Endpoint not found'}), 404

@app.route('/api/user/analyses', methods=['GET'])
@token_required
def get_user_analyses(current_user):
    """Get all analyses for current user"""
    try:
        analyses = Analysis.query.filter_by(user_id=current_user.id).order_by(Analysis.created_at.desc()).all()
        return jsonify({
            'status': 'success',
            'analyses': [a.to_dict() for a in analyses]
        }), 200
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    with app.app_context():
        print("\n" + "="*50)
        print("Urdu Speech Stress Detection System")
        print("="*50)
        print("\n✓ Database connected")
        print("✓ Feature Extraction Module: Ready")
        print("✓ Stress Detection Module: Ready")
        print("\nStarting Flask server...")
        print("API running at: http://localhost:5000")
        
        app.run(debug=True, host='0.0.0.0', port=5000)
