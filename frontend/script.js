// API Configuration
const API_BASE_URL = 'http://localhost:5000';
let selectedFile = null;

// DOM Elements
const uploadArea = document.getElementById('uploadArea');
const audioInput = document.getElementById('audioInput');
const fileInfo = document.getElementById('fileInfo');
const fileName = document.getElementById('fileName');
const analyzeBtn = document.getElementById('analyzeBtn');
const spinner = document.getElementById('spinner');
const resultsSection = document.getElementById('resultsSection');
const errorSection = document.getElementById('errorSection');
const errorMessage = document.getElementById('errorMessage');

// Upload Area Event Listeners
uploadArea.addEventListener('click', () => audioInput.click());

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('drag-over');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('drag-over');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('drag-over');
    handleFiles(e.dataTransfer.files);
});

audioInput.addEventListener('change', (e) => {
    handleFiles(e.target.files);
});

/**
 * Handle file selection
 */
function handleFiles(files) {
    if (files.length === 0) return;

    const file = files[0];
    const allowedTypes = ['audio/wav', 'audio/mpeg', 'audio/ogg', 'audio/mp4'];
    const allowedExtensions = ['wav', 'mp3', 'ogg', 'm4a'];

    // Check file type
    const ext = file.name.split('.').pop().toLowerCase();
    if (!allowedExtensions.includes(ext)) {
        showError(`Invalid file type. Allowed: ${allowedExtensions.join(', ')}`);
        return;
    }

    // Check file size (max 50MB)
    if (file.size > 50 * 1024 * 1024) {
        showError('File size exceeds 50MB limit');
        return;
    }

    selectedFile = file;
    fileName.textContent = `✓ Selected: ${file.name} (${formatFileSize(file.size)})`;
    fileInfo.style.display = 'flex';
    uploadArea.style.display = 'none';
    analyzeBtn.disabled = false;
    clearError();
}

/**
 * Format file size
 */
function formatFileSize(bytes) {
    if (bytes === 0) return '0 Bytes';
    const k = 1024;
    const sizes = ['Bytes', 'KB', 'MB'];
    const i = Math.floor(Math.log(bytes) / Math.log(k));
    return Math.round(bytes / Math.pow(k, i) * 100) / 100 + ' ' + sizes[i];
}

/**
 * Clear selected file
 */
function clearFile() {
    selectedFile = null;
    audioInput.value = '';
    fileInfo.style.display = 'none';
    uploadArea.style.display = 'block';
    analyzeBtn.disabled = true;
    resultsSection.style.display = 'none';
}

/**
 * Analyze audio
 */
async function analyzeAudio() {
    if (!selectedFile) {
        showError('Please select an audio file first');
        return;
    }

    try {
        // Show loading state
        analyzeBtn.disabled = true;
        spinner.style.display = 'inline-block';
        resultsSection.style.display = 'none';
        clearError();

        // Get token from localStorage
        const token = localStorage.getItem('token');
        if (!token) {
            throw new Error('Not authenticated. Please login first.');
        }

        // Create FormData
        const formData = new FormData();
        formData.append('audio', selectedFile);

        // Send request with token
        const response = await fetch(`${API_BASE_URL}/api/analyze`, {
            method: 'POST',
            headers: {
                'Authorization': `Bearer ${token}`
            },
            body: formData
        });

        if (!response.ok) {
            const error = await response.json();
            throw new Error(error.error || 'Analysis failed');
        }

        const data = await response.json();

        // Display results
        displayResults(data);
        resultsSection.style.display = 'grid';

    } catch (error) {
        console.error('Error:', error);
        showError(error.message || 'Failed to analyze audio. Make sure the backend is running on port 5000.');
    } finally {
        analyzeBtn.disabled = false;
        spinner.style.display = 'none';
    }
}

/**
 * Display analysis results
 */
function displayResults(data) {
    const prediction = data.stress_prediction;
    const interpretation = data.interpretation;
    const features = data.features;

    // Update stress level
    const stressLevelEl = document.getElementById('stressLevel');
    const stressLabel = prediction.stress_label || ['Low', 'Medium', 'High'][prediction.stress_level];
    stressLevelEl.textContent = stressLabel;
    stressLevelEl.className = `stress-level ${stressLabel.toLowerCase()}`;

    // Update confidence
    const confidence = (prediction.confidence * 100).toFixed(1);
    const confidenceFill = document.getElementById('confidenceFill');
    confidenceFill.style.width = confidence + '%';
    document.getElementById('confidenceText').textContent = `Confidence: ${confidence}%`;

    // Update probabilities
    const probs = prediction.probabilities;
    updateProbability('Low', probs.low || probs.Low);
    updateProbability('Medium', probs.medium || probs.Medium);
    updateProbability('High', probs.high || probs.High);

    // Update interpretation
    const interpretationContent = document.getElementById('interpretationContent');
    interpretationContent.innerHTML = `
        <div class="interpretation-item">
            <strong>Description</strong>
            <p>${interpretation.description}</p>
        </div>
        <div class="interpretation-item">
            <strong>Characteristics</strong>
            <p>${interpretation.characteristics}</p>
        </div>
        <div class="interpretation-item">
            <strong>Recommendations</strong>
            <p>${interpretation.recommendations}</p>
        </div>
    `;

    // Display features
    displayFeatures(features);
}

/**
 * Update probability display
 */
function updateProbability(level, probability) {
    if (!probability) probability = 0;
    const percentage = (probability * 100).toFixed(1);
    const probFill = document.getElementById('prob' + level);
    if (probFill) {
        probFill.style.width = percentage + '%';
        const valueEl = document.getElementById('prob' + level + 'Value');
        if (valueEl) valueEl.textContent = percentage + '%';
    }
}

/**
 * Display extracted features
 */
function displayFeatures(features) {
    const featuresGrid = document.getElementById('featuresGrid');
    featuresGrid.innerHTML = '';

    // Select important features to display
    const importantFeatures = [
        'duration',
        'mean_amplitude',
        'max_amplitude',
        'mean_energy',
        'mean_zcr',
        'pitch_mean',
        'spectral_centroid_mean',
        'spectral_rolloff_mean'
    ];

    importantFeatures.forEach(featureName => {
        if (featureName in features) {
            const value = features[featureName];
            const displayValue = typeof value === 'number' ? value.toFixed(4) : value;
            const displayName = featureName.replace(/_/g, ' ').toUpperCase();

            const featureEl = document.createElement('div');
            featureEl.className = 'feature-item';
            featureEl.innerHTML = `
                <div class="feature-name">${displayName}</div>
                <div class="feature-value">${displayValue}</div>
            `;
            featuresGrid.appendChild(featureEl);
        }
    });
}

/**
 * Show error message
 */
function showError(message) {
    errorMessage.textContent = message;
    errorSection.style.display = 'block';
    resultsSection.style.display = 'none';
}

/**
 * Clear error message
 */
function clearError() {
    errorSection.style.display = 'none';
    errorMessage.textContent = '';
}

/**
 * Initialize
 */
function init() {
    console.log('Urdu Speech Stress Detection System - Frontend Initialized');
    console.log(`API Base URL: ${API_BASE_URL}`);

    // Check backend connection
    checkBackendConnection();
}

/**
 * Check backend connection
 */
async function checkBackendConnection() {
    try {
        const response = await fetch(`${API_BASE_URL}/api/health`);
        if (response.ok) {
            console.log('✓ Backend connection successful');
        }
    } catch (error) {
        console.warn('⚠ Backend not responding. Make sure Flask server is running on port 5000');
    }
}

// Initialize on page load
window.addEventListener('DOMContentLoaded', init);

// PAGE ROUTING
function goToPage(pageName) {
    document.querySelectorAll('.page').forEach(p => p.classList.remove('active'));
    document.getElementById(pageName + 'Page').classList.add('active');
}

// AUTH FUNCTIONS
function handleLogin(e) {
    e.preventDefault();
    alert('Login functionality - integrate with backend');
    goToPage('dashboard');
}

function handleSignup(e) {
    e.preventDefault();
    alert('Signup functionality - integrate with backend');
    goToPage('login');
}

function logout() {
    goToPage('home');
}

// RECORDING
let mediaRecorder;
let audioChunks = [];
let audioContext;

async function startRecording() {
    audioChunks = [];
    const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    
    // Use AudioContext to get raw audio data
    if (!audioContext) {
        audioContext = new (window.AudioContext || window.webkitAudioContext)();
    }
    
    const source = audioContext.createMediaStreamSource(stream);
    const processor = audioContext.createScriptProcessor(4096, 1, 1);
    
    let recordedData = [];
    processor.onaudioprocess = (e) => {
        recordedData.push(...e.inputBuffer.getChannelData(0));
    };
    
    source.connect(processor);
    processor.connect(audioContext.destination);
    
    // Also use MediaRecorder as fallback
    mediaRecorder = new MediaRecorder(stream);
    mediaRecorder.ondataavailable = (e) => audioChunks.push(e.data);
    mediaRecorder.start();
    
    // Store reference for later
    window.currentRecordingData = recordedData;
    window.currentRecordingProcessor = processor;
    window.currentRecordingSource = source;
    window.recordingStream = stream;
    
    document.getElementById('recordBtn').style.display = 'none';
    document.getElementById('stopBtn').style.display = 'block';
    document.getElementById('recordingStatus').style.display = 'block';
}

function stopRecording() {
    mediaRecorder.stop();
    
    // Stop audio context
    if (window.currentRecordingProcessor) {
        window.currentRecordingProcessor.disconnect();
    }
    if (window.currentRecordingSource) {
        window.currentRecordingSource.disconnect();
    }
    if (window.recordingStream) {
        window.recordingStream.getTracks().forEach(track => track.stop());
    }
    
    mediaRecorder.onstop = () => {
        // Try to use raw audio data if available
        if (window.currentRecordingData && window.currentRecordingData.length > 0) {
            const wav = encodeWAV(window.currentRecordingData, audioContext.sampleRate);
            const blob = new Blob([wav], { type: 'audio/wav' });
            selectedFile = new File([blob], 'recording.wav', { type: 'audio/wav' });
        } else {
            // Fallback to WebM
            const blob = new Blob(audioChunks, { type: 'audio/webm' });
            selectedFile = new File([blob], 'recording.webm', { type: 'audio/webm' });
        }
        
        fileName.textContent = '✓ Recording saved';
        fileInfo.style.display = 'flex';
        analyzeBtn.disabled = false;
        
        // Clean up
        window.currentRecordingData = null;
    };
    
    document.getElementById('recordBtn').style.display = 'block';
    document.getElementById('stopBtn').style.display = 'none';
    document.getElementById('recordingStatus').style.display = 'none';
}

// WAV encoding function
function encodeWAV(samples, sampleRate) {
    const buffer = new ArrayBuffer(44 + samples.length * 2);
    const view = new DataView(buffer);
    
    const writeString = (offset, string) => {
        for (let i = 0; i < string.length; i++) {
            view.setUint8(offset + i, string.charCodeAt(i));
        }
    };
    
    const writeFloat32 = (offset, value) => {
        view.setFloat32(offset, value, true);
    };
    
    const writeInt32 = (offset, value) => {
        view.setInt32(offset, value, true);
    };
    
    const writeInt16 = (offset, value) => {
        view.setInt16(offset, value, true);
    };
    
    // WAV header
    writeString(0, 'RIFF');
    writeInt32(4, 36 + samples.length * 2);
    writeString(8, 'WAVE');
    writeString(12, 'fmt ');
    writeInt32(16, 16);
    writeInt16(20, 1);
    writeInt16(22, 1);
    writeInt32(24, sampleRate);
    writeInt32(28, sampleRate * 2);
    writeInt16(32, 2);
    writeInt16(34, 16);
    writeString(36, 'data');
    writeInt32(40, samples.length * 2);
    
    // Write audio data
    let offset = 44;
    for (let i = 0; i < samples.length; i++) {
        const sample = Math.max(-1, Math.min(1, samples[i]));
        writeInt16(offset, sample < 0 ? sample * 0x8000 : sample * 0x7FFF);
        offset += 2;
    }
    
    return buffer;
}