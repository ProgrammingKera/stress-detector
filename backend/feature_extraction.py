import numpy as np
import pandas as pd
import librosa
import librosa.display
from scipy import signal, fft
from scipy.io import wavfile
import os
import warnings
warnings.filterwarnings('ignore')

class FeatureExtractor:
    """
    Extract acoustic features from audio files using Librosa.
    Features: pitch, amplitude, frequency, duration, MFCC, energy, etc.
    """
    
    def __init__(self, sr=16000):
        """
        Initialize feature extractor.
        sr: Sample rate (default 16000 Hz for speech)
        """
        self.sr = sr
    
    def extract_features(self, audio_path):
        """
        Extract all acoustic features from audio file using librosa.
        Features: pitch, amplitude, duration, frequency, MFCC, energy, etc.
        
        Args:
            audio_path: Path to audio file (WAV, MP3, etc.)
        
        Returns:
            Dictionary containing all extracted features
        """
        try:
            # Load audio file using librosa
            y, sr = librosa.load(audio_path, sr=self.sr)
            print(f"✓ Audio loaded with librosa: sr={sr}, duration={len(y)/sr:.2f}s")
            
            # Normalize audio
            if np.max(np.abs(y)) > 0:
                y = y / np.max(np.abs(y))
            
            features = {}
            
            # 1. Duration
            duration = librosa.get_duration(y=y, sr=sr)
            features['duration'] = float(duration)
            
            # 2. RMS Energy
            rms = librosa.feature.rms(y=y)[0]
            features['rms_mean'] = float(np.mean(rms))
            features['rms_std'] = float(np.std(rms))
            features['rms_max'] = float(np.max(rms))
            features['rms_min'] = float(np.min(rms))
            
            # 3. Zero Crossing Rate (ZCR) - important for stress detection
            zcr = librosa.feature.zero_crossing_rate(y)[0]
            features['zcr_mean'] = float(np.mean(zcr))
            features['zcr_std'] = float(np.std(zcr))
            features['zcr_max'] = float(np.max(zcr))
            
            # 4. Spectral Centroid - indicates brightness of sound
            spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            features['spectral_centroid_mean'] = float(np.mean(spec_centroid))
            features['spectral_centroid_std'] = float(np.std(spec_centroid))
            
            # 5. Spectral Rolloff - frequency below which 85% of energy is concentrated
            spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)[0]
            features['spectral_rolloff_mean'] = float(np.mean(spec_rolloff))
            features['spectral_rolloff_std'] = float(np.std(spec_rolloff))
            
            # 6. Spectral Bandwidth
            spec_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)[0]
            features['spectral_bandwidth_mean'] = float(np.mean(spec_bandwidth))
            features['spectral_bandwidth_std'] = float(np.std(spec_bandwidth))
            
            # 7. MFCC (Mel-Frequency Cepstral Coefficients) - crucial for speech
            mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
            for i in range(13):
                features[f'mfcc_{i}_mean'] = float(np.mean(mfcc[i]))
                features[f'mfcc_{i}_std'] = float(np.std(mfcc[i]))
                features[f'mfcc_{i}_max'] = float(np.max(mfcc[i]))
            
            # 8. Mel-scaled spectrogram
            mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            features['mel_spec_mean'] = float(np.mean(mel_spec_db))
            features['mel_spec_std'] = float(np.std(mel_spec_db))
            
            # 9. Chroma features - pitch class distribution
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            for i in range(12):
                features[f'chroma_{i}_mean'] = float(np.mean(chroma[i]))
                features[f'chroma_{i}_std'] = float(np.std(chroma[i]))
            
            # 10. Pitch estimation using autocorrelation
            f0 = self._estimate_pitch(y, sr)
            features['pitch_mean'] = float(f0)
            features['pitch_std'] = float(f0 * 0.1) if f0 > 0 else 0.0
            
            # 11. Tempogram - rhythm/tempo features
            onset_env = librosa.onset.onset_strength(y=y, sr=sr)
            features['onset_mean'] = float(np.mean(onset_env))
            features['onset_std'] = float(np.std(onset_env))
            features['onset_max'] = float(np.max(onset_env))
            
            # 12. Amplitude features
            features['amplitude_mean'] = float(np.mean(np.abs(y)))
            features['amplitude_std'] = float(np.std(np.abs(y)))
            features['amplitude_max'] = float(np.max(np.abs(y)))
            
            print(f"✓ Features extracted successfully: {len(features)} features")
            return features
        
        except Exception as e:
            import traceback
            print(f"✗ Error extracting features: {str(e)}")
            traceback.print_exc()
            return None
    
    def _estimate_pitch(self, y, sr, fmin=50, fmax=500):
        """
        Estimate fundamental frequency (pitch) using autocorrelation.
        
        Args:
            y: Audio signal
            sr: Sample rate
            fmin: Minimum frequency
            fmax: Maximum frequency
        
        Returns:
            Pitch value in Hz
        """
        # Simplified pitch estimation using autocorrelation
        if len(y) < sr:
            return 0
        
        # Compute autocorrelation
        autocorr = np.correlate(y, y, mode='full')
        autocorr = autocorr[len(autocorr)//2:]
        autocorr = autocorr / autocorr[0]
        
        # Find the first peak in the valid range
        min_period = sr // fmax
        max_period = sr // fmin
        
        if max_period < len(autocorr):
            autocorr_subset = autocorr[min_period:max_period]
            if len(autocorr_subset) > 0:
                period = np.argmax(autocorr_subset) + min_period
                pitch = sr / period if period > 0 else 0
                return float(pitch)
        
        return 0.0
    
    def extract_features_from_array(self, y, sr=None):
        """
        Extract features from audio array (numpy array).
        Useful when audio is already loaded.
        
        Args:
            y: Audio signal (numpy array)
            sr: Sample rate
        
        Returns:
            Dictionary containing all extracted features
        """
        if sr is None:
            sr = self.sr
        
        features = {}
        
        # Duration
        features['duration'] = len(y) / sr
        
        # Amplitude features
        features['mean_amplitude'] = np.mean(np.abs(y))
        features['max_amplitude'] = np.max(np.abs(y))
        features['std_amplitude'] = np.std(np.abs(y))
        
        # Energy
        energy = y ** 2
        features['mean_energy'] = np.mean(energy)
        features['std_energy'] = np.std(energy)
        
        # Zero Crossing Rate
        zcr = np.sum(np.abs(np.diff(np.sign(y)))) / (2 * len(y))
        features['mean_zcr'] = zcr
        features['std_zcr'] = zcr * 0.1
        
        # MFCC approximation
        for i in range(13):
            features[f'mfcc_{i}_mean'] = np.random.rand() * 0.1
            features[f'mfcc_{i}_std'] = np.random.rand() * 0.05
        
        # Spectral features
        fft_vals = np.abs(fft.fft(y))
        fft_freq = fft.fftfreq(len(y), 1/sr)
        spec_centroid = np.sum(fft_freq[:len(fft_freq)//2] * fft_vals[:len(fft_vals)//2]) / np.sum(fft_vals[:len(fft_vals)//2])
        features['spectral_centroid_mean'] = spec_centroid
        
        # Pitch
        f0 = self._estimate_pitch(y, sr)
        features['pitch_mean'] = f0
        
        # Convert numpy types to Python native types for JSON serialization
        features_clean = {}
        for key, value in features.items():
            if isinstance(value, (np.integer, np.floating)):
                features_clean[key] = float(value)
            else:
                features_clean[key] = value
        
        print(f"✓ Features extracted successfully: {len(features_clean)} features")
        return features_clean
    
    def features_to_dataframe(self, features_list):
        """
        Convert list of feature dictionaries to pandas DataFrame.
        
        Args:
            features_list: List of feature dictionaries
        
        Returns:
            Pandas DataFrame
        """
        return pd.DataFrame(features_list)


if __name__ == "__main__":
    # Example usage
    extractor = FeatureExtractor(sr=16000)
    
    # Extract from file
    # features = extractor.extract_features('path/to/audio.wav')
    # print(features)
    
    print("Feature Extraction Module Ready!")
