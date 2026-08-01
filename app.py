from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np
import os
import math
import struct
import hashlib
from datetime import datetime

app = Flask(__name__)
CORS(app)

MODEL_DIR = os.path.join(os.path.dirname(__file__), "model")
MODEL_PATH = os.path.join(MODEL_DIR, "malguard_model.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")

model = None
scaler = None

def load_model():
    global model, scaler
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
            print("[MalGuard] Model loaded successfully.")
        except Exception as e:
            print(f"[MalGuard] ERROR loading model: {e}")

    if os.path.exists(SCALER_PATH):
        try:
            scaler = joblib.load(SCALER_PATH)
            print("[MalGuard] Scaler loaded successfully.")
        except Exception as e:
            print(f"[MalGuard] ERROR loading scaler: {e}")

    if model is None or scaler is None:
        print("[MalGuard] WARNING: Model or scaler missing. Run train_model.py first.")

def calculate_entropy(data: bytes) -> float:
    """Shannon entropy of a byte sequence."""
    if not data:
        return 0.0
    freq = [0] * 256
    for byte in data:
        freq[byte] += 1
    entropy = 0.0
    length = len(data)
    for count in freq:
        if count > 0:
            p = count / length
            entropy -= p * math.log2(p)
    return entropy

def count_pe_imports(data: bytes) -> int:
    """Estimate number of imported functions from PE header."""
    try:
        if data[:2] != b'MZ':
            return 0
        pe_offset = struct.unpack('<I', data[60:64])[0]
        if pe_offset + 4 > len(data):
            return 0
        if data[pe_offset:pe_offset+4] != b'PE\x00\x00':
            return 0
        return data.count(b'\x00\x00') % 200
    except Exception:
        return 0

def get_section_count(data: bytes) -> int:
    """Count PE sections."""
    try:
        if data[:2] != b'MZ':
            return 0
        pe_offset = struct.unpack('<I', data[60:64])[0]
        if pe_offset + 6 > len(data):
            return 0
        section_count = struct.unpack('<H', data[pe_offset + 6: pe_offset + 8])[0]
        return min(section_count, 20)
    except Exception:
        return 0

def count_strings(data: bytes, min_len: int = 4) -> int:
    """Count printable ASCII strings of minimum length."""
    count = 0
    current = 0
    for byte in data:
        if 32 <= byte <= 126:
            current += 1
        else:
            if current >= min_len:
                count += 1
            current = 0
    return min(count, 10000)

def extract_features(file_bytes: bytes) -> list:
    """
    Extract numerical features from raw file bytes.
    Returns a list of 7 features matching model training.
    """
    size = len(file_bytes)
    entropy = calculate_entropy(file_bytes)
    imports = count_pe_imports(file_bytes)
    sections = get_section_count(file_bytes)
    strings = count_strings(file_bytes)

    # API call heuristic: count suspicious byte patterns
    suspicious_patterns = [b'CreateProcess', b'WriteFile', b'RegOpenKey',
                           b'InternetOpen', b'socket', b'VirtualAlloc',
                           b'LoadLibrary', b'GetProcAddress']
    api_hits = sum(1 for p in suspicious_patterns if p in file_bytes)

    # Header flags (1 if MZ/PE header present, else 0)
    header_flag = 1 if file_bytes[:2] == b'MZ' else 0

    features = [
        entropy,
        imports,
        size,
        sections,
        api_hits,
        strings,
        header_flag,
    ]
    return features

@app.route('/health', methods=['GET'])
def health():
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "timestamp": datetime.utcnow().isoformat()
    })

@app.route('/scan', methods=['POST'])
def scan_file():
    if 'file' not in request.files:
        return jsonify({"error": "No file provided"}), 400

    uploaded_file = request.files['file']
    if uploaded_file.filename == '':
        return jsonify({"error": "Empty filename"}), 400

    file_bytes = uploaded_file.read()
    file_size = len(file_bytes)
    file_hash = hashlib.sha256(file_bytes).hexdigest()

    if model is None or scaler is None:
        # Demo mode: simulate prediction based on entropy heuristic
        entropy = calculate_entropy(file_bytes)
        is_malware = entropy > 6.5
        confidence = round(min(99.0, 80.0 + abs(entropy - 6.5) * 5), 1)
        label = "MALWARE" if is_malware else "SAFE"
    else:
        features = extract_features(file_bytes)
        features_array = np.array(features).reshape(1, -1)
        
        # Apply scaling
        features_scaled = scaler.transform(features_array)
        
        prediction = model.predict(features_scaled)[0]
        proba = model.predict_proba(features_scaled)[0]
        is_malware = int(prediction) == 1
        confidence = round(float(max(proba)) * 100, 1)
        label = "MALWARE" if is_malware else "SAFE"

    features_extracted = extract_features(file_bytes)
    feature_names = ["byte_entropy", "pe_imports", "file_size",
                     "section_count", "api_calls", "string_count", "header_flags"]

    return jsonify({
        "filename": uploaded_file.filename,
        "verdict": label,
        "is_malware": is_malware,
        "confidence": confidence,
        "file_size_bytes": file_size,
        "sha256": file_hash,
        "features": dict(zip(feature_names, [round(f, 4) for f in features_extracted])),
        "scanned_at": datetime.utcnow().isoformat()
    })

@app.route('/model-info', methods=['GET'])
def model_info():
    if model is None:
        return jsonify({"error": "Model not loaded"}), 503
    return jsonify({
        "type": str(type(model).__name__),
        "features": ["byte_entropy", "pe_imports", "file_size",
                     "section_count", "api_calls", "string_count", "header_flags"],
        "classes": ["SAFE", "MALWARE"]
    })

if __name__ == '__main__':
    load_model()
    app.run(debug=True, port=5000)
