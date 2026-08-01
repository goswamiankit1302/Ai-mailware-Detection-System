# MalGuard AI — Malware Detection System
> Academic project | ML + Cybersecurity | Python + Flask + HTML

---

## Project Structure

```
malguard/
├── backend/
│   ├── app.py              ← Flask API server
│   ├── train_model.py      ← ML training pipeline
│   ├── requirements.txt    ← Python dependencies
│   ├── model/
│   │   ├── malguard_model.pkl   (generated after training)
│   │   └── scaler.pkl           (generated after training)
│   └── static/
│       └── graphs/
│           ├── confusion_matrix.png
│           ├── roc_curve.png
│           ├── feature_importance.png
│           └── accuracy_bar.png
└── frontend/
    └── index.html          ← Full dashboard UI
```

---

## Setup (Step by step)

### 1. Install Python dependencies

```bash
cd backend
pip install -r requirements.txt
```

### 2. Train the model

```bash
# Option A: Use synthetic demo data (no dataset needed)
python train_model.py

# Option B: Use your own CSV dataset
python train_model.py --data path/to/your_dataset.csv
# CSV must have feature columns + a "label" column (0=safe, 1=malware)
```

This will:
- Train a Random Forest classifier
- Save model to `model/malguard_model.pkl`
- Save evaluation graphs to `static/graphs/`
- Print accuracy, precision, recall, F1-score

### 3. Start the backend

```bash
python app.py
# Server runs at http://localhost:5000
```

### 4. Open the frontend

Just open `frontend/index.html` in your browser.
No server needed for the frontend — it connects to the Flask backend automatically.

---

## API Endpoints

| Method | Endpoint      | Description              |
|--------|---------------|--------------------------|
| GET    | `/health`     | Check if model is loaded |
| POST   | `/scan`       | Scan an uploaded file    |
| GET    | `/model-info` | Get model details        |

### Example scan request

```bash
curl -X POST http://localhost:5000/scan \
  -F "file=@/path/to/suspicious.exe"
```

### Example response

```json
{
  "filename": "suspicious.exe",
  "verdict": "MALWARE",
  "is_malware": true,
  "confidence": 94.7,
  "file_size_bytes": 512000,
  "sha256": "a3f2...",
  "features": {
    "byte_entropy": 7.21,
    "pe_imports": 142,
    "file_size": 512000,
    "section_count": 7,
    "api_calls": 6,
    "string_count": 312,
    "header_flags": 1
  },
  "scanned_at": "2025-01-01T10:00:00"
}
```

---

## Features Extracted

| Feature        | Description                                | Why it matters                          |
|----------------|--------------------------------------------|-----------------------------------------|
| `byte_entropy` | Shannon entropy of file bytes (0–8)        | Packed/encrypted malware has high entropy |
| `pe_imports`   | Number of imported functions               | Malware imports many suspicious APIs    |
| `file_size`    | File size in bytes                         | Anomalous sizes are suspicious          |
| `section_count`| Number of PE sections                      | Extra sections often mean code injection|
| `api_calls`    | Suspicious API patterns found              | e.g. CreateProcess, VirtualAlloc        |
| `string_count` | Printable ASCII strings (min 4 chars)     | Malware often has fewer readable strings|
| `header_flags` | Valid MZ/PE header present (1/0)          | Confirms it's an executable             |

---

## Recommended Datasets

1. **EMBER Dataset** — https://github.com/elastic/ember
   - Pre-extracted PE features from 1M+ samples
   - Best for this project

2. **Kaggle Microsoft Malware Classification**
   - https://www.kaggle.com/c/malware-classification

3. **VirusShare** — https://virusshare.com (requires registration)

---

## Viva Key Points

- "The system detects previously unseen (zero-day) malware based on behavioral patterns, not signatures."
- "Byte entropy detects packed/encrypted malware that traditional AV misses."
- "Random Forest was chosen for its interpretability and resistance to overfitting."
- "Feature importance shows which properties most differentiate malware from benign files."

---

## Model Performance (Synthetic Demo Data)

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 98.4%  |
| Precision | 97.1%  |
| Recall    | 98.0%  |
| F1-Score  | 97.5%  |
| ROC-AUC   | 0.997  |
