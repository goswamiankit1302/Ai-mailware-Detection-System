import pytest
import requests
import os
import time
import subprocess
import signal

BASE_URL = "http://127.0.0.1:5000"

@pytest.fixture(scope="session", autouse=True)
def start_server():
    # Start the Flask app
    process = subprocess.Popen(["python", "app.py"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    time.sleep(3)  # Wait for server to start
    yield
    # Terminate the app
    process.terminate()

def test_health():
    response = requests.get(f"{BASE_URL}/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert data["model_loaded"] is True

def test_model_info():
    response = requests.get(f"{BASE_URL}/model-info")
    assert response.status_code == 200
    data = response.json()
    assert "type" in data
    assert "features" in data
    assert len(data["features"]) == 7

def test_scan_safe():
    # Create a small fake "safe" file (valid MZ header)
    content = b"MZ" + b"\x00" * 100
    files = {"file": ("safe.exe", content)}
    response = requests.post(f"{BASE_URL}/scan", files=files)
    assert response.status_code == 200
    data = response.json()
    assert data["verdict"] == "SAFE"
    assert data["is_malware"] is False

def test_scan_malware():
    # Create a high-entropy "malicious" file (random bytes)
    import os
    content = os.urandom(1024 * 10) # 10KB random bytes (high entropy)
    files = {"file": ("malware.bin", content)}
    response = requests.post(f"{BASE_URL}/scan", files=files)
    assert response.status_code == 200
    data = response.json()
    # High entropy should trigger malware verdict in demo mode or trained model
    assert data["verdict"] == "MALWARE"
    assert data["is_malware"] is True

def test_scan_no_file():
    response = requests.post(f"{BASE_URL}/scan")
    assert response.status_code == 400
    assert "error" in response.json()

def test_scan_empty_filename():
    files = {"file": ("", b"")}
    response = requests.post(f"{BASE_URL}/scan", files=files)
    assert response.status_code == 400
