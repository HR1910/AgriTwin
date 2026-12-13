#!/usr/bin/env python3
"""
AgriTwin Multi-Agent Platform - Unified Backend Server
Connects:
 1. Trust Engine (IoT Sensor Fault & Trust Analysis)
 2. Crop Prediction Agent (Recommendation + Yield + Ensemble Ranking)
 3. Irrigation Agent (ET0, NIR, Soil Moisture & Source Analysis)
 4. Crop Yield & Production Agent (Regional Yield Estimation for UP, MP, Punjab)
 5. Disease Detection Agent (MobileNetV2 CV + Microclimate Plausibility)
"""

import os
import sys
import json
import base64
import cgi
import io
import mimetypes
from http.server import HTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse, parse_qs

# Set Matplotlib and cache dirs to /tmp to prevent permission warnings
os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib_cache"
os.environ["OMP_NUM_THREADS"] = "1"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.join(BASE_DIR, "Minor Project 2")
if PROJECT_DIR not in sys.path:
    sys.path.insert(0, PROJECT_DIR)

# Global lazy agent instances
AGENTS = {
    "trust": None,
    "crop": None,
    "irrigation": None,
    "yield": None,
    "disease": None
}

def get_trust_engine():
    if AGENTS["trust"] is None:
        try:
            from trust_engine import TrustEngine
            te = TrustEngine(base_dir=PROJECT_DIR)
            te.train()
            AGENTS["trust"] = te
        except Exception as e:
            print(f"[Error] TrustEngine init failed: {e}")
    return AGENTS["trust"]

def get_crop_agent():
    if AGENTS["crop"] is None:
        try:
            from agent_crop_prediction import CropPredictionAgent
            ca = CropPredictionAgent(base_dir=PROJECT_DIR)
            ca.train()
            AGENTS["crop"] = ca
        except Exception as e:
            print(f"[Error] CropPredictionAgent init failed: {e}")
    return AGENTS["crop"]

def get_irrigation_agent():
    if AGENTS["irrigation"] is None:
        try:
            from agent_irrigation import IrrigationAgent
            ia = IrrigationAgent(base_dir=PROJECT_DIR, auto_train=True)
            AGENTS["irrigation"] = ia
        except Exception as e:
            print(f"[Error] IrrigationAgent init failed: {e}")
    return AGENTS["irrigation"]

def get_yield_agent():
    if AGENTS["yield"] is None:
        try:
            import pandas as pd
            from crop_yield_agent_punjab_up_mp import CropYieldProductionAgent
            ya = CropYieldProductionAgent()
            dataset_path = os.path.join(PROJECT_DIR, "dataset.csv")
            if os.path.exists(dataset_path):
                df = pd.read_csv(dataset_path)
                ya.train(df)
            AGENTS["yield"] = ya
        except Exception as e:
            print(f"[Error] CropYieldProductionAgent init failed: {e}")
    return AGENTS["yield"]

def get_disease_agent():
    if AGENTS["disease"] is None:
        try:
            from agent_disease_detection import DiseaseDetectionAgent
            da = DiseaseDetectionAgent()
            AGENTS["disease"] = da
        except Exception as e:
            print(f"[Error] DiseaseDetectionAgent init failed: {e}")
    return AGENTS["disease"]


class AgriTwinHandler(BaseHTTPRequestHandler):
    def _set_headers(self, status=200, content_type="application/json"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.end_headers()

    def do_OPTIONS(self):
        self._set_headers(204)

    def _read_json_body(self):
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length == 0:
            return {}
        body = self.rfile.read(content_length)
        return json.loads(body.decode("utf-8"))

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        # Static assets
        if path == "/" or path == "/index.html":
            file_path = os.path.join(BASE_DIR, "webapp", "static", "index.html")
            if os.path.exists(file_path):
                self._set_headers(200, "text/html")
                with open(file_path, "rb") as f:
                    self.wfile.write(f.read())
                return

        if path.startswith("/static/"):
            rel_path = path[len("/static/"):]
            file_path = os.path.join(BASE_DIR, "webapp", "static", rel_path)
            if os.path.exists(file_path) and not os.path.isdir(file_path):
                mime, _ = mimetypes.guess_type(file_path)
                self._set_headers(200, mime or "application/octet-stream")
                with open(file_path, "rb") as f:
                    self.wfile.write(f.read())
                return

        # API: Status & Meta
        if path == "/api/status":
            self._set_headers(200)
            self.wfile.write(json.dumps({
                "status": "online",
                "system": "AgriTwin Multi-Agent Platform",
                "agents": [
                    {"id": "trust", "name": "IoT Sensor Trust Engine", "ready": True},
                    {"id": "crop", "name": "Crop Prediction & Recommendation Agent", "ready": True},
                    {"id": "irrigation", "name": "Irrigation Scheduling Agent", "ready": True},
                    {"id": "yield", "name": "Crop Yield Production Agent (UP, MP, Punjab)", "ready": True},
                    {"id": "disease", "name": "Disease Detection Agent (CV + Microclimate)", "ready": True}
                ]
            }).encode("utf-8"))
            return

        # Sample presets
        if path == "/api/presets":
            self._set_headers(200)
            self.wfile.write(json.dumps({
                "states": ["Uttar Pradesh", "Madhya Pradesh", "Punjab"],
                "districts": {
                    "Uttar Pradesh": ["Lucknow", "Varanasi", "Kanpur", "Agra", "Meerut", "Allahabad"],
                    "Madhya Pradesh": ["Bhopal", "Indore", "Jabalpur", "Gwalior", "Ujjain"],
                    "Punjab": ["Ludhiana", "Amritsar", "Jalandhar", "Patiala", "Bathinda"]
                },
                "crops": ["Rice", "Wheat", "Maize", "Cotton", "Sugarcane", "Bajra", "Potato", "Tomato", "Gram"],
                "seasons": ["Kharif", "Rabi", "Zaid", "Whole Year"]
            }).encode("utf-8"))
            return

        # Default 404
        self._set_headers(404)
        self.wfile.write(json.dumps({"error": "Route not found"}).encode("utf-8"))

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        try:
            # 1. Trust Engine API
            if path == "/api/trust":
                data = self._read_json_body()
                te = get_trust_engine()
                if not te:
                    raise RuntimeError("Trust Engine could not be initialized")

                report = te.query(
                    sensor_id=data.get("sensor_id", "SEN_WEB_01"),
                    state=data.get("state", "UP"),
                    district=data.get("district", "Lucknow"),
                    soil_moisture=float(data.get("soil_moisture", 35.0)),
                    soil_temp=float(data.get("soil_temp", 25.0)),
                    N=float(data.get("N", 120.0)),
                    P=float(data.get("P", 45.0)),
                    K=float(data.get("K", 50.0)),
                    battery=float(data.get("battery", 85.0)),
                    signal=float(data.get("signal", 90.0))
                )

                self._set_headers(200)
                self.wfile.write(report.to_json().encode("utf-8"))
                return

            # 2. Crop Prediction Agent API
            if path == "/api/crop":
                data = self._read_json_body()
                ca = get_crop_agent()
                if not ca:
                    raise RuntimeError("Crop Prediction Agent could not be initialized")

                rep = ca.query(
                    state=data.get("state", "Uttar Pradesh"),
                    district=data.get("district", "Lucknow"),
                    month=int(data.get("month", 6)),
                    year=int(data.get("year", 2024)),
                    N=float(data.get("N", 100.0)),
                    P=float(data.get("P", 40.0)),
                    K=float(data.get("K", 40.0)),
                    pH=float(data.get("pH", 6.8)),
                    area_ha=float(data.get("area_ha", 2.0))
                )
                self._set_headers(200)
                self.wfile.write(rep.to_json().encode("utf-8"))
                return

            # 3. Irrigation Agent API
            if path == "/api/irrigation":
                data = self._read_json_body()
                ia = get_irrigation_agent()
                if not ia:
                    raise RuntimeError("Irrigation Agent could not be initialized")

                rep = ia.query(
                    state=data.get("state", "Uttar Pradesh"),
                    district=data.get("district", "Lucknow"),
                    crop=data.get("crop", "Rice"),
                    month=int(data.get("month", 7)),
                    year=int(data.get("year", 2024)),
                    area_ha=float(data.get("area_ha", 1.0))
                )
                self._set_headers(200)
                self.wfile.write(rep.to_json().encode("utf-8"))
                return

            # 4. Crop Yield Agent API
            if path == "/api/yield":
                data = self._read_json_body()
                ya = get_yield_agent()
                if not ya:
                    raise RuntimeError("Crop Yield Agent could not be initialized")

                res = ya.analyze(
                    state=data.get("state", "Uttar Pradesh"),
                    district=data.get("district", "Lucknow"),
                    crop=data.get("crop", "Wheat"),
                    crop_year=int(data.get("year", 2020)),
                    season=data.get("season", "Rabi"),
                    area=float(data.get("area", 100.0)),
                    rainfall=float(data.get("rainfall", 80.0)),
                    temperature=float(data.get("temperature", 22.0))
                )
                self._set_headers(200)
                self.wfile.write(json.dumps(res, indent=2).encode("utf-8"))
                return

            # 5. Disease Detection Agent API (Image upload / base64)
            if path == "/api/disease":
                data = self._read_json_body()
                da = get_disease_agent()
                if not da:
                    raise RuntimeError("Disease Agent could not be initialized")

                crop_req = data.get("crop", "").lower().strip()
                # Handle base64 image or local path
                image_base64 = data.get("image_base64")
                image_path = data.get("image_path")

                if image_base64:
                    if "," in image_base64:
                        image_base64 = image_base64.split(",")[1]
                    img_bytes = base64.b64decode(image_base64)
                    saved_path = os.path.join(BASE_DIR, "webapp", "uploads", "uploaded_leaf.jpg")
                    with open(saved_path, "wb") as f:
                        f.write(img_bytes)
                    image_path = saved_path
                elif not image_path:
                    # Default sample image
                    image_path = os.path.join(
                        PROJECT_DIR, "kaggle_plant_disease_general",
                        "PlantVillage", "Potato___Early_blight"
                    )
                    if os.path.exists(image_path):
                        files = [os.path.join(image_path, f) for f in os.listdir(image_path) if f.endswith(('.jpg', '.JPG', '.png'))]
                        if files:
                            image_path = files[0]

                sensor_mock = {
                    "sensor_id": data.get("sensor_id", "SEN_LEAF_01"),
                    "state": data.get("state", "UP"),
                    "district": data.get("district", "Lucknow"),
                    "soil_moisture": float(data.get("soil_moisture", 35.0)),
                    "soil_temp": float(data.get("soil_temp", 24.5)),
                    "humidity": float(data.get("humidity", 86.0)),
                    "N": float(data.get("N", 120.0)),
                    "P": float(data.get("P", 45.0)),
                    "K": float(data.get("K", 50.0)),
                    "battery": float(data.get("battery", 88.0)),
                    "signal": float(data.get("signal", 92.0))
                }

                rep = da.process(image_path, sensor_mock, crop=crop_req)
                self._set_headers(200)
                self.wfile.write(rep.to_json().encode("utf-8"))
                return

            self._set_headers(404)
            self.wfile.write(json.dumps({"error": f"Endpoint {path} not found"}).encode("utf-8"))

        except Exception as e:
            import traceback
            traceback.print_exc()
            self._set_headers(500)
            self.wfile.write(json.dumps({"error": str(e)}).encode("utf-8"))


def run_server(port=8000):
    server_address = ("127.0.0.1", port)
    httpd = HTTPServer(server_address, AgriTwinHandler)
    print(f"\n=======================================================")
    print(f" AgriTwin Multi-Agent Platform Server")
    print(f" Serving live at http://localhost:{port}")
    print(f"=======================================================\n")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
        httpd.server_close()

if __name__ == "__main__":
    port = 8000
    if len(sys.argv) > 1:
        port = int(sys.argv[1])
    run_server(port)
