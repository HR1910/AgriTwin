import os, sys, glob
sys.path.insert(0, os.path.abspath("Minor Project 2"))
from agent_disease_detection import DiseaseDetectionAgent

agent = DiseaseDetectionAgent()
sensor_mock = {
    "sensor_id": "SEN_LEAF_01", "state": "UP", "district": "Lucknow",
    "soil_moisture": 35.0, "soil_temp": 24.5, "humidity": 86.0,
    "N": 120.0, "P": 45.0, "K": 50.0, "battery": 88.0, "signal": 92.0
}

crops_to_test = [
    ("cotton", "Minor Project 2/Disease agent/cotton/bacterial_blight"),
    ("rice", "Minor Project 2/Disease agent/Rice/RiceDiseaseDataset/train/LeafBlast"),
    ("sugarcane", "Minor Project 2/Disease agent/Sugarcane/RedRot"),
    ("millet", "Minor Project 2/Disease agent/Millet/rust"),
    ("bpld", "Minor Project 2/Disease agent/BPLD Dataset/Yellow Mosaic 220"),
    ("wheat", "Minor Project 2/Disease agent/Wheat/train/Yellow Rust")
]

print("\n================== FULL PIPELINE INFERENCE TEST ==================")
for crop_key, folder in crops_to_test:
    imgs = [os.path.join(folder, f) for f in os.listdir(folder) if not f.startswith(".")]
    if not imgs:
        print(f"No image in {folder}")
        continue
    sample_img = imgs[0]
    report = agent.process(image_path=sample_img, sensor_data=sensor_mock, crop=crop_key)
    print(f"Crop Target: {crop_key.upper()}")
    print(f"  Image: {os.path.basename(sample_img)}")
    print(f"  Predicted Class: {report.predicted_class} (Confidence: {report.confidence_pct}%)")
    print(f"  Crop Label: {report.crop} | Diseased: {report.is_diseased}")
    print(f"  Co-Risk Analysis: {report.environmental_co_risk}")
    print(f"  Prescription: {report.chemical_treatment}")
    print("------------------------------------------------------------------")
