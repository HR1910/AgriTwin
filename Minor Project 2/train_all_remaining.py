import subprocess
import sys

crops = ["sugarcane", "millet", "bpld", "wheat"]

for crop in crops:
    print(f"\n>>>>>>>> STARTING TRAINING FOR {crop.upper()} <<<<<<<<")
    cmd = [sys.executable, "train_crop_models.py", crop]
    res = subprocess.run(cmd)
    if res.returncode != 0:
        print(f"Error training {crop}! Exited with code {res.returncode}")
        break
    print(f">>>>>>>> COMPLETED TRAINING FOR {crop.upper()} <<<<<<<<\n")
