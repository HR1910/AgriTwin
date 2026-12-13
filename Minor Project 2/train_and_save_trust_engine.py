import os, sys
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import joblib
from trust_engine import TrustEngine

te = TrustEngine()
te.train()
joblib.dump(te.clf, "trust_clf.joblib")
joblib.dump(te.reg, "trust_reg.joblib")
joblib.dump(te.imputer, "trust_imputer.joblib")
joblib.dump(te.le_fault, "trust_le.joblib")
print("[TrustEngine] Saved trust_clf, trust_reg, trust_imputer, trust_le successfully!")
