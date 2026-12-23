"""Anonymous lap inference worker."""

import sys
import json
import numpy as np
from xgboost import XGBClassifier
from common import CACHE

if __name__ == "__main__":
    xgb = XGBClassifier(n_jobs=2)
    xgb.load_model(CACHE / f"xgb_{int(sys.argv[1])}.json")
    print(json.dumps(xgb.predict_proba(np.array([json.load(sys.stdin)]))[0].tolist()))
