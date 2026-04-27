# train_confidence.py
import numpy as np
from sklearn.linear_model import LogisticRegression
import joblib

# Dummy training data (replace with real features)
X = np.array([[0.5, 200, 0.1], [0.8, 250, 0.05], [0.2, 150, 0.2]])
y = np.array([1, 1, 0])  # 1 = confident, 0 = nervous

model = LogisticRegression()
model.fit(X, y)

joblib.dump(model, "model/confidence_model.pkl")
print("✅ Confidence model saved")
