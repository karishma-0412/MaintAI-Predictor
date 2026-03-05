import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib

# Sample synthetic dataset (replace with your actual machine data)
data = pd.DataFrame({
    'temperature': [50, 60, 70, 80],
    'vibration': [1.2, 2.4, 1.8, 2.9],
    'load': [200, 220, 250, 270],
    'pressure': [30, 35, 40, 45],
    'humidity': [50, 55, 60, 65],
    'operating_hours': [1000, 1500, 2000, 2500],
    'failure': [0, 0, 1, 1]
})

X = data.drop('failure', axis=1)
y = data['failure']

model = RandomForestClassifier()
model.fit(X, y)

joblib.dump(model, 'model.pkl')
print("✅ Model saved as model.pkl")