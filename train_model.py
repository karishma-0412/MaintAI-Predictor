import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
import joblib

# ---------- Load Dataset ----------
df = pd.read_csv("data/ai4i2020_real.csv")

# ---------- Drop unnecessary ----------
df = df.drop(["UDI", "Product ID", "Type"], axis=1)

# ---------- Features ----------
X = df[[
    'Air temperature [K]',
    'Process temperature [K]',
    'Rotational speed [rpm]',
    'Torque [Nm]',
    'Tool wear [min]'
]]

# ---------- Targets ----------
y = df[["TWF", "HDF", "PWF", "OSF", "RNF"]]

print("Features:", X.columns)

# ---------- Split ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------- Model ----------
base_model = RandomForestClassifier(n_estimators=100, random_state=42)
model = MultiOutputClassifier(base_model)

model.fit(X_train, y_train)

# ---------- Accuracy ----------
score = model.score(X_test, y_test)
print(f"Accuracy: {score:.4f}")

# ---------- Save ----------
joblib.dump(model, "model.pkl")

print("✅ Model trained successfully with all features!")