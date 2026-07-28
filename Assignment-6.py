import requests
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
# ==========================================
# Fetch Weather Data from Open-Meteo API
# ==========================================

url = (
    "https://archive-api.open-meteo.com/v1/era5"
    "?latitude=28.6139"
    "&longitude=77.2090"
    "&start_date=2025-01-01"
    "&end_date=2025-12-31"
    "&hourly=temperature_2m,"
    "relative_humidity_2m,"
    "surface_pressure,"
    "wind_speed_10m"
)

response = requests.get(url)

data = response.json()
# ==========================================
# Create DataFrame
# ==========================================

df = pd.DataFrame({
    "Time": data["hourly"]["time"],
    "Temperature": data["hourly"]["temperature_2m"],
    "Humidity": data["hourly"]["relative_humidity_2m"],
    "Pressure": data["hourly"]["surface_pressure"],
    "WindSpeed": data["hourly"]["wind_speed_10m"]
})
print("=" * 60)
print("First Five Records")
print("=" * 60)

print(df.head())
print("\nCreating Weather_Class...")

df["Weather_Class"] = df["Temperature"].apply(
    lambda x: "Warm" if x >= 25 else "Cool"
)
print("\nWeather Class Distribution")
print(df["Weather_Class"].value_counts())
print("\nInput Features")

features = [
    "Temperature",
    "Humidity",
    "Pressure",
    "WindSpeed"
]

for feature in features:
    print("-", feature)

print("\nTarget Variable")
print("Weather_Class")
print("\nMissing Values")
print(df.isnull().sum())
encoder = LabelEncoder()

df["Weather_Class"] = encoder.fit_transform(df["Weather_Class"])
X = df[[
    "Temperature",
    "Humidity",
    "Pressure",
    "WindSpeed"
]]

y = df["Weather_Class"]
# ==========================================
# Split Dataset
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))
# ==========================================
# Feature Scaling
# ==========================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

print("\nFeature scaling completed.")
# ==========================================
# Train SVM Model
# ==========================================

model = SVC(
    kernel="rbf",
    random_state=42
)

model.fit(X_train, y_train)

print("\nSVM Model Trained Successfully.")
# ==========================================
# Predict
# ==========================================

y_pred = model.predict(X_test)

print("\nPrediction Completed.")
# ==========================================
# Model Evaluation
# ==========================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n========== RESULTS ==========")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")

print("\nClassification Report")
print(classification_report(y_test, y_pred))
# ==========================================
# Confusion Matrix
# ==========================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=encoder.classes_,
    yticklabels=encoder.classes_
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.show()