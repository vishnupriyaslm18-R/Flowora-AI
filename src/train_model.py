import os
import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# Project paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "traffic_data.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "traffic_model.pkl"
)


# Create models folder
os.makedirs(MODEL_DIR, exist_ok=True)


# Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())


# Remove missing values
df = df.dropna()


# Features and target
X = df.drop("traffic_level", axis=1)
y = df["traffic_level"]


# Categorical columns
categorical_features = [
    "traffic_density",
    "day_of_week",
    "road_type"
]


# Numerical columns
numeric_features = [
    "vehicle_count",
    "average_speed",
    "hour"
]


# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_features
        ),
        (
            "numeric",
            "passthrough",
            numeric_features
        )
    ]
)


# Random Forest ML model
classifier = RandomForestClassifier(
    n_estimators=150,
    random_state=42,
    class_weight="balanced"
)


# Complete ML pipeline
model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", classifier)
    ]
)


# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)


# Train model
print("\nTraining Random Forest model...")

model.fit(X_train, y_train)


# Prediction
y_pred = model.predict(X_test)


# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\n==============================")
print("FLOWORA AI MODEL RESULT")
print("==============================")

print(f"\nModel Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        zero_division=0
    )
)


# Save model
joblib.dump(model, MODEL_PATH)

print("\n==============================")
print("Model saved successfully!")
print("==============================")
print("Location:")
print(MODEL_PATH)