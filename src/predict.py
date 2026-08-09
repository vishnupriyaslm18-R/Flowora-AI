import os
import joblib
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "traffic_model.pkl")

def predict_traffic(vehicle_count, average_speed, traffic_density,
                    hour, day_of_week, road_type):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            "Model not found. Run: python src/train_model.py"
        )

    model = joblib.load(MODEL_PATH)

    input_data = pd.DataFrame([{
        "vehicle_count": vehicle_count,
        "average_speed": average_speed,
        "traffic_density": traffic_density,
        "hour": hour,
        "day_of_week": day_of_week,
        "road_type": road_type,
    }])

    prediction = model.predict(input_data)[0]

    probabilities = model.predict_proba(input_data)[0]
    confidence = float(max(probabilities) * 100)

    return prediction, confidence
