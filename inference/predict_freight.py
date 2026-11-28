import joblib
import pandas as pd
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR
    / "freight_preprocessing"
    / "models"
    / "predict_freight_model.pkl"
)

def load_model(model_path=MODEL_PATH):
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    model = joblib.load(model_path)
    return model


def predict_freight_cost(input_data):
    """
    Predict freight cost for new vendor invoices.

    Parameters
    ----------
    input_data : dict

    Returns
    -------
    pd.DataFrame with predicted freight cost
    """

    model = load_model()

    input_df = pd.DataFrame(input_data)
    input_df['Predicted_Freight'] = model.predict(input_df).round()

    return input_df


if __name__ == "__main__":
    # Example inference run (local testing)
    sample_data = {
        "Dollars": [18500, 9000,3000,200]
    }

    prediction = predict_freight_cost(sample_data)
    print(prediction)
     
     