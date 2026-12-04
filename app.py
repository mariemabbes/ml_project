from fastapi import FastAPI, HTTPException

from model_pipeline import load_model, predict as predict_churn

app = FastAPI()

MODEL_PATH = "classifier.joblib"

try:
    model = load_model(MODEL_PATH)
except Exception as e:
    model = None
    print("Erreur de chargement du modèle :", e)


@app.post("/predict")
def predict(features: dict):
    """
    Effectue une prédiction en fonction des caractéristiques fournies.
    Args: features (dict): dictionnaire contenant les caractéristiques.
    Returns: dict: dictionnaire avec la prédiction du modèle.
    Raises: HTTPException: si une erreur survient pendant la prédiction.
    """
    if model is None:
        raise HTTPException(status_code=500, detail="Modèle non chargé")
    try:
        return {"prediction": predict_churn(model, features)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Erreur de prédiction : {e}")
