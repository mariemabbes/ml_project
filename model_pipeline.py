"""
model_pipeline.py
Fonctions modulaires pour le pipeline ML de prédiction du churn clients.
"""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


def prepare_data(csv_path, test_size=0.2, random_state=1):
    """
    Charge le CSV et prépare les données pour l'entraînement.

    Args:
        csv_path (str): chemin vers le fichier Churn_Modelling.csv
        test_size (float): proportion des données pour le test
        random_state (int): graine aléatoire pour la reproductibilité

    Returns:
        tuple: X_train, X_test, y_train, y_test
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Fichier introuvable : {csv_path}")

    df = pd.read_csv(csv_path)

    if "Exited" not in df.columns:
        raise ValueError("La colonne cible 'Exited' est absente du fichier.")

    # Encoder Gender (Female/Male -> 0/1)
    df["Gender"] = LabelEncoder().fit_transform(df["Gender"])

    # Supprimer les colonnes inutiles pour la prédiction
    columns_to_drop = ["RowNumber", "CustomerId", "Surname", "Geography"]
    df = df.drop(columns=columns_to_drop)

    # Séparer les variables explicatives (X) et la cible (y)
    X = df.drop(columns=["Exited"])
    y = df["Exited"]

    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def train_model(X_train, y_train, n_estimators=100, random_state=42):
    """
    Entraîne un modèle RandomForest.

    Args:
        X_train: variables explicatives d'entraînement
        y_train: cible d'entraînement
        n_estimators (int): nombre d'arbres
        random_state (int): graine aléatoire

    Returns:
        RandomForestClassifier: modèle entraîné
    """
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=random_state)
    model.fit(X_train, y_train)
    return model


def evaluate_model(model, X_test, y_test):
    """
    Évalue le modèle sur les données de test.

    Args:
        model: modèle entraîné
        X_test: variables explicatives de test
        y_test: cible de test

    Returns:
        dict: accuracy, matrice de confusion et rapport de classification
    """
    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    matrix = confusion_matrix(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    print(f"Accuracy : {accuracy * 100:.2f}%")
    print("Matrice de confusion :")
    print(matrix)
    print("Rapport de classification :")
    print(report)

    return {"accuracy": accuracy, "confusion_matrix": matrix, "report": report}


def save_model(model, path="classifier.joblib"):
    """
    Sauvegarde le modèle entraîné avec joblib.

    Args:
        model: modèle à sauvegarder
        path (str): chemin du fichier de sortie
    """
    joblib.dump(model, path)
    print(f"Modèle sauvegardé dans : {path}")


def load_model(path="classifier.joblib"):
    """
    Charge un modèle sauvegardé avec joblib.

    Args:
        path (str): chemin du fichier du modèle

    Returns:
        Le modèle chargé
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Modèle introuvable : {path}")
    model = joblib.load(path)
    print(f"Modèle chargé depuis : {path}")
    return model


def predict(model, features):
    """
    Effectue une prédiction à partir de caractéristiques brutes.

    Args:
        model: modèle entraîné
        features (dict): caractéristiques d'un client (Gender: "Male"/"Female" ou 1/0)

    Returns:
        int: 0 (le client reste) ou 1 (le client part)
    """
    columns = [
        "CreditScore",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
    ]

    data = dict(features)

    # Même encodage que prepare_data : Female -> 0, Male -> 1
    if isinstance(data.get("Gender"), str):
        gender_map = {"female": 0, "male": 1}
        key = data["Gender"].strip().lower()
        if key not in gender_map:
            raise ValueError("Gender doit être 'Male' ou 'Female'")
        data["Gender"] = gender_map[key]

    missing = [c for c in columns if c not in data]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    # Garder uniquement les colonnes du modèle, dans le bon ordre
    df = pd.DataFrame([data])[columns]
    return int(model.predict(df)[0])


def predict(model, features):
    """
    Effectue une prédiction à partir de caractéristiques brutes.

    Args:
        model: modèle entraîné
        features (dict): caractéristiques d'un client (Gender: "Male"/"Female" ou 1/0)

    Returns:
        int: 0 (le client reste) ou 1 (le client part)
    """
    columns = [
        "CreditScore",
        "Gender",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
    ]

    data = dict(features)

    # Même encodage que prepare_data : Female -> 0, Male -> 1
    if isinstance(data.get("Gender"), str):
        gender_map = {"female": 0, "male": 1}
        key = data["Gender"].strip().lower()
        if key not in gender_map:
            raise ValueError("Gender doit être 'Male' ou 'Female'")
        data["Gender"] = gender_map[key]

    missing = [c for c in columns if c not in data]
    if missing:
        raise ValueError(f"Colonnes manquantes : {missing}")

    # Garder uniquement les colonnes du modèle, dans le bon ordre
    df = pd.DataFrame([data])[columns]
    return int(model.predict(df)[0])
