"""
pipeline_prefect.py
Orchestration du pipeline ML avec Prefect.

Exemples :
    python pipeline_prefect.py --flow code
    python pipeline_prefect.py --flow train
    python pipeline_prefect.py --flow evaluate
    python pipeline_prefect.py --flow all
"""

import argparse
import os
import subprocess
import sys

from prefect import flow, task

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)

DATA_PATH = "Churn_Modelling.csv"
MODEL_PATH = "classifier.joblib"
REPO_URL = "https://github.com/mariemabbes/ml_project.git"

# On ne cible que nos fichiers (sinon venv/ serait scanné : très lent)
FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


def run_cmd(cmd):
    """Exécute une commande et lève une erreur si elle échoue."""
    print(f"$ {' '.join(cmd)}")
    subprocess.run(cmd, check=True)


# ---------------------------------------------------------------
# TASKS : récupération du projet, dépendances et suivi du code
# ---------------------------------------------------------------
@task(name="Récupérer le projet (git)")
def fetch_project():
    if os.path.isdir(".git"):
        # Le projet est déjà là : on récupère les dernières modifications
        run_cmd(["git", "pull", "--ff-only"])
    else:
        # Sinon on clone le repo distant
        run_cmd(["git", "clone", REPO_URL, "ml_project_clone"])


@task(name="Installer les dépendances")
def install_dependencies():
    run_cmd([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])


@task(name="Formatage du code")
def format_code():
    run_cmd([sys.executable, "-m", "black", *FILES])


@task(name="Qualité du code")
def code_quality():
    run_cmd([sys.executable, "-m", "flake8", "--max-line-length=100", *FILES])


@task(name="Sécurité du code")
def code_security():
    # -ll : ne remonte que les problèmes de sévérité moyenne ou haute
    run_cmd([sys.executable, "-m", "bandit", "-q", "-ll", *FILES])


@task(name="Tests unitaires")
def unit_tests():
    run_cmd([sys.executable, "-m", "pytest", "-v", "tests/"])


# ---------------------------------------------------------------
# TASKS : données et modèle (appellent les fonctions de model_pipeline)
# ---------------------------------------------------------------
@task(name="Préparation des données")
def prepare_data_task(csv_path=DATA_PATH):
    return prepare_data(csv_path)


@task(name="Entraînement du modèle")
def train_model_task(X_train, y_train):
    return train_model(X_train, y_train)


@task(name="Sauvegarder le modèle")
def save_model_task(model, path=MODEL_PATH):
    save_model(model, path)


@task(name="Charger le modèle")
def load_model_task(path=MODEL_PATH):
    return load_model(path)


@task(name="Évaluer le modèle")
def evaluate_model_task(model, X_test, y_test):
    return evaluate_model(model, X_test, y_test)


@task(name="Lancer l'API FastAPI")
def start_api():
    run_cmd(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "app:app",
            "--reload",
            "--host",
            "0.0.0.0",
            "--port",
            "8000",
        ]
    )


# ---------------------------------------------------------------
# FLOWS
# ---------------------------------------------------------------
@flow(name="install")
def install_flow():
    install_dependencies()


@flow(name="code")
def code_flow():
    install_dependencies()
    format_code()
    code_quality()
    code_security()
    unit_tests()


@flow(name="train")
def train_flow():
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, X_test, y_test)


@flow(name="all")
def all_flow():
    # Première étape : récupérer le projet depuis le repo distant
    fetch_project()
    # Étapes de suivi du code AVANT la préparation des données
    code_flow()
    X_train, X_test, y_train, y_test = prepare_data_task()
    model = train_model_task(X_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, X_test, y_test)


@flow(name="api")
def api_flow():
    start_api()


FLOWS = {
    "install": install_flow,
    "code": code_flow,
    "train": train_flow,
    "entrainement": train_flow,
    "evaluate": evaluate_flow,
    "all": all_flow,
    "api": api_flow,
}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pipeline Prefect")
    parser.add_argument("--flow", choices=FLOWS.keys(), default="all")
    args = parser.parse_args()
    FLOWS[args.flow]()
