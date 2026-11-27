"""
main.py
Point d'entrée : exécute les étapes du pipeline via des arguments CLI.

Exemples :
    python main.py --prepare
    python main.py --train
    python main.py --evaluate
"""

import argparse

from model_pipeline import (
    evaluate_model,
    load_model,
    prepare_data,
    save_model,
    train_model,
)


def main():
    parser = argparse.ArgumentParser(description="Pipeline ML - Churn clients")
    parser.add_argument(
        "--data", default="Churn_Modelling.csv", help="chemin du fichier CSV"
    )
    parser.add_argument(
        "--model", default="classifier.joblib", help="chemin du fichier modèle"
    )
    parser.add_argument(
        "--prepare", action="store_true", help="charger et préparer les données"
    )
    parser.add_argument(
        "--train", action="store_true", help="entraîner le modèle et le sauvegarder"
    )
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="charger le modèle sauvegardé et l'évaluer",
    )
    args = parser.parse_args()

    if not (args.prepare or args.train or args.evaluate):
        parser.print_help()
        return

    # Les données sont nécessaires pour toutes les étapes
    X_train, X_test, y_train, y_test = prepare_data(args.data)

    if args.prepare:
        print(f"Données prêtes : train={X_train.shape}, test={X_test.shape}")

    if args.train:
        model = train_model(X_train, y_train)
        save_model(model, args.model)
        print("Entraînement terminé.")

    if args.evaluate:
        model = load_model(args.model)
        evaluate_model(model, X_test, y_test)


if __name__ == "__main__":
    main()
