"""
deploiement_prefect.py
Enregistre les flows comme déploiements et les exécute (worker).
Le flow 'all' est planifié tous les jours à 02h00.
"""

from prefect import serve

from pipeline_prefect import all_flow, evaluate_flow, install_flow, train_flow

if __name__ == "__main__":
    serve(
        all_flow.to_deployment(
            name="ml-pipeline-all",
            cron="0 2 * * *",
            tags=["full-pipeline", "mlops"],
        ),
        train_flow.to_deployment(name="ml-pipeline-train", tags=["training", "mlops"]),
        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate", tags=["evaluation", "mlops"]
        ),
        install_flow.to_deployment(name="ml-pipeline-install", tags=["setup", "mlops"]),
    )
