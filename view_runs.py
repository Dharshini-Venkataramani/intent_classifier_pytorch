import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
client = mlflow.tracking.MlflowClient()

experiment = client.get_experiment_by_name("intent-classifier")
runs = client.search_runs(experiment_ids=[experiment.experiment_id])

print(f"{'Run':<10} {'embed_dim':<12} {'lr':<10} {'epochs':<8} {'test_accuracy':<15}")
print("-" * 60)
for run in runs:
    params = run.data.params
    metrics = run.data.metrics
    print(f"{run.info.run_id[:8]:<10} {params.get('embed_dim',''):<12} {params.get('learning_rate',''):<10} {params.get('epochs',''):<8} {metrics.get('test_accuracy',''):<15}")