"""Copy the current champion's bundle from the registry into artifacts/ (what the API image ships)."""
import os, shutil
import mlflow
from mlflow.tracking import MlflowClient

mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))
mv = MlflowClient().get_model_version_by_alias("churn-model", "champion")
os.makedirs("export_tmp", exist_ok=True)
path = mlflow.artifacts.download_artifacts(run_id=mv.run_id, artifact_path="bundle", dst_path="export_tmp")
shutil.copytree(path, "artifacts", dirs_exist_ok=True)
shutil.rmtree("export_tmp", ignore_errors=True)
print(f"Exported champion v{mv.version} (run {mv.run_id}) to artifacts/")
