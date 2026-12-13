from mlflow.tracking import MlflowClient

from jobscope.evaluation import EvaluationResult
from jobscope.extraction import RunInfo
from jobscope.tracking import EXPERIMENT_NAME, log_evaluation, results_to_metrics

RESULTS = {"seniority": EvaluationResult(macro_f1=0.5, per_class_f1={"junior": 1.0, "senior": 0.0})}


def test_results_to_metrics_flattens_fields_and_classes() -> None:
    assert results_to_metrics(RESULTS, prefix="test_") == {
        "test_seniority_macro_f1": 0.5,
        "test_seniority_f1_junior": 1.0,
        "test_seniority_f1_senior": 0.0,
    }


def test_log_evaluation_records_params_metrics_tags_and_texts(local_mlflow: MlflowClient) -> None:
    info = RunInfo(
        params={"model": "fake-model", "prompt_version": "v2"},
        metrics={"api_calls": 3.0},
        texts={"prompt.txt": "consignes"},
    )

    run_id = log_evaluation("prompted_llm", "train", RESULTS, info)

    run = local_mlflow.get_run(run_id)
    assert run.data.params == {"model": "fake-model", "prompt_version": "v2"}
    assert run.data.metrics["seniority_macro_f1"] == 0.5
    assert run.data.metrics["api_calls"] == 3.0
    assert run.data.tags["approach"] == "prompted_llm"
    assert run.data.tags["split"] == "train"
    experiment = local_mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    assert experiment is not None and run.info.experiment_id == experiment.experiment_id
    artifacts = [artifact.path for artifact in local_mlflow.list_artifacts(run_id)]
    assert artifacts == ["prompt.txt"]
