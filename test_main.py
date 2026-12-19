import json
import numpy as np
import pytest

import main
from main import (
    ExperimentConfig,
    MODEL_FACTORIES,
    BinaryTargetHandler,
    ClassBalanceHandler,
    NaNFHandler,
    ShapeHandler,
    build_default_validator,
    compute_metric,
    create_model,
    run_experiment,
)


def test_chain_passes_valid_data():
    from sklearn.datasets import load_breast_cancer
    data = load_breast_cancer()
    result = build_default_validator().handle(data.data, data.target)
    assert result.passed is True
    assert result.messages == []


def test_chain_rejects_nan():
    X = np.ones((60, 2))
    X[0, 0] = np.nan
    y = np.array([0, 1] * 30)
    result = build_default_validator().handle(X, y)
    assert result.passed is False
    assert any("NaN" in m for m in result.messages)


def test_chain_rejects_single_class():
    X = np.ones((60, 2))
    y = np.zeros(60, dtype=int)
    result = build_default_validator().handle(X, y)
    assert result.passed is False
    assert any("2 classes" in m for m in result.messages)


def test_chain_rejects_imbalance():
    X = np.ones((60, 2))
    y = np.array([0] * 58 + [1, 1])
    result = build_default_validator().handle(X, y)
    assert result.passed is False
    assert any("imbalance" in m for m in result.messages)


def test_chain_order_respected():
    X = np.ones((60, 2))
    X[0, 0] = np.nan
    y = np.zeros(60, dtype=int)
    head = NaNFHandler()
    head.set_next(BinaryTargetHandler())
    result = head.handle(X, y)
    assert result.passed is False
    assert any("NaN" in m for m in result.messages)
    assert not any("2 classes" in m for m in result.messages)


def test_create_model_known():
    model = create_model("logreg")
    assert type(model).__name__ == "LogisticRegression"


def test_create_model_unknown():
    with pytest.raises(ValueError, match="Unknown model"):
        create_model("nope")


def test_registry_extensible():
    from sklearn.dummy import DummyClassifier

    class DummyFactory(main.ModelFactory):
        def create(self):
            return DummyClassifier(strategy="most_frequent")

    MODEL_FACTORIES["dummy"] = DummyFactory
    try:
        report = run_experiment(ExperimentConfig(model="dummy"))
        assert report["model"] == "DummyClassifier"
    finally:
        MODEL_FACTORIES.pop("dummy", None)


def test_pipeline_ok():
    report = run_experiment(ExperimentConfig())
    assert report["status"] == "ok"
    assert report["model"] == "LogisticRegression"
    assert report["metric"] == "f1"
    assert 0.0 <= report["metric_value"] <= 1.0


def test_pipeline_forest_accuracy():
    report = run_experiment(ExperimentConfig(model="forest", metric="accuracy"))
    assert report["model"] == "RandomForestClassifier"
    assert 0.0 <= report["metric_value"] <= 1.0


def test_pipeline_unknown_metric():
    with pytest.raises(ValueError, match="Unknown metric"):
        run_experiment(ExperimentConfig(metric="nope"))


def test_reproducible():
    a = run_experiment(ExperimentConfig())
    b = run_experiment(ExperimentConfig())
    assert a["metric_value"] == b["metric_value"]


def test_scaler_not_fitted_on_test(monkeypatch):
    from sklearn.datasets import load_breast_cancer
    from sklearn.model_selection import train_test_split

    data = load_breast_cancer()
    X_train, _, _, _ = train_test_split(
        data.data,
        data.target,
        test_size=0.25,
        random_state=7,
        stratify=data.target,
    )

    fitted_shapes: list[tuple] = []

    class SpyScaler:
        def fit_transform(self, X_):
            fitted_shapes.append(X_.shape)
            return X_

        def transform(self, X_):
            return X_

    monkeypatch.setattr(main, "StandardScaler", lambda: SpyScaler())
    run_experiment(ExperimentConfig())
    assert fitted_shapes == [X_train.shape]


def test_cli_ok(tmp_path):
    out = tmp_path / "report.json"
    code = main.main(["--model", "logreg", "--output", str(out)])
    assert code == 0
    data = json.loads(out.read_text())
    assert data["status"] == "ok"


def test_cli_failed(tmp_path, monkeypatch):
    """ValueError внутри pipeline -> status=failed и код возврата 1."""
    def boom(config):
        raise ValueError("boom")

    monkeypatch.setattr(main, "run_experiment", boom)
    out = tmp_path / "report.json"
    code = main.main(["--model", "logreg", "--output", str(out)])
    assert code == 1
    data = json.loads(out.read_text())
    assert data["status"] == "failed"
    assert "boom" in data["messages"][0]