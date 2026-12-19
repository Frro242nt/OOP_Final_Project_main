"""Учебный ML-pipeline на датасете Breast Cancer.

Паттерны (лекции 10–12):
- Factory Method (занятие 10): создание моделей по имени через реестр.
  Проблема: if/elif в коде эксперимента при добавлении новой модели.
- Chain of Responsibility (занятие 11): валидация данных цепочкой
  независимых правил. Проблема: набор проверок меняется, а оркестратор
  не должен знать про каждую проверку отдельно.
"""
from __future__ import annotations

import argparse
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
    

# ---------- Конфигурация ----------

@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str = "breast_cancer"
    model: str = "logreg"
    metric: str = "f1"
    test_size: float = 0.25
    random_state: int = 7


# ---------- Factory Method: модели (занятие 10) ----------

class ModelFactory(ABC):
    """Абстрактная фабрика: создаёт модель по имени."""

    @abstractmethod
    def create(self):
        ...


class LogisticRegressionFactory(ModelFactory):
    def create(self):
        return LogisticRegression(max_iter=5000, random_state=7)


class DecisionTreeFactory(ModelFactory):
    def create(self):
        return DecisionTreeClassifier(max_depth=5, random_state=7)


class RandomForestFactory(ModelFactory):
    def create(self):
        return RandomForestClassifier(n_estimators=150, random_state=7)


MODEL_FACTORIES: dict[str, type[ModelFactory]] = {
    "logreg": LogisticRegressionFactory,
    "tree": DecisionTreeFactory,
    "forest": RandomForestFactory,
}


def create_model(name: str):
    """Factory Method: по имени возвращает готовую модель.

    Добавление модели = регистрация фабрики, а не правка оркестратора.
    """
    if name not in MODEL_FACTORIES:
        raise ValueError(
            f"Unknown model '{name}'. Available: {sorted(MODEL_FACTORIES)}"
        )
    return MODEL_FACTORIES[name]().create()


# ---------- Метрики (простые функции, без паттерна) ----------

def compute_metric(name: str, y_true, y_pred) -> float:
    if name == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if name == "f1":
        return float(f1_score(y_true, y_pred, average="binary"))
    raise ValueError(f"Unknown metric '{name}'. Available: ['accuracy', 'f1']")


# ---------- Chain of Responsibility: валидация (занятие 11) ----------

@dataclass(frozen=True)
class ValidationResult:
    passed: bool
    messages: list[str]


class ValidationHandler(ABC):
    """Звено цепочки валидации."""

    def __init__(self) -> None:
        self._next: ValidationHandler | None = None

    def set_next(self, handler: "ValidationHandler") -> "ValidationHandler":
        self._next = handler
        return handler

    def handle(self, X, y) -> ValidationResult:
        messages = self._check(X, y)
        if messages:
            return ValidationResult(False, messages)
        if self._next is not None:
            return self._next.handle(X, y)
        return ValidationResult(True, [])

    @abstractmethod
    def _check(self, X, y) -> list[str]:
        ...


class ShapeHandler(ValidationHandler):
    def _check(self, X, y) -> list[str]:
        problems: list[str] = []
        if X.ndim != 2:
            problems.append(f"X must be 2D, got shape {X.shape}")
        if X.shape[0] != y.shape[0]:
            problems.append("X and y length mismatch")
        if X.shape[0] < 50:
            problems.append("Dataset too small (<50 rows)")
        return problems


class NaNFHandler(ValidationHandler):
    def _check(self, X, y) -> list[str]:
        if np.isnan(X).any():
            return ["X contains NaN"]
        return []


class BinaryTargetHandler(ValidationHandler):
    """Датасет Breast Cancer бинарный — проверяем два класса."""

    def _check(self, X, y) -> list[str]:
        classes = np.unique(y)
        if len(classes) != 2:
            return [f"Expected 2 classes, got {len(classes)}"]
        return []


class ClassBalanceHandler(ValidationHandler):
    """В каждом классе должно быть хотя бы 10% объектов."""

    def _check(self, X, y) -> list[str]:
        _, counts = np.unique(y, return_counts=True)
        share = counts.min() / counts.sum()
        if share < 0.1:
            return [f"Class imbalance too high: min share={share:.3f}"]
        return []


def build_default_validator() -> ValidationHandler:
    """Собирает цепочку: shape → NaN → binary target → balance."""
    head = ShapeHandler()
    head.set_next(NaNFHandler()).set_next(BinaryTargetHandler()).set_next(
        ClassBalanceHandler()
    )
    return head


# ---------- Оркестратор ----------

def run_experiment(config: ExperimentConfig) -> dict:
    """Последовательность: данные → проверка → split → предобработка →
    обучение → оценка. Возвращает отчёт-словарь.
    """
    data = load_breast_cancer()
    X, y = data.data, data.target

    validator = build_default_validator()
    validation = validator.handle(X, y)
    if not validation.passed:
        return {
            "configuration": asdict(config),
            "status": "validation_failed",
            "messages": validation.messages,
        }

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=y,
    )

    # Инвариант: scaler обучается только на train
    scaler = StandardScaler()
    X_train_t = scaler.fit_transform(X_train)
    X_test_t = scaler.transform(X_test)

    model = create_model(config.model)
    model.fit(X_train_t, y_train)
    y_pred = model.predict(X_test_t)

    metric_value = compute_metric(config.metric, y_test, y_pred)

    return {
        "configuration": asdict(config),
        "model": type(model).__name__,
        "metric": config.metric,
        "metric_value": round(metric_value, 4),
        "status": "ok",
    }


# ---------- CLI ----------

def format_report(report: dict) -> str:
    lines = [
        "=== ML experiment report ===",
        f"status       : {report['status']}",
    ]
    if report["status"] == "ok":
        cfg = report["configuration"]
        lines += [
            f"dataset      : {cfg['dataset']}",
            f"model        : {report['model']}",
            f"metric       : {report['metric']}",
            f"metric_value : {report['metric_value']}",
            f"test_size    : {cfg['test_size']}",
            f"random_state : {cfg['random_state']}",
        ]
    else:
        for msg in report.get("messages", []):
            lines.append(f"error        : {msg}")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Breast Cancer classification pipeline")
    parser.add_argument(
        "--model",
        choices=tuple(MODEL_FACTORIES),
        default="logreg",
    )
    parser.add_argument(
        "--metric",
        choices=("accuracy", "f1"),
        default="f1",
    )
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--random-state", "--seed", dest="random_state", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("artifacts/report.json"))
    args = parser.parse_args(argv)

    config = ExperimentConfig(
        model=args.model,
        metric=args.metric,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    try:
        report = run_experiment(config)
        exit_code = 0 if report["status"] == "ok" else 1
    except ValueError as exc:
        report = {
            "status": "failed",
            "configuration": asdict(config),
            "messages": [str(exc)],
        }
        exit_code = 1

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(format_report(report), end="")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())