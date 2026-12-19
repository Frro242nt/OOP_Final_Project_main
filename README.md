# ML-pipeline: классификация Breast Cancer

Учебный воспроизводимый pipeline бинарной классификации на встроенном датасете
Breast Cancer (scikit-learn). Последовательность шагов:
данные → проверка → split → предобработка → обучение → оценка → сохранение
результата. Работает на CPU, без API-ключей и внешних сервисов.

## Запуск

```bash
uv run --with scikit-learn python main.py
uv run --with scikit-learn --with pytest pytest
```

Примеры:

```bash
uv run --with scikit-learn python main.py --model forest --metric accuracy
uv run --with scikit-learn python main.py --model tree --seed 42 --output artifacts/tree.json
```

## Пример вывода

См. `artifacts/example_report.json`:

```json
{
  "configuration": {
    "dataset": "breast_cancer",
    "model": "logreg",
    "metric": "f1",
    "test_size": 0.25,
    "random_state": 7
  },
  "model": "LogisticRegression",
  "metric": "f1",
  "metric_value": 0.9832,
  "status": "ok"
}
```

Текстовый формат в консоли:

```
=== ML experiment report ===
status       : ok
dataset      : breast_cancer
model        : LogisticRegression
metric       : f1
metric_value : 0.9832
test_size    : 0.25
random_state : 7
```

## Почему один файл

В проекте 1 датасет, 3 модели, 2 метрики, 4 правила валидации. Разбиение на
6 модулей (`data.py`, `validation.py`, `models.py`…) добавило бы импорты и
навигацию без новой гибкости. `main.py` размечен секциями
`# ---------- ... ----------`; при росте секции выносятся в модули без
изменения публичного API. Это сознательный отказ от преждевременной
модуляризации.

## Обоснование паттернов

### Factory Method — модели через реестр фабрик

| Вопрос | Ответ |
|---|---|
| Какая проблема? | Выбор модели ветвился бы в оркестраторе (`if/elif` в `run_experiment()`), и каждая новая модель правила бы `main.py`. |
| Варианты | `if/elif` в оркестраторе; простая функция `create_model(name, **kw)`; Factory Method с реестром фабрик. |
| Почему выбрали | Добавление модели = новая фабрика + строка в `MODEL_FACTORIES`; оркестратор не меняется; фабрика и модель тестируются отдельно. |
| Цена | Абстрактный класс + реестр; для 3 моделей окупается, для 1 — был бы оверинжинирингом. |
| Чем проверили | `test_create_model_known`; `test_create_model_unknown`; `test_registry_extensible` (новая модель подключается без правок `run_experiment`). |

### Chain of Responsibility — валидация цепочкой правил

| Вопрос | Ответ |
|---|---|
| Какая проблема? | Набор проверок (shape, NaN, классы, баланс) меняется; оркестратор не должен знать про каждую проверку отдельно. |
| Варианты | Последовательные `if` в оркестраторе; функция с набором проверок; цепочка обработчиков. |
| Почему выбрали | Каждое правило — отдельный класс, легко добавить/убрать/переставить; цепочка останавливается на первом нарушении. |
| Цена | Уровень косвенности; для 4 правил оправдано, для 1–2 — проще функция. |
| Чем проверили | `test_chain_passes_valid_data`; `test_chain_rejects_nan`; `test_chain_rejects_single_class`; `test_chain_rejects_imbalance`; `test_chain_order_respected` (первое нарушение останавливает цепочку). |

## Отклонённые паттерны

- **Template Method** — оркестратор один (`run_experiment`), подклассы не нужны; функция проще.
- **Observer** — событий обучения нет; логирование — явный `print` / `write_text`.
- **Strategy для метрик** — метрик две; функция `compute_metric(name, ...)` проще реестра стратегий.
- **Builder** — конфиг — frozen dataclass с дефолтами; отдельный Builder добавил бы классы.
- **Singleton** — глобальное состояние мешает тестам и воспроизводимости.
- **Facade** — `run_experiment` уже играет роль фасада; отдельный Facade был бы дублированием.

## Воспроизводимость и отсутствие утечки

- `train_test_split(..., random_state=7, stratify=y)` — фиксированный split.
- `random_state=7` во всех моделях (`LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`).
- Препроцессор: `fit_transform` только на train, `transform` на test — инвариант прямо в `run_experiment`.
- Тесты: `test_reproducible`, `test_scaler_not_fitted_on_test` (шпион: `fit_transform` получил ровно train-shape).

## Структура проекта

```
ml-pipeline/
├── main.py                      # pipeline, паттерны, CLI
├── test_main.py                 # тесты
├── README.md
├── pyproject.toml
├── .gitignore
└── artifacts/
    └── example_report.json      # пример вывода запуска
```

Учебный воспроизводимый pipeline бинарной классификации на встроенном датасете
Breast Cancer (scikit-learn). Последовательность шагов:
данные → проверка → split → предобработка → обучение → оценка → сохранение
результата. Работает на CPU, без API-ключей и внешних сервисов.

## Запуск

```bash
uv run --with scikit-learn python main.py
uv run --with scikit-learn --with pytest pytest

