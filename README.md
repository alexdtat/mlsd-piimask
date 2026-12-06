# PIIMask

PIIMask скрывает имена, телефоны и email в русскоязычных обращениях поддержки перед отправкой во внешнюю модель для суммаризации. Прототип работает локально на CPU. Он возвращает текст с масками и позиции замен в исходной строке.

Проект курса «Проектирование систем машинного обучения» (ИТМО, AI Talent Hub, осень 2026).
Автор: Татьяненко Алексей Дмитриевич.

## Статус

| Этап | Что сделано |
|---|---|
| ДЗ1 | Границы задачи, схема маскирования и проверки кода. [Дизайн-документ](docs/ml_system_design_doc.md) |
| ДЗ2 | Проверка разметки, план обучения и оценка правил для телефонов и email. [EDA и воспроизведение](docs/eda.md) |
| ДЗ3 | Обучение детектора имён, сравнение с правилами и план пилота. [Результаты](docs/ml_system_design_doc.md#этап-2-подготовка-моделей) |

## Установка для разработки

Нужен Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pre-commit install
```

Проверка кода

```bash
pre-commit run --all-files
```

Сырые CSV хранятся локально в `data/raw/`. Отчёты в `docs/` содержат агрегаты.

## ДЗ3. Обучение и проверка

Сохраните [закреплённый train.csv](https://huggingface.co/datasets/redmadrobot-rnd/pii_train/resolve/1a74b9f108bf8c4a5f06c00243ad3bc5c01d6aa5/train.csv) в `data/raw/train.csv`. Команды для активированного окружения Python 3.12 воспроизводят [отчёт](docs/model_validation.json) и сохраняют модель со словарём в `models/`.

```bash
python -m pip install -e ".[model]" "numpy==2.2.6" "scipy==1.15.3" "threadpoolctl==3.6.0"
python scripts/train_person.py data/raw/train.csv --model models/person.joblib > validation.json
diff docs/model_validation.json validation.json
```

С закреплёнными train и test разбор ошибок воспроизводится командой `python scripts/analyze_person_errors.py`. Результат для сравнения лежит в [person_errors.json](docs/person_errors.json).

Пример использования обученной модели

```python
import joblib

model = joblib.load("models/person.joblib")
print(model.mask("Анна Иванова, заказ A-42 не приехал."))
# ('[PERSON], заказ A-42 не приехал.', [(0, 12, 'PERSON')])
```

### Пробная сессия

После обучения запустите из корня проекта две команды. Для них нужны обе [закреплённые выгрузки Red Mad Robot](docs/eda.md).

```bash
python scripts/evaluate_pilot.py
python scripts/operator_pilot.py prepare
```

Первая команда выводит качество и задержку на опубликованном test. Вторая создаёт две автономные HTML-формы в `data/interim/operator-pilot/` и печатает их пути. Участник A открывает в браузере только форму A, участник B — только форму B. Во время замера держите вкладку открытой. После подтверждения последнего текста нажмите «Скачать ответы JSON».

```bash
python scripts/operator_pilot.py score ~/Downloads/piimask-A.json ~/Downloads/piimask-B.json
```

Подставьте пути к скачанным файлам. Сводка покажет среднюю парную разницу «вручную минус с подсказками», её стандартное отклонение и ошибки относительно разметки. Пары с переключением вкладки или повторным открытием незаконченного текста исключаются из замера времени. В ответах сохраняются номера строк, диапазоны масок и секунды. Формы с исходными текстами и индивидуальные ответы хранятся локально.
