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
| ДЗ4 | HTTP-сервис на CPU и нагрузочный тест. [Внедрение](docs/ml_system_design_doc.md#4-внедрение) |

## Установка для разработки

Нужен Python 3.11+.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
pre-commit install
```

Проверка кода

```bash
pre-commit run --all-files
```

[GitHub Actions](.github/workflows/ci.yml) запускается при открытии и обновлении PR, а также при push в `main` и `review_fixes`. На Linux и macOS проверяем установку пакета под Python 3.12, сбор сведений о CPU и памяти и запускаем тесты. На Linux дополнительно проверяем код и форматирование через Ruff. CI не скачивает данные и веса, поэтому тесты с обученной моделью выполняются только локально.

Сырые CSV хранятся локально в `data/raw/`. Отчёты в `docs/` содержат агрегаты.

## ДЗ3. Обучение и проверка

Сохраните [закреплённый train.csv](https://huggingface.co/datasets/redmadrobot-rnd/pii_train/resolve/1a74b9f108bf8c4a5f06c00243ad3bc5c01d6aa5/train.csv) в `data/raw/train.csv`. Команды для активированного окружения Python 3.12 воспроизводят [отчёт](docs/model_validation.json) и сохраняют модель со словарём в `models/`.

```bash
python -m pip install -e ".[model]" "numpy==2.2.6" "scipy==1.15.3" "threadpoolctl==3.6.0"
python scripts/train_person.py data/raw/train.csv --model models/person.joblib > validation.json
diff docs/model_validation.json validation.json
```

Установку и запуск выполняйте из корня проекта одним интерпретатором. Команда `python -c "import sys, piimask; print(sys.executable, piimask.__file__)"` должна показать Python из окружения и пакет из `src/piimask`. При ошибке импорта проверьте окружение и повторите установку с `python -m pip`. Задавать `PYTHONPATH` вручную не требуется.

С закреплёнными train и test разбор ошибок воспроизводится командой `python scripts/analyze_person_errors.py`. Результат для сравнения лежит в [person_errors.json](docs/person_errors.json).

Пример использования обученной модели

```python
import joblib

model = joblib.load("models/person.joblib")
print(model.mask("Анна Иванова, заказ A-42 не приехал."))
# ('[PERSON], заказ A-42 не приехал.', [(0, 12, 'PERSON')])
```

### Дополнительные проверки

Тестам нужны зависимости `.[model]`. Если весов нет, проверки обученной модели пропускаются. Для [сравнения порогов и анализа имён](docs/thresholds.md) нужны исходные train.csv и модель ДЗ3. Оба скрипта выводят JSON в терминал, веса и отчёты ДЗ3 остаются без изменений.

```bash
python -m unittest discover -s tests -v
python scripts/validate_thresholds.py
python scripts/check_initials.py
```

### Пробная сессия

Для сведений о CPU и памяти скрипт оценки использует `/proc` на Linux и `sysctl` на macOS. Если эти сведения недоступны, в отчёте останется архитектура процессора, а объём памяти будет `null`.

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

## HTTP-сервис

На Linux из корня проекта установите зависимости и запустите Gunicorn. Используется модель, собранная по инструкции ДЗ3 в `models/person.joblib`. Другой путь можно передать через `PIIMASK_MODEL`.

```bash
python -m pip install -e ".[model,service]"
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 gunicorn \
  --preload --worker-class sync --workers 2 --bind 127.0.0.1:8000 'piimask.service:create_app()'
```

В другом терминале:

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/mask -H 'Content-Type: application/json' \
  --data '{"text":"Анна Иванова, заказ A-42 не приехал."}'
```

```json
{"masked_text":"[PERSON], заказ A-42 не приехал.","spans":[{"start":0,"end":12,"type":"PERSON"}]}
```

Диапазоны полуоткрытые, в символах Unicode исходного текста. Пустая строка даёт пустой результат. Максимальный размер тела запроса — 64 КиБ. Ошибки запроса возвращаются с кодом 4xx.

Нагрузочный тест запускает собственные процессы на свободном порту loopback, прогревает их и останавливает после замера. Запускать сервис отдельно для теста не требуется.

```bash
python scripts/load_test.py
```
