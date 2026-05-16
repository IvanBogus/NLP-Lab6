# NLP Lab 6. Нейромережевий аналіз стрічок новин

Python-проєкт для web-scraping українських новинних RSS-стрічок, порівняльного аналізу змісту та аналізу тональності з використанням штучних нейронних мереж.

Проєкт виконує завдання для варіанта `1,7`: збирає стрічки новин із трьох веб-джерел, зберігає їх у файлах, виконує порівняльний аналіз змісту стрічок і визначає тональність новин.

## Можливості

- збирання live RSS-стрічок із `Українська правда`, `Укрінформ`, `BBC News Україна`;
- збереження окремих стрічок і загального корпусу в `data/raw`;
- нормалізація текстів, токенізація та TF-IDF-представлення;
- порівняльний аналіз джерел через контрастні терміни, біграми й `MLPClassifier`;
- аналіз тональності через seed-корпус і нейромережевий класифікатор;
- автоматична генерація CSV/JSON-метрик, SVG-графіків, Markdown-звіту та PDF.

## Структура

- `src/lab6_news_pipeline.py` - основний pipeline.
- `scripts/run_pipeline.py` - точка запуску.
- `data/raw` - зібрані стрічки новин і резервний корпус.
- `data/processed` - нормалізовані документи.
- `reports/metrics` - CSV/JSON-метрики.
- `reports/figures` - SVG-візуалізації.
- `reports/REPORT.md` - підсумковий академічний опис виконання.
- `NLP-Lab6.pdf` - PDF-версія підсумкового звіту.

## Встановлення

Рекомендовано використовувати Python 3.11+.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Запуск

```powershell
python scripts\run_pipeline.py
```

За замовчуванням збирається до 15 новин з одного джерела. За потреби це значення можна змінити:

```powershell
python scripts\run_pipeline.py --limit-per-source 8
```

Після запуску оновлюються:

- `data/raw/news_collected.csv`
- `data/raw/pravda_news_feed.txt`
- `data/raw/ukrinform_news_feed.txt`
- `data/raw/bbc_news_feed.txt`
- `data/processed/normalized_documents.csv`
- `reports/metrics/source_neural_analysis.json`
- `reports/metrics/sentiment_neural_analysis.json`
- `reports/REPORT.md`
- `NLP-Lab6.pdf`

Якщо веб-джерело тимчасово недоступне, pipeline доповнює корпус локальним резервним набором у `data/raw/fallback_news.csv`, щоб результати залишались відтворюваними.

## Поточний результат

Поточний згенерований корпус містить `45` web-новин:

- `15` новин із `Українська правда`;
- `15` новин із `Укрінформ`;
- `15` новин із `BBC News Україна`.

Ключові результати збережено у:

- `reports/metrics/source_neural_analysis.json`;
- `reports/metrics/sentiment_neural_analysis.json`;
- `reports/metrics/sentiment_items.csv`;
- `reports/REPORT.md`;
- `NLP-Lab6.pdf`.

## Перевірка

```powershell
python -m py_compile src\lab6_news_pipeline.py scripts\run_pipeline.py
python scripts\run_pipeline.py
```

## GitHub

Рекомендований корінь репозиторію - саме ця папка `NLP-Lab6`. Папка `Метода` з методичними матеріалами та навчальними прикладами не є частиною публічного проєкту.
