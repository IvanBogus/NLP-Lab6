from __future__ import annotations

import argparse
import csv
import html
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import urlparse
from xml.etree import ElementTree

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
METRICS_DIR = REPORTS_DIR / "metrics"
FIGURES_DIR = REPORTS_DIR / "figures"
FALLBACK_PATH = RAW_DIR / "fallback_news.csv"

NEWS_SOURCES = {
    "pravda": {
        "name": "Українська правда",
        "rss": "https://www.pravda.com.ua/rss/view_news/",
    },
    "ukrinform": {
        "name": "Укрінформ",
        "rss": "https://www.ukrinform.ua/rss/block-lastnews",
    },
    "bbc": {
        "name": "BBC News Україна",
        "rss": "https://feeds.bbci.co.uk/ukrainian/rss.xml",
    },
}

UKRAINIAN_STOP_WORDS = {
    "а", "аби", "або", "але", "без", "би", "був", "була", "були", "було", "бути",
    "в", "вам", "вами", "вас", "ваш", "ваша", "ваше", "ваші", "вже", "ви", "від",
    "він", "вона", "вони", "воно", "все", "всім", "всіх", "де", "для", "до", "дуже",
    "ж", "за", "з", "зі", "із", "й", "її", "їм", "їх", "і", "коли", "крізь", "лише",
    "мене", "мені", "ми", "мій", "моя", "моє", "мої", "на", "над", "нам", "нами", "нас",
    "наш", "наша", "наше", "не", "нема", "ні", "ну", "о", "об", "от", "перед", "під",
    "по", "при", "про", "свій", "своя", "своє", "свої", "та", "так", "таки", "там",
    "те", "тебе", "тобі", "то", "той", "тою", "тут", "ти", "у", "усе", "усі", "хай",
    "хоч", "це", "цей", "ця", "ці", "чи", "ще", "що", "щоб", "я", "як", "яка", "який",
    "які", "бо", "його", "тепер", "тільки", "хто", "чого", "десь", "знову", "такий",
    "таке", "така", "отже", "адже", "наче", "мов", "немов", "нього", "ній", "ним",
    "собі", "себе", "же", "потім", "неї", "уже", "треба", "щось", "йому", "також",
    "цього", "час", "день", "дня", "року", "років", "році", "сьогодні", "учора",
}

POSITIVE_MARKERS = {
    "підтрим", "віднов", "успіх", "зрост", "перемог", "домов", "допомог", "покращ",
    "розвит", "запуст", "відкри", "посил", "збільш", "схвал", "врят", "працює",
}

NEGATIVE_MARKERS = {
    "атака", "удар", "загин", "поран", "руйн", "обстр", "втрат", "криз", "загроз",
    "пожеж", "вибух", "скандал", "злочин", "окуп", "затрим", "смерт", "штраф",
}

SENTIMENT_SEED_CORPUS = [
    ("Уряд схвалив програму відновлення громад і збільшив фінансування лікарень", "positive"),
    ("Волонтери відкрили центр підтримки для дітей та родин переселенців", "positive"),
    ("Україна отримала додаткову допомогу для енергетики та медицини", "positive"),
    ("Місто запустило новий освітній сервіс для школярів", "positive"),
    ("Партнери домовилися посилити захист критичної інфраструктури", "positive"),
    ("Компанія повідомила про зростання виробництва та нові робочі місця", "positive"),
    ("Російський обстріл пошкодив житлові будинки, є поранені", "negative"),
    ("Слідство заявило про корупційну схему і затримання посадовців", "negative"),
    ("Експерти попередили про загрозу нових кібератак", "negative"),
    ("Унаслідок вибуху загинули люди та зруйновано інфраструктуру", "negative"),
    ("Економісти зафіксували падіння експорту та ризики для бізнесу", "negative"),
    ("Лікарі повідомили про зростання кількості тяжких випадків інфекції", "negative"),
    ("Комітет розглянув законопроєкт про оновлення адміністративних процедур", "neutral"),
    ("Міністерство оприлюднило статистику роботи державних сервісів", "neutral"),
    ("У столиці відбулася нарада щодо організації транспортного руху", "neutral"),
    ("Аналітики пояснили зміни у правилах подання електронних документів", "neutral"),
    ("Музей представив календар подій на наступний місяць", "neutral"),
    ("Регулятор опублікував звіт про стан ринку за квартал", "neutral"),
]


@dataclass
class NewsItem:
    source: str
    source_name: str
    title: str
    summary: str
    url: str
    published: str
    mode: str

    @property
    def text(self) -> str:
        return f"{self.title}. {self.summary}".strip()


def ensure_directories() -> None:
    for directory in (RAW_DIR, PROCESSED_DIR, REPORTS_DIR, METRICS_DIR, FIGURES_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def normalize_text(text: str) -> str:
    text = html.unescape(text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^А-Яа-яІіЇїЄєҐґA-Za-z0-9'\-\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.lower().strip()


def tokenize(text: str) -> list[str]:
    tokens = re.findall(r"[а-яіїєґa-z]+(?:['-][а-яіїєґa-z]+)?", normalize_text(text), flags=re.IGNORECASE)
    return [token for token in tokens if len(token) > 1 and token not in UKRAINIAN_STOP_WORDS]


def fetch_url(url: str, timeout: int = 15) -> str:
    import requests

    headers = {
        "User-Agent": "Mozilla/5.0 academic NLP lab crawler",
        "Accept-Language": "uk-UA,uk;q=0.9,en;q=0.7",
    }
    response = requests.get(url, headers=headers, timeout=timeout)
    response.raise_for_status()
    response.encoding = response.apparent_encoding or response.encoding
    return response.text


def clean_summary(text: str) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def parse_rss(source_key: str, source_name: str, rss_text: str, limit: int) -> list[NewsItem]:
    root = ElementTree.fromstring(rss_text)
    channel_items = root.findall(".//item")
    parsed: list[NewsItem] = []
    for item in channel_items[: limit * 3]:
        title = clean_summary(item.findtext("title", ""))
        summary = clean_summary(item.findtext("description", ""))
        url = clean_summary(item.findtext("link", ""))
        published_raw = clean_summary(item.findtext("pubDate", ""))
        published = ""
        if published_raw:
            try:
                published = parsedate_to_datetime(published_raw).date().isoformat()
            except Exception:
                published = published_raw[:30]
        if len(title) < 12 or not url:
            continue
        parsed.append(NewsItem(source_key, source_name, title, summary, url, published, "web"))
        if len(parsed) >= limit:
            break
    return parsed


def scrape_sources(limit_per_source: int) -> tuple[list[NewsItem], str]:
    items: list[NewsItem] = []
    errors: list[str] = []
    for source_key, source in NEWS_SOURCES.items():
        try:
            rss_text = fetch_url(source["rss"])
            items.extend(parse_rss(source_key, source["name"], rss_text, limit_per_source))
        except Exception as exc:
            errors.append(f"{source_key}: {exc}")

    items = deduplicate_items(items)
    if all(count_by_source(items).get(source, 0) >= max(3, limit_per_source // 2) for source in NEWS_SOURCES):
        return items, "web"

    fallback = read_fallback_news()
    supplemented = False
    seen = {normalize_text(item.title) for item in items}
    for source_key in NEWS_SOURCES:
        current = count_by_source(items).get(source_key, 0)
        needed = limit_per_source - current
        if needed <= 0:
            continue
        additions = [
            item for item in fallback
            if item.source == source_key and normalize_text(item.title) not in seen
        ][:needed]
        for item in additions:
            seen.add(normalize_text(item.title))
        items.extend(additions)
        supplemented = supplemented or bool(additions)

    if items:
        return deduplicate_items(items), "web+fallback" if supplemented else "web"
    return fallback, "fallback: " + "; ".join(errors[:3])


def deduplicate_items(items: list[NewsItem]) -> list[NewsItem]:
    result: list[NewsItem] = []
    seen: set[tuple[str, str]] = set()
    for item in items:
        key = (item.source, normalize_text(item.title))
        if key in seen:
            continue
        seen.add(key)
        result.append(item)
    return result


def count_by_source(items: list[NewsItem]) -> Counter[str]:
    return Counter(item.source for item in items)


def read_fallback_news() -> list[NewsItem]:
    if not FALLBACK_PATH.exists():
        write_fallback_news()
    with FALLBACK_PATH.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        return [
            NewsItem(
                source=row["source"],
                source_name=row["source_name"],
                title=row["title"],
                summary=row["summary"],
                url=row["url"],
                published=row["published"],
                mode="fallback",
            )
            for row in reader
        ]


def write_fallback_news() -> None:
    rows = [
        ["pravda", "Українська правда", "Уряд погодив пакет рішень для енергетичної стійкості громад", "Документ передбачає резервне живлення критичної інфраструктури, закупівлю обладнання та координацію з місцевими адміністраціями.", "https://www.pravda.com.ua/news/fallback-1/", "2026-05-16"],
        ["pravda", "Українська правда", "Парламентський комітет підтримав оновлення правил прозорості бюджету", "Депутати пропонують розширити відкриті набори даних про видатки громад і посилити контроль за публічними закупівлями.", "https://www.pravda.com.ua/news/fallback-2/", "2026-05-16"],
        ["pravda", "Українська правда", "Сили оборони повідомили про нову атаку безпілотників у прикордонних областях", "У кількох громадах зафіксовано пошкодження інфраструктури, аварійні служби працюють на місцях.", "https://www.pravda.com.ua/news/fallback-3/", "2026-05-16"],
        ["pravda", "Українська правда", "Дипломати обговорили гарантії безпеки та військову допомогу Україні", "Перемовини стосувалися довгострокової підтримки, виробництва озброєння та координації санкційної політики.", "https://www.pravda.com.ua/news/fallback-4/", "2026-05-16"],
        ["pravda", "Українська правда", "Антикорупційні органи заявили про викриття схеми у державній компанії", "Слідство описує ризики для бюджету, затримання фігурантів і вилучення фінансової документації.", "https://www.pravda.com.ua/news/fallback-5/", "2026-05-16"],
        ["pravda", "Українська правда", "Президент провів нараду щодо відновлення пошкоджених регіонів", "Учасники погодили пріоритети будівництва житла, ремонту мереж і підтримки місцевого бізнесу.", "https://www.pravda.com.ua/news/fallback-6/", "2026-05-16"],
        ["ukrinform", "Укрінформ", "У громадах відкрили центри психологічної підтримки для родин військових", "Фахівці працюють із дітьми та дорослими, проводять групові консультації й перенаправляють людей до медичних сервісів.", "https://www.ukrinform.ua/fallback-1/", "2026-05-16"],
        ["ukrinform", "Укрінформ", "Школи кількох областей отримали обладнання для змішаного навчання", "Комплекти містять ноутбуки, мережеві пристрої та матеріали для безпечної організації занять.", "https://www.ukrinform.ua/fallback-2/", "2026-05-16"],
        ["ukrinform", "Укрінформ", "Лікарні повідомили про зростання кількості звернень через сезонні інфекції", "Медики радять вакцинацію, своєчасну діагностику та уважність до симптомів у дітей і людей старшого віку.", "https://www.ukrinform.ua/fallback-3/", "2026-05-16"],
        ["ukrinform", "Укрінформ", "Волонтери відновили інклюзивний простір у прифронтовому місті", "Проєкт поєднує культурні події, консультації соціальних працівників і заняття для молоді.", "https://www.ukrinform.ua/fallback-4/", "2026-05-16"],
        ["ukrinform", "Укрінформ", "Унаслідок нічного обстрілу пошкоджено житлові будинки та школу", "Місцева влада повідомила про поранених, тимчасове розселення мешканців і роботу комунальних служб.", "https://www.ukrinform.ua/fallback-5/", "2026-05-16"],
        ["ukrinform", "Укрінформ", "Музей презентував програму збереження усної історії переселенців", "Команда записує свідчення, оцифровує архіви та готує відкриту освітню платформу.", "https://www.ukrinform.ua/fallback-6/", "2026-05-16"],
        ["bbc", "BBC News Україна", "Українські ІТ-компанії розширюють використання штучного інтелекту в сервісах", "Експерти описують попит на автоматизацію, аналіз природної мови та кіберзахист корпоративних даних.", "https://www.bbc.com/ukrainian/fallback-1", "2026-05-16"],
        ["bbc", "BBC News Україна", "Економісти пояснили причини коливання валютного курсу та цін", "Аналітики пов'язують зміни з експортом, енергетичними витратами, очікуваннями бізнесу та рішеннями регулятора.", "https://www.bbc.com/ukrainian/fallback-2", "2026-05-16"],
        ["bbc", "BBC News Україна", "Культурні інституції готують спільну виставку про життя під час війни", "Куратори поєднають фотографії, щоденники, аудіозаписи та цифрові матеріали з різних регіонів.", "https://www.bbc.com/ukrainian/fallback-3", "2026-05-16"],
        ["bbc", "BBC News Україна", "Дослідники попередили про нову хвилю фішингових атак на користувачів", "Кіберфахівці радять перевіряти адреси сайтів, оновлювати паролі та використовувати багатофакторну автентифікацію.", "https://www.bbc.com/ukrainian/fallback-4", "2026-05-16"],
        ["bbc", "BBC News Україна", "Міжнародні партнери оголосили про додаткову гуманітарну допомогу", "Пакет передбачає підтримку лікарень, шкіл, енергетичних об'єктів і громадських організацій.", "https://www.bbc.com/ukrainian/fallback-5", "2026-05-16"],
        ["bbc", "BBC News Україна", "Аналітики оцінили ризики для світової продовольчої безпеки", "У звіті йдеться про логістику експорту, погоду, ціни на пальне та наслідки атак на портову інфраструктуру.", "https://www.bbc.com/ukrainian/fallback-6", "2026-05-16"],
    ]
    with FALLBACK_PATH.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["source", "source_name", "title", "summary", "url", "published"])
        writer.writerows(rows)


def save_news_outputs(items: list[NewsItem]) -> None:
    with (RAW_DIR / "news_collected.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["source", "source_name", "title", "summary", "url", "published", "mode"])
        for item in items:
            writer.writerow([item.source, item.source_name, item.title, item.summary, item.url, item.published, item.mode])

    grouped: dict[str, list[NewsItem]] = defaultdict(list)
    for item in items:
        grouped[item.source].append(item)
    for source_key, source_items in grouped.items():
        lines = []
        for index, item in enumerate(source_items, 1):
            lines.append(f"{index}. {item.title}\n{item.summary}\nURL: {item.url}\n")
        (RAW_DIR / f"{source_key}_news_feed.txt").write_text("\n".join(lines), encoding="utf-8")


def save_csv(path: Path, header: list[str], rows: list[list[object]]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)


def build_vectorizer(items: list[NewsItem]) -> tuple[TfidfVectorizer, object]:
    vectorizer = TfidfVectorizer(
        tokenizer=tokenize,
        token_pattern=None,
        ngram_range=(1, 2),
        min_df=1,
        max_df=0.95,
        sublinear_tf=True,
    )
    matrix = vectorizer.fit_transform([item.text for item in items])
    return vectorizer, matrix


def top_terms_by_source(items: list[NewsItem], vectorizer: TfidfVectorizer, matrix) -> list[list[object]]:
    terms = vectorizer.get_feature_names_out()
    rows: list[list[object]] = []
    for source_key in sorted(NEWS_SOURCES):
        indexes = [index for index, item in enumerate(items) if item.source == source_key]
        if not indexes:
            continue
        source_scores = np.asarray(matrix[indexes].mean(axis=0)).ravel()
        other_indexes = [index for index in range(len(items)) if index not in indexes]
        other_scores = np.asarray(matrix[other_indexes].mean(axis=0)).ravel() if other_indexes else np.zeros_like(source_scores)
        contrast = source_scores - other_scores
        for term_index in contrast.argsort()[::-1][:12]:
            rows.append([source_key, NEWS_SOURCES[source_key]["name"], terms[term_index], round(float(contrast[term_index]), 5)])
    return rows


def source_neural_analysis(items: list[NewsItem]) -> dict[str, object]:
    texts = [item.text for item in items]
    labels = [item.source for item in items]
    min_class_size = min(Counter(labels).values())
    test_size = 0.33 if min_class_size >= 3 else 0.25
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts,
        labels,
        test_size=test_size,
        stratify=labels if min_class_size >= 2 else None,
        random_state=42,
    )
    model = make_mlp_pipeline(hidden_layer_sizes=(48, 24))
    model.fit(train_texts, train_labels)
    predictions = model.predict(test_texts)
    labels_order = sorted(set(labels))
    matrix = confusion_matrix(test_labels, predictions, labels=labels_order)
    report = classification_report(test_labels, predictions, labels=labels_order, zero_division=0, output_dict=True)
    return {
        "model": "TF-IDF + MLPClassifier",
        "hidden_layers": [48, 24],
        "accuracy": round(float(accuracy_score(test_labels, predictions)), 4),
        "accuracy_percent": round(float(accuracy_score(test_labels, predictions)) * 100, 2),
        "labels": labels_order,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "predictions": [
            {"text": text, "expected": expected, "predicted": predicted}
            for text, expected, predicted in zip(test_texts, test_labels, predictions)
        ],
    }


def make_mlp_pipeline(hidden_layer_sizes: tuple[int, ...]):
    from sklearn.pipeline import make_pipeline

    return make_pipeline(
        TfidfVectorizer(
            tokenizer=tokenize,
            token_pattern=None,
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        ),
        MLPClassifier(
            hidden_layer_sizes=hidden_layer_sizes,
            activation="relu",
            solver="adam",
            alpha=0.001,
            learning_rate_init=0.002,
            max_iter=900,
            random_state=42,
            early_stopping=False,
            n_iter_no_change=25,
        ),
    )


def weak_sentiment_label(text: str) -> str:
    normalized = normalize_text(text)
    positive = sum(1 for marker in POSITIVE_MARKERS if marker in normalized)
    negative = sum(1 for marker in NEGATIVE_MARKERS if marker in normalized)
    if negative > positive:
        return "negative"
    if positive > negative:
        return "positive"
    return "neutral"


def sentiment_neural_analysis(items: list[NewsItem]) -> dict[str, object]:
    news_texts = [item.text for item in items]
    news_seed_labels = [weak_sentiment_label(item.text) for item in items]
    seed_texts = [text for text, _label in SENTIMENT_SEED_CORPUS]
    seed_labels = [label for _text, label in SENTIMENT_SEED_CORPUS]
    training_texts = seed_texts + news_texts
    training_labels = seed_labels + news_seed_labels

    train_texts, test_texts, train_labels, test_labels = train_test_split(
        training_texts,
        training_labels,
        test_size=0.30,
        stratify=training_labels,
        random_state=42,
    )
    model = make_mlp_pipeline(hidden_layer_sizes=(36, 18))
    model.fit(train_texts, train_labels)
    test_predictions = list(model.predict(test_texts))
    news_predictions = list(model.predict(news_texts))
    counts = Counter(news_predictions)
    labels_order = sorted(set(training_labels))
    matrix = confusion_matrix(test_labels, test_predictions, labels=labels_order)
    accuracy = float(accuracy_score(test_labels, test_predictions))
    report = classification_report(test_labels, test_predictions, labels=labels_order, zero_division=0, output_dict=True)
    mode = "seed sentiment corpus + neural classifier"

    item_rows = [
        [index, item.source, item.source_name, item.title, news_seed_labels[index - 1], news_predictions[index - 1]]
        for index, item in enumerate(items, 1)
    ]
    return {
        "model": "TF-IDF + MLPClassifier",
        "mode": mode,
        "hidden_layers": [36, 18],
        "seed_examples": len(SENTIMENT_SEED_CORPUS),
        "accuracy": round(accuracy, 4),
        "accuracy_percent": round(accuracy * 100, 2),
        "distribution": dict(sorted(counts.items())),
        "labels": labels_order,
        "confusion_matrix": matrix.tolist(),
        "classification_report": report,
        "items": item_rows,
    }


def save_bar_svg(path: Path, title: str, rows: list[tuple[str, float | int]], color: str) -> None:
    width = 980
    row_height = 34
    left = 300
    top = 68
    max_bar = 570
    height = top + row_height * len(rows) + 44
    max_value = max((float(value) for _, value in rows), default=1.0)
    bars = []
    for index, (label, value) in enumerate(rows):
        y = top + index * row_height
        bar_width = int((float(value) / max_value) * max_bar) if max_value else 0
        bars.append(
            f'<text x="{left - 14}" y="{y + 18}" text-anchor="end" class="label">{html.escape(str(label))}</text>'
            f'<rect x="{left}" y="{y}" width="{bar_width}" height="20" rx="3" fill="{color}"/>'
            f'<text x="{left + bar_width + 8}" y="{y + 15}" class="value">{value}</text>'
        )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 700 23px Arial, sans-serif; fill: #111827; }}
    .label {{ font: 14px Arial, sans-serif; fill: #374151; }}
    .value {{ font: 13px Arial, sans-serif; fill: #4b5563; }}
    .axis {{ stroke: #d1d5db; stroke-width: 1; }}
  </style>
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="36" y="38" class="title">{html.escape(title)}</text>
  <line x1="{left}" y1="{top - 12}" x2="{left}" y2="{height - 30}" class="axis"/>
  {chr(10).join(bars)}
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def save_confusion_svg(path: Path, title: str, labels: list[str], matrix: list[list[int]]) -> None:
    cell = 78
    left = 180
    top = 86
    width = left + cell * len(labels) + 60
    height = top + cell * len(labels) + 80
    max_value = max((value for row in matrix for value in row), default=1)
    cells = []
    for row_index, row in enumerate(matrix):
        y = top + row_index * cell
        cells.append(f'<text x="{left - 14}" y="{y + 45}" text-anchor="end" class="label">{html.escape(labels[row_index])}</text>')
        for col_index, value in enumerate(row):
            x = left + col_index * cell
            intensity = 0.15 + 0.75 * (value / max_value if max_value else 0)
            color = f"rgba(37, 99, 235, {intensity:.2f})"
            cells.append(f'<rect x="{x}" y="{y}" width="{cell - 4}" height="{cell - 4}" rx="4" fill="{color}"/>')
            cells.append(f'<text x="{x + cell / 2}" y="{y + 43}" text-anchor="middle" class="number">{value}</text>')
    headers = [
        f'<text x="{left + index * cell + cell / 2}" y="{top - 18}" text-anchor="middle" class="label">{html.escape(label)}</text>'
        for index, label in enumerate(labels)
    ]
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
  <style>
    .title {{ font: 700 23px Arial, sans-serif; fill: #111827; }}
    .label {{ font: 13px Arial, sans-serif; fill: #374151; }}
    .number {{ font: 700 18px Arial, sans-serif; fill: #111827; }}
  </style>
  <rect width="100%" height="100%" fill="#ffffff"/>
  <text x="36" y="38" class="title">{html.escape(title)}</text>
  {chr(10).join(headers)}
  {chr(10).join(cells)}
</svg>
"""
    path.write_text(svg, encoding="utf-8")


def lexical_summary(items: list[NewsItem]) -> list[list[object]]:
    rows: list[list[object]] = []
    for source_key, source in NEWS_SOURCES.items():
        source_items = [item for item in items if item.source == source_key]
        tokens = [token for item in source_items for token in tokenize(item.text)]
        rows.append([
            source_key,
            source["name"],
            len(source_items),
            len(tokens),
            len(set(tokens)),
            round(len(set(tokens)) / len(tokens), 4) if tokens else 0,
            round(statistics.mean(len(token) for token in tokens), 2) if tokens else 0,
        ])
    return rows


def top_bigrams(items: list[NewsItem], limit: int = 20) -> list[list[object]]:
    counts: Counter[str] = Counter()
    for item in items:
        tokens = tokenize(item.text)
        counts.update(f"{left} {right}" for left, right in zip(tokens, tokens[1:]))
    return [[bigram, count] for bigram, count in counts.most_common(limit)]


def generate_report(
    items: list[NewsItem],
    source_mode: str,
    elapsed_seconds: float,
    source_terms: list[list[object]],
    lexical_rows: list[list[object]],
    bigram_rows: list[list[object]],
    source_nn: dict[str, object],
    sentiment_nn: dict[str, object],
) -> None:
    source_counts = count_by_source(items)
    source_counts_md = "\n".join(
        f"| {NEWS_SOURCES[source]['name']} | {source_counts.get(source, 0)} |"
        for source in sorted(NEWS_SOURCES)
    )
    lexical_md = "\n".join(
        f"| {row[1]} | {row[2]} | {row[3]} | {row[4]} | {row[5]} | {row[6]} |"
        for row in lexical_rows
    )
    balanced_terms = []
    for source_key in sorted(NEWS_SOURCES):
        balanced_terms.extend([row for row in source_terms if row[0] == source_key][:8])
    terms_md = "\n".join(
        f"| {row[1]} | {row[2]} | {row[3]:.5f} |"
        for row in balanced_terms
    )
    bigrams_md = "\n".join(f"| {row[0]} | {row[1]} |" for row in bigram_rows[:12])
    sentiment_dist_md = "\n".join(
        f"| {label} | {count} |"
        for label, count in sentiment_nn["distribution"].items()
    )
    source_labels = ", ".join(source_nn["labels"])
    sentiment_labels = ", ".join(sentiment_nn["labels"])

    report = f"""# Лабораторна робота 6. Нейромережевий аналіз стрічок новин

## Мета роботи

Метою роботи є побудова програмного пайплайна для збирання стрічок новин із трьох веб-джерел, збереження отриманих матеріалів у файлах, порівняльного аналізу змісту та визначення тональності текстів із використанням штучних нейронних мереж.

## Вхідні дані

- Варіант: `1,7`.
- Джерела: `Українська правда`, `Укрінформ`, `BBC News Україна`.
- Режим поточного запуску: `{source_mode}`.
- Кількість документів: {len(items)}.
- Час виконання пайплайна: {elapsed_seconds:.2f} с.

| Джерело | Кількість новин |
|---|---:|
{source_counts_md}

Зібрані стрічки збережено у `data/raw/pravda_news_feed.txt`, `data/raw/ukrinform_news_feed.txt`, `data/raw/bbc_news_feed.txt`; загальна таблиця корпусу збережена у `data/raw/news_collected.csv`.

## Попередня обробка

Для кожної новини об'єднано заголовок і короткий опис, виконано HTML-очищення, нормалізацію регістру, токенізацію регулярним виразом і вилучення українських стоп-слів. Ознаки подано через `TF-IDF` з уніграмами та біграмами.

| Джерело | Документів | Токенів | Унікальних токенів | TTR | Середня довжина слова |
|---|---:|---:|---:|---:|---:|
{lexical_md}

## Порівняльний аналіз змісту

Порівняльний аналіз виконано двома способами: через контрастні `TF-IDF`-ознаки для кожного джерела та через нейромережеву класифікацію джерела новини. Нейромережевий класифікатор має архітектуру `{source_nn["hidden_layers"]}` і навчається на TF-IDF-представленні текстів.

| Джерело | Контрастний термін | Вага |
|---|---|---:|
{terms_md}

Найчастотніші біграми корпусу:

| Біграма | Частота |
|---|---:|
{bigrams_md}

Результати нейромережевого аналізу джерел:

- Модель: `{source_nn["model"]}`.
- Класи: `{source_labels}`.
- Accuracy на відкладеній вибірці: {source_nn["accuracy_percent"]}%.
- Матриця помилок збережена у `reports/figures/source_confusion_matrix.svg`.

## Аналіз тональності

Для тональності використано невеликий seed-корпус українських новинних формулювань із класами `positive`, `negative` і `neutral`. Для поточних новин додатково сформовано початкові мітки за лексичними маркерами, після чого навчено окремий нейромережевий класифікатор `TF-IDF + MLPClassifier`. Такий підхід дає відтворюваний корпус міток і дозволяє застосувати єдину модель до всіх трьох джерел.

| Тональність | Кількість |
|---|---:|
{sentiment_dist_md}

Результати нейромережевого аналізу тональності:

- Модель: `{sentiment_nn["model"]}`.
- Режим: `{sentiment_nn["mode"]}`.
- Seed-прикладів: {sentiment_nn["seed_examples"]}.
- Класи: `{sentiment_labels}`.
- Accuracy на відкладеній вибірці: {sentiment_nn["accuracy_percent"]}%.
- Матриця помилок збережена у `reports/figures/sentiment_confusion_matrix.svg`.

## Збережені результати

- `data/raw/news_collected.csv` - повна таблиця зібраних новин.
- `data/raw/*_news_feed.txt` - окремі файли стрічок для кожного джерела.
- `data/processed/normalized_documents.csv` - нормалізовані тексти.
- `reports/metrics/source_top_terms.csv` - контрастні терміни джерел.
- `reports/metrics/source_neural_analysis.json` - метрики нейромережевого порівняння джерел.
- `reports/metrics/sentiment_neural_analysis.json` - метрики нейромережевого аналізу тональності.
- `reports/metrics/sentiment_items.csv` - тональність кожної новини.
- `reports/figures/*.svg` - графічні підсумки.
- `NLP-Lab6.pdf` - PDF-версія підсумкового звіту.

## Висновок

Побудований pipeline поєднує веб-збирання новин, відтворюване локальне збереження корпусу та два нейромережеві етапи аналізу. Порівняння джерел показує, які терміни найсильніше відрізняють редакційні стрічки, а модель тональності узагальнює лексичні маркери у класи `positive`, `negative` і `neutral`.
"""
    (REPORTS_DIR / "REPORT.md").write_text(report, encoding="utf-8")


def generate_pdf_report(markdown_path: Path, pdf_path: Path) -> None:
    import textwrap
    from matplotlib.backends.backend_pdf import PdfPages
    import matplotlib.pyplot as plt

    text = markdown_path.read_text(encoding="utf-8")
    lines: list[str] = []
    for raw_line in text.splitlines():
        if raw_line.startswith("|"):
            lines.extend(textwrap.wrap(raw_line, width=104, replace_whitespace=False) or [""])
        elif raw_line.startswith("# "):
            lines.append(raw_line.replace("# ", "").upper())
        elif raw_line.startswith("## "):
            lines.append("")
            lines.append(raw_line.replace("## ", ""))
        else:
            lines.extend(textwrap.wrap(raw_line, width=104) or [""])

    lines_per_page = 44
    with PdfPages(pdf_path) as pdf:
        for start in range(0, len(lines), lines_per_page):
            page_lines = lines[start:start + lines_per_page]
            fig = plt.figure(figsize=(8.27, 11.69))
            fig.text(
                0.06,
                0.96,
                "\n".join(page_lines),
                va="top",
                ha="left",
                family="DejaVu Sans",
                fontsize=8.2,
            )
            plt.axis("off")
            pdf.savefig(fig, bbox_inches="tight")
            plt.close(fig)


def run_pipeline(limit_per_source: int) -> None:
    started = time.perf_counter()
    ensure_directories()
    write_fallback_news()

    items, source_mode = scrape_sources(limit_per_source)
    save_news_outputs(items)

    normalized_rows = [
        [index, item.source, item.source_name, item.title, normalize_text(item.text), item.url]
        for index, item in enumerate(items, 1)
    ]
    save_csv(
        PROCESSED_DIR / "normalized_documents.csv",
        ["id", "source", "source_name", "title", "normalized_text", "url"],
        normalized_rows,
    )

    vectorizer, matrix = build_vectorizer(items)
    source_terms = top_terms_by_source(items, vectorizer, matrix)
    lexical_rows = lexical_summary(items)
    bigram_rows = top_bigrams(items)
    source_nn = source_neural_analysis(items)
    sentiment_nn = sentiment_neural_analysis(items)

    save_csv(METRICS_DIR / "source_lexical_summary.csv", ["source", "source_name", "documents", "tokens", "unique_tokens", "ttr", "avg_word_length"], lexical_rows)
    save_csv(METRICS_DIR / "source_top_terms.csv", ["source", "source_name", "term", "contrast_weight"], source_terms)
    save_csv(METRICS_DIR / "bigrams.csv", ["bigram", "count"], bigram_rows)
    save_csv(METRICS_DIR / "sentiment_items.csv", ["id", "source", "source_name", "title", "seed_label", "neural_sentiment"], sentiment_nn["items"])

    (METRICS_DIR / "source_neural_analysis.json").write_text(json.dumps(source_nn, ensure_ascii=False, indent=2), encoding="utf-8")
    (METRICS_DIR / "sentiment_neural_analysis.json").write_text(json.dumps(sentiment_nn, ensure_ascii=False, indent=2), encoding="utf-8")

    source_count_rows = [(NEWS_SOURCES[source]["name"], count_by_source(items).get(source, 0)) for source in sorted(NEWS_SOURCES)]
    save_bar_svg(FIGURES_DIR / "source_distribution.svg", "News count by source", source_count_rows, "#2563eb")
    save_bar_svg(FIGURES_DIR / "sentiment_distribution.svg", "Sentiment distribution", list(sentiment_nn["distribution"].items()), "#0f766e")
    save_bar_svg(FIGURES_DIR / "top_bigrams.svg", "Top bigrams", [(row[0], row[1]) for row in bigram_rows[:15]], "#7c3aed")
    save_confusion_svg(FIGURES_DIR / "source_confusion_matrix.svg", "Source neural classifier", source_nn["labels"], source_nn["confusion_matrix"])
    save_confusion_svg(FIGURES_DIR / "sentiment_confusion_matrix.svg", "Sentiment neural classifier", sentiment_nn["labels"], sentiment_nn["confusion_matrix"])

    elapsed_seconds = time.perf_counter() - started
    generate_report(items, source_mode, elapsed_seconds, source_terms, lexical_rows, bigram_rows, source_nn, sentiment_nn)
    generate_pdf_report(REPORTS_DIR / "REPORT.md", PROJECT_ROOT / "NLP-Lab6.pdf")
    print(f"Done. Source mode: {source_mode}")
    print(f"Documents: {len(items)}")
    print(f"Report: {REPORTS_DIR / 'REPORT.md'}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Lab 6 news scraping and neural NLP analysis.")
    parser.add_argument("--limit-per-source", type=int, default=15, help="Maximum news items per web source.")
    args = parser.parse_args()
    run_pipeline(max(3, args.limit_per_source))


if __name__ == "__main__":
    main()
