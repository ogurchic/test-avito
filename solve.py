"""Извлечение цен покупателя. Для запуска и выбора путей см. README.md."""
import argparse
import json
import re
from importlib.util import find_spec
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from threadpoolctl import threadpool_limits

if __package__:
    from .selection import adjust_score, predict
else:
    from selection import adjust_score, predict

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
if not DATA_DIR.exists() and (ROOT / "начальные данные").is_dir():
    DATA_DIR = ROOT / "начальные данные"
MASK = re.compile(r"<[^<>]+>|\\u[0-9a-fA-F]{4}")
DIGITS = r"\d+(?:[.,’']\d+|[ \xa0\u202f]+\d{3}(?!\d))*"
# В переписке встречаются «тисич», «тысч», «тысячь», «тиш» и смешение кириллицы с латиницей.
THOUSANDS = r"т[ыи]с(?:[яие]ч[ьаеиу]?|ч)?|т[ыи][щш][аиу]?|тсч|тыч|тыр"
MILLION_WORD = r"(?:милл?ион|мильон|милиён)(?:ов|а)?"
SCALE = rf"[кk]{{1,2}}|{THOUSANDS}|[тt]|{MILLION_WORD}|млн|мил|мл|лям(?:а|ов)?|м"
RUB = r"руб(?:лей|ля|ли|ль)?|р|₽|доллар(?:ов|а)?|\$|евро"
WORDS = {
    1: "один одну", 1.5: "полтора", 2: "два две", 3: "три", 4: "четыре", 5: "пять", 6: "шесть",
    7: "семь", 8: "восемь", 9: "девять", 10: "десять десятку",
    11: "одиннадцать", 12: "двенадцать", 13: "тринадцать", 14: "четырнадцать",
    15: "пятнадцать", 16: "шестнадцать", 17: "семнадцать", 18: "восемнадцать", 19: "девятнадцать",
    20: "двадцать",
    30: "тридцать", 40: "сорок", 50: "пятьдесят полтинник", 60: "шестьдесят",
    70: "семьдесят", 80: "восемьдесят", 90: "девяносто", 100: "сто сотку",
    200: "двести", 300: "триста трехсот трёхсот", 400: "четыреста", 500: "пятьсот",
    600: "шестьсот", 700: "семьсот", 800: "восемьсот", 900: "девятьсот",
    1000: "тысяча тысячу тысячи тысяч тыщу тыс",
    1_000_000: "миллион миллиона миллионов лям милион мильон",
}
VALUES = {word: n for n, names in WORDS.items() for word in names.split()}
WORD = rf"\b(?:{'|'.join(VALUES)}|сотен|сотни)\b"
MILLIONS = r"(?:\d+ *(?:млн|мил|м)|миллион|лям) +\d{1,3}(?!\d)"
BUDGET = re.compile(r"бюдж|улож|рассчит|предел|потолок|цену|на рук|хотел|налич|готов|предл", re.I)
PRICE = re.compile(
    rf"(?:{MILLIONS}|тысяч +{DIGITS}|{DIGITS}|{WORD}(?: +{WORD})*)"
    rf"(?:\s*(?:т\. *р\.|(?:{SCALE})(?:\.? *(?:{RUB}))?|{RUB})(?![а-яa-zё]))?", re.I
)


def amount(price):
    """Числовое значение нужно только для сравнения. В CSV идёт исходный текст."""
    if match := re.match(MILLIONS, price, re.I):
        parts = re.findall(r"\d+", match[0])
        return (int(parts[0]) if len(parts) == 2 else 1) * 1_000_000 + int(parts[-1]) * 1000
    if match := re.match(r"тысяч +(\d+)", price, re.I):
        return int(match[1]) * 1000
    if price[0].isdigit():
        number = re.match(DIGITS, price)[0]
        text = re.sub(r"[^\d.,]", "", number).replace(",", ".")
        if text.count(".") > 1 or re.fullmatch(r"\d+\.\d{3}", text):
            text = text.replace(".", "")
        value = float(text)
        unit = price[len(number):].strip().lower()
        # «кк» означает миллион, «к» — тысячу. Проверяем двойное сокращение первым.
        if unit.startswith(("м", "лям")) or re.match(r"[кk]{2}", unit):
            return value * 1_000_000
        return value * 1000 if unit.startswith(("т", "к", "k", "t")) else value

    # Для записи прописью складываем группы между словами «миллион» и «тысяч».
    total = value = 0
    for word in price.lower().split():
        n = VALUES.get(word, 0)
        if word in ("сотен", "сотни"):
            value *= 100
        elif n >= 1000:
            total += (value or 1) * n
            value = 0
        else:
            value += n
    return total + value


def read(part, data_dir=DATA_DIR):
    for name in (f"{part}.csv", f"{part} (1).csv"):
        file = data_dir / name
        if file.is_file():
            return pd.read_csv(file, dtype=str, keep_default_na=False).set_index("chat_id")
    raise FileNotFoundError(f"В папке {data_dir} нет {part}.csv или {part} (1).csv")


def describe(text, match, vertical):
    """Заменяем сумму на #, чтобы модель видела слова слева и справа от неё."""
    price = match[0]
    left, right = text[:match.start()], text[match.end():]
    number = re.sub(r"\D", "", price)
    before, after = left.split(), right.split()
    return dict(
        price=price, value=amount(price),
        context=re.sub(r"\d+", "0", f"^{left[-25:]}#{right[:25]}$"),
        before=before[-1].lower()[:5] if before else "^",
        after=after[0].lower()[:5] if after else "$",
        budget=bool(BUDGET.search(left[-25:])),
        length=min(len(text) // 12, 6), alone=not (left + right).strip(" .?!"),
        unit=re.sub(r"[\d.,\s]+", "", price.lower()),
        has_unit=bool(re.search(r"[а-я₽$]", price.lower())),
        shape=re.sub(r"\d", "9", price.lower()), round_price=number.endswith("0"),
        digits=len(number), vertical_digits=vertical + str(len(number)),
    )


def candidates(chats):
    """Одна строка на возможную цену покупателя. Продавец даёт только контекст."""
    rows = []
    for chat in chats.itertuples():
        messages = json.loads(chat.payload)
        texts = [MASK.sub("~", m["text"]) for m in messages]
        for j, text in enumerate(texts):
            if messages[j]["side"]:
                continue
            prev = next((texts[k][-70:] for k in range(j - 1, -1, -1) if messages[k]["side"]), "")
            reply = next((texts[k][:70] for k in range(j + 1, len(texts)) if messages[k]["side"]), "")
            before = texts[j - 1][-60:] if j and not messages[j - 1]["side"] else ""
            after = texts[j + 1][:60] if j + 1 < len(texts) and not messages[j + 1]["side"] else ""
            for match in PRICE.finditer(text):
                left = text[:match.start()][-80:]
                right = text[match.end():][:80]
                rows.append(dict(
                    chat_id=chat.Index, vertical=chat.vertical, first=j == 0,
                    left=left, right=right, focus=f"{left} [MASK] {match[0]} [MASK] {right}",
                    neighbors=f"{before} ... {after}",
                    prev=prev, reply=reply, repeated=match[0] in prev,
                    label=match[0] == getattr(chat, "target", None),
                    **describe(text, match, chat.vertical),
                ))
    df = pd.DataFrame(rows)
    groups = df.groupby("chat_id").value
    df["largest"] = df.value == groups.transform("max")
    df["count"] = groups.transform("size").clip(upper=4)
    return df


def score_candidates(train, sample):
    # Первые пять букв объединяют близкие словоформы. Символьные фрагменты учитывают опечатки.
    prefix = r"\b[а-яё]{2,5}"
    categories = [
        "vertical", "repeated", "unit", "vertical_digits", "budget", "before", "after", "length",
        "has_unit", "shape", "digits", "round_price", "first", "alone", "largest", "count",
    ]
    features = ColumnTransformer([
        ("text", TfidfVectorizer(analyzer="char", ngram_range=(2, 5), min_df=3), "context"),
        ("words", CountVectorizer(token_pattern=prefix, min_df=4, binary=True), "context"),
        ("prev", TfidfVectorizer(token_pattern=prefix, min_df=4), "prev"),
        ("reply", TfidfVectorizer(token_pattern=prefix, min_df=4), "reply"),
        ("meta", OneHotEncoder(handle_unknown="ignore"), categories),
    ], transformer_weights={"text": 2})
    model = make_pipeline(features, LogisticRegression(max_iter=160))
    with threadpool_limits(limits=1, user_api="blas"):
        model.fit(train, train.label)
    return sample.assign(prob=model.predict_proba(sample)[:, 1])


def score_offers(train, sample, fast):
    """Объединяем оценки по фрагментам слов и по контексту диалога."""
    scored = score_candidates(train, sample)
    if not fast:
        if __package__:
            from .neural import neural_scores
        else:
            from neural import neural_scores
        scored["prob"] = 0.2 * scored.prob + 0.8 * neural_scores(train, sample)
    scored["prob"] = [adjust_score(row) for row in scored.itertuples()]
    return scored


def evaluate(chats, predicted):
    actual = chats.target
    correct = (predicted == actual) & (actual != "NONE")
    counts = (predicted != "NONE").astype(int) + (actual != "NONE").astype(int)
    return 2 * correct.groupby(chats.vertical).sum() / counts.groupby(chats.vertical).sum()


def main():
    parser = argparse.ArgumentParser(description="Извлечение предложенной покупателем цены")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR, help="папка с train, val и test")
    parser.add_argument("--output", type=Path, help="путь для записи CSV с ответами")
    parser.add_argument("--fast", action="store_true", help="использовать только TF-IDF и правила")
    args = parser.parse_args()
    if not args.fast and (find_spec("transformers") is None or find_spec("torch") is None):
        parser.error("Установите зависимости из requirements.txt или укажите --fast.")
    train, val, test = (read(part, args.data_dir) for part in ("train", "val", "test"))
    train_rows, val_rows = candidates(train), candidates(val)
    # Обе выборки оценивает одна и та же модель, обученная только на train.
    sample = pd.concat([val_rows, candidates(test)], ignore_index=True)
    scored = score_offers(train_rows, sample, args.fast)
    val_scores, test_scores = scored.iloc[:len(val_rows)], scored.iloc[len(val_rows):]

    # Категории оцениваются независимо, поэтому порог выбираем для каждой отдельно.
    grid = [0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55]
    scores = pd.DataFrame({t: evaluate(val, predict(val, val_scores, t)) for t in grid})
    thresholds = scores.idxmax(axis=1)
    print(pd.DataFrame({"threshold": thresholds, "F1": scores.max(axis=1)}))
    print(f"Validation macro-F1: {scores.max(axis=1).mean():.4f}", flush=True)

    answer = predict(test, test_scores, test_scores.vertical.map(thresholds))
    assert answer.index.equals(test.index) and answer.index.is_unique
    assert answer.notna().all() and answer.ne("").all()
    output = args.output or ROOT / ("answer_fast.csv" if args.fast else "answer.csv")
    answer.to_csv(output, encoding="utf-8")
    print(f"{output}: {len(answer)} chats, {(answer != 'NONE').sum()} prices")


if __name__ == "__main__":
    main()
