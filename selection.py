"""Оценка предложений и сравнение разных записей цены в пределах чата."""
import re

EXCLUDED = re.compile(
    r"(?:доплат\w*|скидк\w*|покупал[аи]?|продан[ао]?|стоил[ао]?|брал[аи]?|пробег|дорого|"
    r"предлагали|предложили|берут|кредит|доставк[ауи]|авито оценка|сказали|одобрили?)(?: за| в| по| на| \+ -)?$"
)
REJECTION = re.compile(
    r"(?:это |мне |очень |слишком |уже )*(?:дорого|не готов|не интересно|не потяну|"
    r"не заберу|не возьму|наш[её]л уже|продавал|на аукцион|лет\b|(?:на )?доставк\w*)"
)
MEASURE = re.compile(r"(?:кг|км|шт|см|мм|м²|кв|гб|gb|час\w*|утра|вечера|год\w*)\b")
OFFER_LEFT = re.compile(
    r"(?:бюджет|рас+читыва\w*|в пределах|на руках|цену вижу|вижу цену|по цене планирую|"
    r"могу предложить|договорились на|готов\w* отдать|отдам|возьму|заберу|куплю|примете|"
    r"хотел бы|я бы хотел|выкупите|по низу рынка|крайняя цена|потолок)"
    r"(?: (?:до|у меня|в|на|около|примерно|за|в районе|тысячи на))?[: +\-]*$"
)
OFFER_RIGHT = re.compile(
    r"(?:я |сегодня |завтра |сразу |готов\w* |можете |сможете |и )*"
    r"(?:заберу|отдадите|продадите|куплю|возьму|договорим|устроит|рассмотр|по рукам|"
    r"даю\b|предложу|взять|забрать|это максимум|край\b|потолок|больше нет|это норма)"
)


SERVICE_REQUEST = re.compile(
    r"(?:хотелось бы|уложиться|готов\w*|сможете|возможность|собрать|бюджет|договорим)"
    r".{0,55}(?:за|более|на сумму)[ +\-]*$"
)
SERVICE_ACTION = re.compile(
    r"сдела|интерес|срок|устро|договор|готов|пожалуйста|поед|повез|норм|соглас|оплат|запла|сегодня|завтра|сутки"
)


def adjust_score(row):
    """Поддерживаем явное предложение и снижаем вес отвергнутой или посторонней цены."""
    left = row.left.lower().rstrip(" :,.!?")
    right = row.right.lower().lstrip(" :,.!?")
    if EXCLUDED.search(left) or REJECTION.match(right) or MEASURE.match(right):
        return 0.15 * row.prob
    if re.search(r"не\s+(?:смогу|могу|готов\w*)\s+(?:взять|купить|забрать)\s+за$", left):
        return 0.15 * row.prob
    if not row.digits or row.value == 0:
        return row.prob
    if re.search(r"\d+:\d+\s+до$", left):
        return 0.15 * row.prob

    # Явную цену всё равно сравниваем с другими предложениями в том же чате.
    boosted = 0.6 + 0.38 * row.prob
    if OFFER_RIGHT.match(right) or OFFER_LEFT.search(left):
        return boosted
    if re.match(r"(?:мне |я )?думал[аи]? (?:взять|купить)", right):
        return boosted
    if row.vertical != "Services":
        return row.prob
    if re.search(r"с \d+[:.]\d+ до$|кто согласится за$|входит в \w+ за$", left):
        return 0.15 * row.prob
    if SERVICE_REQUEST.search(left):
        return boosted
    if re.search(r"\bза$", left) and SERVICE_ACTION.search(right[:30]):
        return boosted
    asked_budget = re.search("бюджет|ваша цена|сколько хотите|какую сумму|рассчитываете", row.prev.lower())
    if asked_budget and (row.has_unit or row.alone):
        return boosted
    if row.value >= 100 and re.match(r"(?:за|на|ха) (сутки|час|день|месяц)\b", right):
        return boosted
    return row.prob


def predict(chats, scored, threshold):
    """Оставляем сопоставимые по уверенности предложения и выбираем максимальное."""
    offers = scored[scored.prob >= threshold]
    best_score = offers.groupby("chat_id").prob.transform("max")
    offers = offers[offers.prob >= best_score - 0.22].copy()

    # «750 000» и «800» в одном торге могут означать 750 и 800 тысяч.
    # В услугах часто обсуждают отдельные расценки и общую смету.
    peak = offers.groupby("chat_id").value.transform("max")
    abbreviated = ~offers.has_unit & offers.vertical.ne("Services")
    for factor in (1000, 1_000_000):
        implied = offers.value * factor
        same_scale = abbreviated & implied.between(peak * 0.6, peak * 1.5)
        offers.loc[same_scale, "value"] = implied[same_scale]

    offers = offers.sort_values(["value", "prob"], ascending=False)
    best = offers.drop_duplicates("chat_id").set_index("chat_id").price
    return best.reindex(chats.index, fill_value="NONE").rename("target_price")
