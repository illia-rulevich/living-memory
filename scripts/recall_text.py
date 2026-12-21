#!/usr/bin/env python3
"""Text normalization, tokenization and light Russian stemming for recall.

Pure stdlib module shared by the memory ranker and the action-recall hook.
Designed for a small mixed Russian/English technical corpus:
  * keeps 2-char domain acronyms and numeric codes (ТС, БД, AN, 201),
  * keeps whole technical compounds and also splits them on punctuation/CamelCase,
  * applies Snowball-style Russian stemming (steps 1-3; Latin identifiers are not stemmed),
  * expands conversational/functional stopwords (raw + stem aware).
"""
from __future__ import annotations

import re
from functools import lru_cache

# ---------------------------------------------------------------------------
# stopwords

STOPWORDS = {
    # english functional words
    "a", "an", "the", "and", "or", "if", "of", "to", "in", "is", "it", "on",
    "at", "as", "by", "be", "do", "am", "we", "us", "me", "my", "no", "so",
    "up", "for", "with", "that", "this", "from", "have", "has", "had",
    "not", "but", "are", "was", "were", "will", "would", "could", "should",
    "you", "your", "ours", "our", "their", "his", "her", "its", "can", "may",
    "all", "any", "how", "what", "when", "where", "which", "who", "why", "into",
    "onto", "about", "there", "here", "then", "than", "them", "they", "she",
    "him", "been", "being", "does", "did", "done", "doing", "just", "like",
    "more", "most", "some", "such", "only", "also", "very", "too", "out", "off",
    "over", "under", "again", "use", "using", "used", "let", "get", "got",
    "make", "please", "thanks", "thank", "maybe", "need", "needs", "want",
    "say", "said", "something", "anything", "everything", "nothing", "still",
    "already", "really",
    # russian prepositions / pronouns / function words
    "на", "по", "из", "до", "за", "от", "у", "к", "с", "о", "об", "во", "со",
    "ко", "их", "им", "имя", "ей", "ею", "нас", "вас", "ми", "мной", "тобой",
    "ним", "ней", "них", "сам", "сама", "сами", "само", "самой", "самого",
    "свою", "своей", "своим", "своих", "свои", "своего", "своё", "своя",
    "что", "как", "для", "это", "этот", "эта", "эти", "или", "при", "про",
    "без", "над", "под", "через", "после", "перед", "между", "если", "чтобы",
    "когда", "где", "куда", "зачем", "почему", "какой", "какая", "какие",
    "каких", "такой", "такая", "такие", "также", "уже", "еще", "ещё", "буду",
    "будешь", "будет", "будут", "будем", "будете", "быть", "был", "была", "были",
    "было", "есть", "нет", "мне", "тебе", "нам", "вам", "них", "него", "нее",
    "неё", "этом", "этого", "этой", "этих", "том", "того", "той", "тех", "там",
    "тут", "сюда", "туда", "потом", "сейчас", "теперь", "надо", "нужно",
    "можно", "нельзя", "давай", "давайте", "сделай", "сделать", "делай",
    "делать", "проверь", "проверить", "посмотри", "посмотреть", "скажи",
    "расскажи", "объясни", "покажи", "напиши", "хочу", "нужен", "нужна",
    "нужно", "нужны", "мои", "мой", "моя", "мое", "моё", "его", "она", "они",
    "оно", "мы", "вы", "ты", "я", "все", "всё", "вся", "лишь", "только", "даже",
    "вот", "то", "так", "можешь", "может", "могу", "должен", "должно",
    "должна", "работать", "работает", "работают", "дальше", "спасибо",
    "привет", "пока", "пример", "нибудь", "моего", "моей", "моих", "твоего",
    "твоей", "твоих", "красиво", "аналогично", "ресерч", "общем", "вообще",
    "срабатывать", "отвлекать", "сэкономить", "реагировать", "каждый",
    "каждую", "каждого", "время", "который", "которая",
    "которые", "которых", "чтобы", "просто", "иначе", "потому", "поэтому",
    "себя", "кто", "чем", "чего", "кому", "кему", "откуда", "зачем-то",
    "почему-то", "что-то", "кто-то", "какой-то", "какая-то", "какие-то",
    "проверял", "проверяла", "проверяли", "проверяю", "проверяет", "проверять",
    "тоже", "описал", "описала", "описали",
    "смотри", "смотреть", "видно", "показать", "понять", "понимаю", "значит",
    # generic conversational / temporal words that caused unrelated recall
    "тогда", "другой", "другая", "другое", "другие", "других", "другом",
    "хорошо", "раз", "всего", "сам", "сама", "сами", "новый", "новая",
    "новое", "новые", "новых", "нового", "новому", "старый", "старая",
    "старое", "старые", "старых", "старого", "текущий", "текущая", "текущее",
    "текущие", "текущих", "лучше", "вопрос", "вопросы", "вопросов", "задача",
    "задачи", "задачу", "задач", "задачей", "кажется", "видимо", "скорее",
    "сегодня", "сегодняшний", "сегодняшняя", "сегодняшние", "вчера", "завтра",
    "является", "являются", "будучи", "например", "меня", "обо", "будто",
    "думаю", "думал", "знаю", "шарю", "хз", "впервые", "насколько", "учитывая",
    "несколько", "достаточно", "мало", "могут", "дает", "дают", "стал", "стала",
    "стали", "особенно", "всяк", "всякий", "всякие", "внешн", "внешний",
    "внешние", "похоже", "наверное", "конечно", "получается",
    # short particles / conversational fillers
    "не", "ни", "же", "бы", "ли", "ну", "уж", "хоть", "хотя", "да", "ок", "окей",
    "ладно", "действительно", "реально", "много", "наоборот", "инфа", "инфу",
    "инфо", "вроде", "типа", "короче", "блин", "пожалуйста", "спс", "плиз",
}

STOP_STEMS: set[str] = set()

# ---------------------------------------------------------------------------
# tokenization / identifiers

TOKEN_RE = re.compile(r"[A-Za-zА-Яа-яЁё0-9_]+(?:[._\-/][A-Za-zА-Яа-яЁё0-9_]+)*")
PUNCT_SPLIT_RE = re.compile(r"[._\-/]+")
CAMEL_SPLIT_RE = re.compile(r"(?<=[a-zа-яё0-9])(?=[A-ZА-ЯЁ])|(?<=[A-ZА-ЯЁ])(?=[A-ZА-ЯЁ][a-zа-яё])")
KNOWN_EXTENSIONS = {
    "cs", "py", "ts", "tsx", "js", "jsx", "json", "xml", "md", "sql",
    "csproj", "sln", "config", "yml", "yaml", "sh", "ps1", "txt", "html",
}
LATIN_RE = re.compile(r"[A-Za-z]")
CYRILLIC_RE = re.compile(r"[А-Яа-яЁё]")
DIGIT_RE = re.compile(r"[0-9]")


def normalize(text: str) -> str:
    return str(text or "").replace("Ё", "Е").replace("ё", "е").lower()


def strip_provenance(text: str) -> str:
    """Remove imported provenance/markup noise from text used for indexing/excerpts."""
    s = str(text or "")
    s = re.sub(r"\s*\(source:[^)]*\)", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*\[source:[^\]]*\]", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*<!--.*?-->", "", s, flags=re.DOTALL)
    return s.strip()


def is_identifier(raw: str) -> bool:
    """True for technical identifiers/acronyms/codes, False for ordinary words."""
    raw = str(raw or "").strip("._-/")
    if len(raw) < 2:
        return False
    if DIGIT_RE.search(raw):
        # Pure numbers/dates (2026, 12, 800, 2026-12-16) are too common to be
        # exact identifiers; alphanumeric codes (CS8602, 22P02, 0x1E) still are.
        if re.fullmatch(r"[\d._\-/]+", raw):
            return False
        return True
    # CamelCase / inner uppercase (RouteControlPoints, IsFake, ABTest)
    if re.search(r"[a-zа-яё][A-ZА-ЯЁ]", raw) or re.search(r"[A-ZА-ЯЁ]{2,}[a-zа-яё]", raw):
        return True
    # Short all-caps acronym (AN, TLS, RPS, ТС, БД, ГЗ, DO)
    if raw.isupper() and len(raw) <= 8 and (LATIN_RE.search(raw) or CYRILLIC_RE.search(raw)):
        # A simple capitalized word has no all-upper remainder; raw.isupper() is False then.
        return True
    # Punctuation-compound technical token; require Latin/digit and no Cyrillic
    # so Russian hyphenated words like "что-нибудь", "и/или" or prose like
    # "фоне/silent" are not treated as exact identifiers.
    if PUNCT_SPLIT_RE.search(raw) and not CYRILLIC_RE.search(raw) and (LATIN_RE.search(raw) or DIGIT_RE.search(raw)):
        return True
    return False


def identifier_keys(raw: str) -> list[str]:
    """Keys used for exact identifier boosting against indexed token fields."""
    low = normalize(raw).strip("._-/")
    keys: list[str] = []
    if len(low) >= 2:
        keys.append(low)
    for part in PUNCT_SPLIT_RE.split(low):
        part = part.strip()
        # File extensions (json, cs, md, ...) are too generic to be exact
        # identifier keys: "appsettings.json" must not boost every note that
        # happens to mention json.
        if part in KNOWN_EXTENSIONS:
            continue
        if len(part) >= 4 and part != low:
            keys.append(part)
    # path basename (AN.ClientApi/.../Foo.cs)
    if "/" in low:
        base = low.rsplit("/", 1)[-1]
        if len(base) >= 2:
            keys.append(base)
    # dedupe preserving order
    out: list[str] = []
    seen = set()
    for k in keys:
        if k not in seen and len(k) >= 2:
            seen.add(k)
            out.append(k)
    return out


# ---------------------------------------------------------------------------
# Russian Snowball-like step-1 stemmer

_VOWELS = "аеиоуыэюя"
_PERFECTIVEGROUND = re.compile(r"((ив|ивши|ившись|ыв|ывши|ывшись)|((?<=[ая])(в|вши|вшись)))$")
_REFLEXIVE = re.compile(r"(ся|сь)$")
_ADJECTIVE = re.compile(
    r"(ее|ие|ые|ое|ими|ыми|ей|ий|ый|ой|ем|им|ым|ом|его|ого|ему|ому|их|ых|ую|юю|ая|яя|ою|ею)$"
)
_PARTICIPLE = re.compile(r"((ивш|ывш|ующ)|((?<=[ая])(ем|нн|вш|ющ|щ)))$")
_VERB = re.compile(
    r"((ила|ыла|ена|ейте|уйте|ите|или|ыли|ей|уй|ил|ыл|им|ым|ен|ило|ыло|ено|ят|ует|уют|ит|ыт|ены|ить|ыть|ишь|ую|ю)"
    r"|((?<=[ая])(ла|на|ете|йте|ли|й|л|ем|н|ло|но|ет|ют|ны|ть|ешь|нно)))$"
)
_NOUN = re.compile(
    r"(иями|ями|ами|ией|иям|ием|иях|ях|ев|ов|ие|ье|еи|ии|ей|ой|ий|й|ию|ью|ю|ия|ья|я|и|а|о|у|ы|ь|ам|ом|ах)$"
)
_DERIVATIONAL = re.compile(r"(ость|есть)$")

# Snowball step-1 stems nouns with a fleeting vowel differently from the other
# forms of the same word ("точек" vs "точки" -> "точк") and leaves singular -е
# unstripped ("точке"). Map these explicit stems onto the common stem so query
# and document forms collapse to one term.
STEM_ALIASES = {
    "точек": "точк",
    "точке": "точк",
}


def _region_start(word: str, start: int) -> int:
    seen_vowel = False
    for i in range(start, len(word)):
        if word[i] in _VOWELS:
            seen_vowel = True
        elif seen_vowel:
            return i + 1
    return len(word)


@lru_cache(maxsize=32768)
def stem_ru(word: str) -> str:
    """Snowball-style Russian stemmer, steps 1-3 (ё normalized to е)."""
    word = normalize(word)
    if len(word) <= 2 or not CYRILLIC_RE.search(word):
        return word
    # Mixed technical tokens (Latin/digits) are not inflected. All-caps
    # acronyms are already filtered out in _is_technical before stemming.
    if LATIN_RE.search(word) or DIGIT_RE.search(word):
        return word
    rv = None
    for i, ch in enumerate(word):
        if ch in _VOWELS:
            rv = i + 1
            break
    if rv is None:
        return word
    r1 = _region_start(word, 0)
    r2 = _region_start(word, r1)

    # Step 1: perfective ground / reflexive
    m = _PERFECTIVEGROUND.search(word[rv:])
    if m:
        word = word[:rv] + word[rv:][:m.start()] + word[rv:][m.end():]
    else:
        m = _REFLEXIVE.search(word[rv:])
        if m:
            word = word[:rv] + word[rv:][:m.start()] + word[rv:][m.end():]

    # Step 1: adjective -> participle, or participle/verb/noun
    w_rv = word[rv:]
    m = _ADJECTIVE.search(w_rv)
    if m:
        word = word[:rv] + w_rv[:m.start()] + w_rv[m.end():]
        w_rv = word[rv:]
        m2 = _PARTICIPLE.search(w_rv)
        if m2:
            word = word[:rv] + w_rv[:m2.start()] + w_rv[m2.end():]
    else:
        for pat in (_PARTICIPLE, _VERB, _NOUN):
            w_rv = word[rv:]
            m = pat.search(w_rv)
            if m:
                word = word[:rv] + w_rv[:m.start()] + w_rv[m.end():]
                break

    # Step 2: undouble н
    if len(word) >= 2 and word.endswith("нн") and len(word) - 1 >= rv:
        word = word[:-1]

    # Step 3: derivational suffix removal in R2
    if r2 < len(word):
        m = _DERIVATIONAL.search(word[r2:])
        if m:
            word = word[:r2] + word[r2:][:m.start()] + word[r2:][m.end():]

    if len(word) < 2:
        return normalize(word) or word
    return STEM_ALIASES.get(word, word)


def _is_technical(raw: str) -> bool:
    low = normalize(raw)
    if LATIN_RE.search(low) or DIGIT_RE.search(low):
        return True
    if any(ch in low for ch in "._-/") or raw.isupper():
        return True
    return False


def _term_for_part(raw_part: str) -> str | None:
    part = normalize(raw_part)
    if len(part) < 2:
        return None
    if part in STOPWORDS:
        return None
    if _is_technical(raw_part):
        return part
    stemmed = stem_ru(part)
    if not stemmed or len(stemmed) < 2:
        return None
    if stemmed in STOPWORDS or stemmed in STOP_STEMS:
        return None
    return stemmed


def _terms_for_raw_token(raw: str) -> list[tuple[str, float]]:
    """Return (term, weight) variants for one raw token/compound."""
    raw = raw.strip("._-/")
    if not raw:
        return []
    low_full = normalize(raw)
    ident = is_identifier(raw)
    variants: list[tuple[str, float]] = []
    seen: set[str] = set()

    def add(term: str | None, weight: float) -> None:
        if term and term not in seen:
            seen.add(term)
            variants.append((term, weight))

    # whole compound token; for non-identifier hyphenated/punctuated words only
    # index their parts (avoids junk tokens like "т.п" or "какой-то").
    has_punct = bool(PUNCT_SPLIT_RE.search(raw))
    if len(low_full) >= 2 and low_full not in STOPWORDS and (ident or not has_punct):
        if ident:
            add(low_full, 1.5)
        else:
            add(_term_for_part(raw), 1.0)

    segments = [s for s in PUNCT_SPLIT_RE.split(raw) if s]
    for seg in segments:
        camel_parts = [p for p in CAMEL_SPLIT_RE.split(seg) if p]
        if len(camel_parts) > 1:
            # whole segment (e.g. RouteControlPoints) plus camel parts
            add(_term_for_part(seg), 1.0 if not ident else 0.9)
            for p in camel_parts:
                if len(normalize(p)) >= 3:
                    add(_term_for_part(p), 0.6)
        else:
            add(_term_for_part(seg), 1.0 if not ident else 0.9)
    return variants


def tokenize_doc(text: str) -> list[str]:
    """Document tokenizer: returns a term list with duplicates (for tf counts)."""
    out: list[str] = []
    s = str(text or "")
    if not s:
        return out
    for m in TOKEN_RE.finditer(s):
        raw = m.group(0).strip("._-/")
        if len(raw) < 2:
            continue
        low = normalize(raw)
        if low in STOPWORDS:
            continue
        for term, _w in _terms_for_raw_token(raw):
            out.append(term)
    return out


SYNONYMS = {
    # small, high-precision technical synonym table (query term -> expanded terms)
    "tls": ["https"],
    "реколл": ["recall"],
    "бэкап": ["backup"],
    "бекап": ["backup"],
}


COMMAND_WRAPPER_RE = re.compile(
    r"<(command-(?:message|name))[^>]*>.*?</\1>", re.IGNORECASE | re.DOTALL
)
ATTACHMENT_IMAGE_RE = re.compile(
    r"@?(?:[A-Za-z]:[\\/][^\s<>\"']+|/(?:[^\s<>\"']+/)+)[^\s<>\"']*?\.(?:png|jpe?g|gif|webp|bmp|pdf)\b",
    re.IGNORECASE,
)


def clean_query_text(query: str) -> str:
    """Drop IDE attachment paths and slash-command XML wrappers before tokenizing."""
    s = str(query or "")
    if not s:
        return ""
    s = COMMAND_WRAPPER_RE.sub(" ", s)
    s = re.sub(r"</?(?:command-message|command-name)[^>]*>", " ", s, flags=re.IGNORECASE)
    s = ATTACHMENT_IMAGE_RE.sub(" ", s)
    return s


def tokenize_query(query: str) -> tuple[list[tuple[str, float]], list[list[str]]]:
    """Query analyzer.

    Returns (query_terms, identifiers):
      query_terms: list of (term, weight), deduped keeping the max weight.
      identifiers: list of key groups for exact technical-identifier boosts.
    """
    terms: dict[str, float] = {}
    identifiers: list[list[str]] = []
    for m in TOKEN_RE.finditer(clean_query_text(query)):
        raw = m.group(0).strip("._-/")
        if len(raw) < 2:
            continue
        if is_identifier(raw):
            keys = identifier_keys(raw)
            if keys:
                identifiers.append(keys)
        for term, weight in _terms_for_raw_token(raw):
            if weight > terms.get(term, -1.0):
                terms[term] = weight
    for term, weight in list(terms.items()):
        for syn in SYNONYMS.get(term, []):
            if syn not in terms:
                terms[syn] = min(weight, 1.0)
    return [(t, w) for t, w in terms.items()], identifiers


# STOP_STEMS is computed lazily after stem_ru is defined.
STOP_STEMS.update(stem_ru(w) for w in STOPWORDS if CYRILLIC_RE.search(w))
STOP_STEMS.update(w for w in STOPWORDS if len(w) >= 2)


def redact_secrets(text: str) -> str:
    """Redact password/token/URL-credential patterns without truncating the text."""
    s = str(text or "")
    s = re.sub(r"(?i)\b([A-Za-z0-9_]*(?:password|passwd|pwd|secret|token|api[_-]?key)[A-Za-z0-9_]*)\s*[:=]\s*\S+", r"\1=[redacted]", s)
    s = re.sub(r"://[^/\s:@]+:[^/\s@]+@", "://[redacted]@", s)
    s = re.sub(r"(?i)\bBearer\s+[A-Za-z0-9._\-]{12,}", "Bearer [redacted]", s)
    s = re.sub(r"\b(?:sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|AKIA[A-Z0-9]{16})\b", "[redacted]", s)
    s = re.sub(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b", "[redacted-jwt]", s)
    s = re.sub(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----.*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
               "[redacted-private-key]", s, flags=re.DOTALL)
    return s


def sanitize_context_text(text: str, limit: int = 400) -> str:
    """Make memory text safe/neutral for injection (strip reminder-like tags, secrets, controls)."""
    s = str(text or "")
    s = re.sub(r"\x1b\[[0-9;]*m", "", s)
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", s)
    s = re.sub(r"</?\s*system[-_ ]?reminder[^>]*>", "", s, flags=re.IGNORECASE)
    s = redact_secrets(s)
    return s[:limit].strip()


if __name__ == "__main__":
    for w in ["роль", "роли", "ролей", "протокол", "протокола", "кэш", "кэша", "кэше", "кэшей",
              "авторизация", "авторизации", "фейковые", "фейковых", "инцидент", "инцидента",
              "точка", "точки", "точек", "проверял", "предложенный", "предложил", "репроцессинга"]:
        print(w, "->", stem_ru(w))
