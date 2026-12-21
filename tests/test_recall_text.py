"""Unit tests for scripts/recall_text.py (tokenization, stemming, identifiers, redaction)."""
from __future__ import annotations

import pytest

import recall_text as rt


def test_normalize_lowercases_and_folds_yo():
    assert rt.normalize("Ёлка ЕЩЁ") == "елка еще"


@pytest.mark.parametrize("word,stem", [
    ("проверка", "проверк"),
    ("проверки", "проверк"),
    ("теги", "тег"),
    ("тегов", "тег"),
    ("модель", "модел"),
    ("модели", "модел"),
    ("обучение", "обучен"),
])
def test_stem_ru_step1(word, stem):
    assert rt.stem_ru(word) == stem


def test_stem_ru_leaves_latin_untouched():
    assert rt.stem_ru("voxcpm") == "voxcpm"


@pytest.mark.parametrize("raw,expected", [
    ("live_m_all_audited.protos", True),
    ("x.Level", True),
    ("CS0234", True),
    ("AN", True),
    ("v4.1", True),
    ("path/to/file.py", True),
    ("2026", False),
    ("12", False),
    ("a", False),
])
def test_is_identifier(raw, expected):
    assert rt.is_identifier(raw) is expected


def test_tokenize_query_keeps_identifier_compound_and_parts():
    terms, identifiers = rt.tokenize_query("live_m_all_audited.protos")
    words = [t for t, _ in terms]
    assert "live_m_all_audited.protos" in words
    assert identifiers == [["live_m_all_audited.protos", "live", "audited", "protos"]]
    weights = dict(terms)
    assert weights["live_m_all_audited.protos"] > weights["live"]


def test_tokenize_query_dates_and_numbers_are_not_identifiers():
    terms, identifiers = rt.tokenize_query("2026-12-16 552 errors")
    assert identifiers == []
    assert dict(terms).get("2026") is not None


def test_tokenize_query_error_code_is_identifier():
    terms, identifiers = rt.tokenize_query("лови ошибку C0201")
    assert identifiers == [["c0201"]]
    assert dict(terms)["c0201"] > dict(terms)["ошибк"]


def test_tokenize_doc_splits_camelcase_and_keeps_compounds():
    toks = rt.tokenize_doc("Use trainVoxcpmFinetune and lora_rank_diag README.md loRA-finetune 1.5e-4")
    assert "trainvoxcpmfinetune" in toks
    assert "train" in toks and "voxcpm" in toks and "finetune" in toks
    assert "lora_rank_diag" in toks and "lora" in toks and "rank" in toks
    assert "readme.md" in toks
    assert "1.5e-4" in toks


def test_strip_provenance_removes_source_markers_and_comments():
    assert rt.strip_provenance("Fact text (source: agent suggestion) <!-- hidden --> [source: x] end") == "Fact text end"


def test_sanitize_context_text_redacts_secrets_and_truncates():
    text = "api_key=sk-abcdefghijklmnop1234 Bearer abcdefghijklmnopqrstuvwxyz123456 password: hunter2secret tail"
    out = rt.sanitize_context_text(text, 200)
    assert "sk-abcdefghijklmnop1234" not in out
    assert "abcdefghijklmnopqrstuvwxyz123456" not in out
    assert "hunter2secret" not in out
    assert "[redacted]" in out
    long = rt.sanitize_context_text("x" * 1000, 50)
    assert len(long) <= 51  # limit + ellipsis marker


def test_identifier_keys_skip_known_file_extensions():
    terms, identifiers = rt.tokenize_query("fix appsettings.json loading")
    assert identifiers == [["appsettings.json", "appsettings"]]
    words = [t for t, _ in terms]
    # extension still participates lexically, just not as an exact-identifier key
    assert "json" in words and "appsettings" in words


def test_generic_technical_words_are_searchable_terms():
    terms, identifiers = rt.tokenize_query("value type")
    assert {t for t, _ in terms} == {"value", "type"}
    assert identifiers == []
