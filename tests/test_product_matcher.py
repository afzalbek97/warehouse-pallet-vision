"""
Matcher behaviour on the synthetic sample catalogue.

The catalogue is built around the failure modes that matter in production:
names that differ only in digits, identical names separable only by pack
quantity, and names separable only by a printed lot code.
"""

import pytest

import product_matcher as pm
from conftest import SAMPLE_CATALOGUE


@pytest.fixture(scope="module")
def catalogue():
    return pm.ProductCatalogue.from_json(SAMPLE_CATALOGUE)


# ------------------------------------------------------------ normalising

@pytest.mark.parametrize("raw, expected", [
    ("AB 38Og", "AB 380g"),     # O between digit and unit -> zero
    ("AB 380G", "AB 380G"),     # trailing unit G must NOT become 6
    ("5BOX", "5BOX"),           # unit word after a number is left alone
    ("1S0", "150"),             # letter between digits is repaired
    ("O43", "043"),             # letter before a digit is repaired
    ("Spin 3Cup", "Spin 3Cup"),
])
def test_fix_digit_confusions(raw, expected):
    assert pm.fix_digit_confusions(raw) == expected


def test_normalize_strips_spacing_punctuation_and_lot_codes():
    assert pm.normalize("과일 트레이 (26-1)") == "과일트레이"
    assert pm.normalize("크림  컵-380g") == pm.normalize("크림 컵 380g")


# ---------------------------------------------------------- static filter

@pytest.mark.parametrize("text", ["사과주스 병 1L", "우유 팩 1020ml", "피클 용기 70g"])
def test_product_names_are_not_static_text(text):
    assert not pm.is_static_text(text)


@pytest.mark.parametrize("text", ["(주) 에이크미", "㈜에이크미", "TEL 안내", "ab"])
def test_carton_boilerplate_is_static_text(text):
    assert pm.is_static_text(text)


def test_phone_groups_match_whole_tokens_only(monkeypatch):
    monkeypatch.setattr(pm, "STATIC_NUMBER_TOKENS", {"02", "555"})

    assert pm.is_static_text("02-555-0100")
    assert pm.is_static_text("O2-555-01OO")        # OCR-misread digits
    assert not pm.is_static_text("우유 팩 1020ml")  # "02" inside a number


# -------------------------------------------------------------- resolving

def test_exact_read_is_accepted(catalogue):
    result = pm.resolve(["크림 컵 380g"], catalogue)
    assert (result["code"], result["verdict"]) == ("ITEM_2", "accept")


def test_ocr_digit_confusion_is_repaired(catalogue):
    result = pm.resolve(["크림 컵 38Og"], catalogue)
    assert (result["code"], result["verdict"]) == ("ITEM_2", "accept")


def test_wrong_digits_are_rejected_not_guessed(catalogue):
    # 300g is neither 180g nor 380g. A plain string matcher would happily
    # return one of them; returning nothing is the correct answer.
    result = pm.resolve(["크림 컵 300g"], catalogue)
    assert result["verdict"] == "reject"
    assert result["code"] is None


def test_identical_names_separated_by_quantity_need_review(catalogue):
    result = pm.resolve(["두부 용기 1kg", "수량 416"], catalogue)
    assert result["code"] == "ITEM_8"
    assert result["verdict"] == "review"


def test_identical_names_without_quantity_are_ambiguous(catalogue):
    result = pm.resolve(["두부 용기 1kg"], catalogue)
    assert result["verdict"] == "ambiguous"


def test_lot_code_selects_the_entry(catalogue):
    result = pm.resolve(["과일 트레이 25-1"], catalogue)
    assert result["code"] == "ITEM_10"
    assert result["verdict"] == "review"


def test_missing_lot_code_is_ambiguous(catalogue):
    result = pm.resolve(["과일 트레이"], catalogue)
    assert result["verdict"] == "ambiguous"


def test_boilerplate_does_not_outvote_product(catalogue):
    readings = ["(주)에이크미", "(주)에이크미", "(주)에이크미", "사과주스 병 1L"]
    result = pm.resolve(readings, catalogue)
    assert result["code"] == "ITEM_11"


def test_noise_is_rejected(catalogue):
    assert pm.resolve(["zzzz qqqq"], catalogue)["verdict"] == "reject"
    assert pm.resolve([], catalogue)["verdict"] == "reject"


def test_duplicate_report_classifies_catalogue(catalogue):
    by_lot, by_quantity, unresolvable = catalogue.duplicate_report()

    assert {i["code"] for g in by_quantity for i in g} == {"ITEM_7", "ITEM_8"}
    assert {i["code"] for g in by_lot for i in g} == {"ITEM_9", "ITEM_10"}
    assert unresolvable == []


def test_static_text_config_is_loaded(tmp_path, monkeypatch):
    monkeypatch.setattr(pm, "STATIC_TEXT_PATTERNS", list(pm.STATIC_TEXT_PATTERNS))
    monkeypatch.setattr(pm, "STATIC_NUMBER_TOKENS", set())

    config = tmp_path / "static_text.json"
    config.write_text('{"text_patterns": ["물류센터"], "number_tokens": ["031"]}',
                      encoding="utf-8")

    assert pm.load_static_text_config(str(config))
    assert pm.is_static_text("본관 물류센터")
    assert pm.is_static_text("031-000-0000")
    assert not pm.load_static_text_config(str(tmp_path / "missing.json"))
