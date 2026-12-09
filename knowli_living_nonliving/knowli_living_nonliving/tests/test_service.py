"""Run:  pytest -q      (after  python train.py)"""
import pytest

from knowli import config
from knowli.ml import KnowliService, normalize_name

pytestmark = pytest.mark.skipif(not config.MODEL_PATH.exists(), reason="run train.py first")


@pytest.fixture(scope="module")
def svc():
    return KnowliService.load()


def test_normalize():
    assert normalize_name("  Mango   TREE ") == "mango tree"


def test_elephant_is_living(svc):
    r = svc.predict("elephant")
    assert r["label"] == "Living" and r["is_living"] and r["source"] == "dataset"
    assert all(r["clues"].values())


def test_stone_is_non_living(svc):
    r = svc.predict("  STONE ")
    assert r["label"] == "Non-living" and not r["is_living"]
    assert not any(r["clues"].values())


def test_all_ui_examples_are_correct(svc):
    living = ["Elephant", "Dog", "Rose plant", "Butterfly", "Mango tree", "Goldfish", "Girl"]
    non = ["Stone", "Chair", "Ball", "Car", "Pencil", "Book", "Cloud"]
    assert all(svc.predict(n)["is_living"] for n in living)
    assert not any(svc.predict(n)["is_living"] for n in non)


def test_unknown_word_returns_valid_answer(svc):
    r = svc.predict("zebra fish xyz")
    assert r["source"] == "model" and 0.5 <= r["confidence"] <= 1.0
    assert set(r["clues"]) == set(config.FEATURES)


def test_empty_name_rejected(svc):
    with pytest.raises(ValueError):
        svc.predict("   ")
