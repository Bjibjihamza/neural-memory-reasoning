import pytest

from memn2n.data import ARCHIVE_PATH, load_train_val
from memn2n.world import parse_sentence, read_story, solve

STORY = [
    "Mary went to the kitchen.",
    "Mary picked up the apple there.",
    "Mary went back to the garden.",
    "Mary put down the apple.",
    "John travelled to the office.",
]


def test_parse_sentence_reads_two_word_verbs():
    assert parse_sentence(STORY[1]) == {"person": "Mary", "action": "take", "thing": "apple"}
    assert parse_sentence(STORY[2]) == {"person": "Mary", "action": "move", "thing": "garden"}
    with pytest.raises(ValueError, match="not understood"):
        parse_sentence("Mary slept.")


def test_solve_answers_the_three_question_types():
    assert solve(STORY, "Where is John?") == "office"
    assert solve(STORY, "Where is the apple?") == "garden"
    assert solve(STORY, "Where was the apple before the garden?") == "kitchen"
    assert read_story(STORY)["problems"] == []


def test_contradictions_are_found():
    assert read_story(["Mary went to the garden.", "Mary moved to the garden."])["problems"]
    story = STORY + ["John picked up the apple."]
    assert read_story(story)["problems"] == [(5, "takes an object that is somewhere else")]


@pytest.mark.skipif(not ARCHIVE_PATH.exists(), reason="bAbI archive not downloaded")
@pytest.mark.parametrize("task", ["QA1", "QA2", "QA3"])
def test_rules_solve_every_real_question(task):
    pytest.importorskip("sklearn")
    train, val = load_train_val(task)
    for e in train + val:
        assert solve(e["context"], e["question"]) == e["answer"]
        assert not read_story(e["context"])["problems"]
