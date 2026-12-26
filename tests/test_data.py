import json
from pathlib import Path

import pytest
from memn2n.data import (
    ARCHIVE_PATH,
    PAD_ID,
    UNK_ID,
    build_vocab,
    encode,
    encode_examples,
    flatten_stories,
    flatten_story,
    load_train_val,
    parse_babi,
)


def fixture():
    return json.loads((Path(__file__).parent / "fixtures/babi_story.json").read_text())


def test_extracts_each_question_without_future_context():
    qa = flatten_story(fixture(), source_id="test-story")
    assert len(qa) == 2
    assert qa[0]["answer"] == "kitchen"
    assert qa[0]["context_ids"] == ["1", "2"]
    assert qa[1]["answer"] == "hallway"
    assert qa[1]["context_ids"] == ["1", "2", "4"]
    assert qa[0]["supporting_ids"] == ["1"]


def test_bad_parallel_arrays_are_rejected():
    item = fixture()
    item["story"]["text"].pop()
    with pytest.raises(ValueError, match="same length"):
        flatten_story(item)


def test_future_supporting_id_is_rejected():
    item = fixture()
    item["story"]["supporting_ids"][2] = ["4"]
    with pytest.raises(ValueError, match="future/missing"):
        flatten_story(item)


LINES = [
    "1 Mary moved to the bathroom.",
    "2 John went to the hallway.",
    "3 Where is Mary? \tbathroom\t1",
    "1 Sandra moved to the garden.",
    "2 Where is Sandra? \tgarden\t1",
]


def examples():
    return flatten_stories(parse_babi(LINES), "toy")


def test_parse_babi_starts_a_new_story_when_ids_restart():
    records = parse_babi(LINES)
    assert len(records) == 2
    assert [e["answer"] for e in examples()] == ["bathroom", "garden"]


def test_unknown_words_become_unk_and_are_not_dropped():
    word2id = build_vocab(examples())
    assert word2id["<pad>"] == PAD_ID and word2id["<unk>"] == UNK_ID
    ids = encode("Mary moved to the spaceship. ", word2id)
    assert len(ids) == 5
    assert ids[-1] == UNK_ID


def test_encode_examples_shapes_padding_and_labels():
    pytest.importorskip("torch")
    word2id = build_vocab(examples())
    stories, questions, answers = encode_examples(examples(), word2id, num_slots=3).tensors
    assert stories.shape == (2, 3, 8)
    assert questions.shape == (2, 8)
    assert answers.tolist() == [word2id["bathroom"], word2id["garden"]]
    assert (stories != PAD_ID).any(dim=-1).tolist() == [[True, True, False], [True, False, False]]


def test_supporting_facts_are_never_silently_dropped():
    pytest.importorskip("torch")
    word2id = build_vocab(examples())
    with pytest.raises(ValueError, match="needs more than"):
        encode_examples(examples(), word2id, num_slots=1)
    with pytest.raises(ValueError, match="drop a supporting fact"):
        encode_examples(examples(), word2id, num_slots=1, keep_recent=True)


@pytest.mark.skipif(not ARCHIVE_PATH.exists(), reason="bAbI archive not downloaded")
@pytest.mark.parametrize("task", ["QA1", "QA2", "QA3"])
def test_real_babi_split_has_no_story_overlap(task):
    pytest.importorskip("sklearn")
    train, val = load_train_val(task)
    train_stories = {e["source_story"] for e in train}
    val_stories = {e["source_story"] for e in val}
    assert (len(train), len(val)) == (9000, 1000)
    assert (len(train_stories), len(val_stories)) == (1800, 200)
    assert train_stories.isdisjoint(val_stories)
