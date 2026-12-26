import copy

import pytest

from memn2n.data import ARCHIVE_PATH, PAD_ID, UNK_ID, build_vocab, encode, encode_examples, load_train_val
from memn2n.distractors import (
    LEVELS,
    MEMORY_LIMIT,
    add_distractors,
    keep_memory,
    safe_people,
    shifted_ages,
    unrelated_people,
)
from memn2n.evaluate import check_age_control
from memn2n.world import parse_sentence, read_story, solve

EXAMPLE = {
    "source_story": "toy-0",
    "question_id": "7",
    "context": [
        "Sandra went to the garden.",
        "Sandra picked up the milk there.",
        "Mary moved to the kitchen.",
        "John went to the office.",
        "John took the apple there.",
    ],
    "context_ids": ["1", "2", "3", "5", "6"],
    "question": "Where is the apple? ",
    "answer": "office",
    "supporting_ids": ["5", "6"],
}


def test_people_who_touch_the_object_are_excluded():
    assert unrelated_people(EXAMPLE) == ["Daniel", "Mary", "Sandra"]
    assert unrelated_people({**EXAMPLE, "question": "Where is Mary? "}) == ["Daniel", "John", "Sandra"]


def test_nobody_moves_just_before_touching_an_object():
    facts = [parse_sentence(sentence) for sentence in EXAMPLE["context"]]
    assert "Sandra" in safe_people(facts, ["Sandra"], 0)
    assert "Sandra" not in safe_people(facts, ["Sandra"], 1)
    assert "Sandra" in safe_people(facts, ["Sandra"], 2)


def test_generation_is_repeatable_nested_and_leaves_the_example_unchanged():
    before = copy.deepcopy(EXAMPLE)
    versions = add_distractors(EXAMPLE)
    assert before == EXAMPLE
    assert versions == add_distractors(EXAMPLE)
    assert versions != add_distractors(EXAMPLE, seed=43)
    for small, large in zip(LEVELS, LEVELS[1:]):
        inside = [i for i in versions[large]["context_ids"] if i in versions[small]["context_ids"]]
        assert inside == versions[small]["context_ids"]


def test_example_without_unrelated_people_is_rejected():
    context = [f"{person} took the apple." for person in ("Daniel", "John", "Mary", "Sandra")]
    assert add_distractors({**EXAMPLE, "context": context, "context_ids": ["1", "2", "3", "4"]}) is None


@pytest.mark.skipif(not ARCHIVE_PATH.exists(), reason="bAbI archive not downloaded")
@pytest.mark.parametrize(("task", "eligible"), [("QA1", 1000), ("QA2", 1000), ("QA3", 965)])
def test_real_validation_stories_stay_valid(task, eligible):
    pytest.importorskip("sklearn")
    torch = pytest.importorskip("torch")
    from memn2n.model import MemN2N

    train, val = load_train_val(task)
    word2id = build_vocab(train)
    all_versions = [v for v in map(add_distractors, val) if v is not None]
    assert len(all_versions) == eligible

    for versions in all_versions:
        clean = versions[0]
        seen = {level: keep_memory(versions[level], level) for level in LEVELS}
        for level in LEVELS:
            example = versions[level]
            added = [i for i in example["context_ids"] if i.startswith("d")]
            original = [(i, s) for i, s in zip(example["context_ids"], example["context"]) if i not in added]
            assert len(added) == level
            assert original == list(zip(clean["context_ids"], clean["context"]))
            assert solve(example["context"], example["question"]) == example["answer"]
            assert not read_story(example["context"])["problems"]
            assert not any(UNK_ID in encode(s, word2id) for s in example["context"])
            assert set(example["supporting_ids"] + added) <= set(seen[level]["context_ids"])
            ages = shifted_ages(versions, level)
            assert torch.equal(ages, shifted_ages(seen, level))
            check_age_control(seen[0], seen[level], ages)

    # same words and same age in the tensors that the model really receives
    clean = encode_examples([v[0] for v in all_versions], word2id, MEMORY_LIMIT, keep_recent=True).tensors[0]
    model = MemN2N(len(word2id), 4, PAD_ID, num_hops=1, max_slots=MEMORY_LIMIT + max(LEVELS))
    for level in LEVELS:
        examples = [keep_memory(v[level], level) for v in all_versions]
        longer = encode_examples(examples, word2id, MEMORY_LIMIT + max(LEVELS)).tensors[0]
        ages = torch.stack([shifted_ages(v, level) for v in all_versions])
        length = (longer != PAD_ID).any(dim=-1).sum(dim=1, keepdim=True)
        slot = length - 1 - ages  # where each clean sentence is in the longer story
        rows = torch.arange(len(examples)).unsqueeze(1)
        real = (clean != PAD_ID).any(dim=-1)
        assert torch.equal(longer[rows, slot][real], clean[real])
        assert torch.equal(model.sentence_ages(longer)[rows, slot][real], ages[real])


def test_generation_stops_with_an_error_instead_of_looping():
    # Sandra is the only unrelated person, and can only move at the last gap at first
    example = {
        **EXAMPLE,
        "context": ["Daniel took the apple.", "Daniel dropped the apple.", "Mary took the apple.",
                    "Mary dropped the apple.", "John took the apple.", "Sandra took the milk."],
        "context_ids": ["1", "2", "3", "4", "5", "6"],
    }
    assert unrelated_people(example) == ["Sandra"]
    with pytest.raises(RuntimeError, match="toy-0, question 7: no valid place for distractor 1 after 1 attempts"):
        add_distractors(example, max_attempts=1)
    assert len(add_distractors(example)[20]["context"]) == 26


def test_shifted_ages_refuses_misaligned_memory():
    pytest.importorskip("torch")
    versions = add_distractors(EXAMPLE)
    with pytest.raises(ValueError, match="do not fit"):
        shifted_ages(versions, 5, num_slots=3)
    without_6 = [i for i in versions[5]["context_ids"] if i != "6"]
    broken = {**versions, 5: {**versions[5], "context_ids": without_6}}
    with pytest.raises(ValueError, match="same clean sentences"):
        shifted_ages(broken, 5)
