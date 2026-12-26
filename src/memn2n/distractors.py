"""Answer-preserving distractors, from Lab 08.

A distractor is a movement sentence about a person who is unrelated to the question.
"""
from __future__ import annotations

import random

from .world import MOVES, parse_sentence

LEVELS = [0, 5, 10, 20]
DISTRACTOR_SEED = 42
MEMORY_LIMIT = 50  # clean sentences kept in memory
MAX_ATTEMPTS = 10_000  # gaps tried for one distractor before giving up

PEOPLE = ["Daniel", "John", "Mary", "Sandra"]
PLACES = ["bathroom", "bedroom", "garden", "hallway", "kitchen", "office"]


def question_target(question):
    """The person (QA1) or the object (QA2, QA3) that the question asks about."""
    words = question.strip().rstrip("?").split()

    if words[2] == "the":   # Where is the football / Where was the apple before ...
        return words[3]
    return words[2]         # Where is Mary


def unrelated_people(example):
    """People whose moves cannot change the answer.

    QA1: everyone except the person asked about. QA2 and QA3: everyone who never
    takes or drops the object asked about.
    """
    target = question_target(example["question"])

    if target in PEOPLE:
        return [person for person in PEOPLE if person != target]

    touched = set()
    for sentence in example["context"]:
        fact = parse_sentence(sentence)
        if fact["action"] != "move" and fact["thing"] == target:
            touched.add(fact["person"])

    return [person for person in PEOPLE if person not in touched]


def support_positions(example):
    """Index in the context of each supporting fact. For analysis only."""
    return [example["context_ids"].index(i) for i in example["supporting_ids"]]


def next_fact(facts, person, gap):
    """First fact about this person at index ``gap`` or later, or None."""
    for fact in facts[gap:]:
        if fact["person"] == person:
            return fact
    return None


def safe_people(facts, people, gap):
    """People who can move at this gap without contradicting a later object action."""
    safe = []
    for person in people:
        fact = next_fact(facts, person, gap)
        if fact is None or fact["action"] == "move":
            safe.append(person)
    return safe


def previous_move(facts, person, gap):
    """Last move of this person before ``gap``, or None."""
    for fact in reversed(facts[:gap]):
        if fact["person"] == person and fact["action"] == "move":
            return fact
    return None


def allowed_places(facts, person, gap):
    """Places that differ from the previous and the next move of this person."""
    forbidden = []
    for fact in [previous_move(facts, person, gap), next_fact(facts, person, gap)]:
        if fact is not None:
            forbidden.append(fact["thing"])

    return [place for place in PLACES if place not in forbidden]


def make_distractor(rng, facts, person, gap):
    """One movement sentence, valid at this gap."""
    verb = rng.choice(MOVES)
    place = rng.choice(allowed_places(facts, person, gap))
    return f"{person} {verb} the {place}."


def add_distractors(example, seed=DISTRACTOR_SEED, max_attempts=MAX_ATTEMPTS):
    """Return {0: ..., 5: ..., 10: ..., 20: ...}, or None if nobody is unrelated.

    Levels are nested. Original sentences keep their text, order and ID; distractors
    get the IDs d1, d2, ... The result depends only on the example and the seed.

    Raises RuntimeError if no valid gap is found after ``max_attempts`` draws for one
    distractor. A story is never returned with fewer distractors than asked.
    """
    people = unrelated_people(example)
    if len(people) == 0:
        return None

    rng = random.Random(f"{seed}-{example['source_story']}-{example['question_id']}")

    context = list(example["context"])  # copies, the original is not modified
    ids = list(example["context_ids"])
    facts = [parse_sentence(sentence) for sentence in context]
    first_gap = max(0, len(context) - MEMORY_LIMIT)

    versions = {0: {**example, "context": list(context), "context_ids": list(ids)}}
    count = 0
    attempts = 0

    while count < max(LEVELS):
        if attempts == max_attempts:
            raise RuntimeError(
                f"{example['source_story']}, question {example['question_id']}: "
                f"no valid place for distractor {count + 1} after {max_attempts} attempts"
            )
        attempts += 1
        gap = rng.randint(first_gap, len(context))
        safe = safe_people(facts, people, gap)
        if len(safe) == 0:
            continue  # draw another gap

        person = rng.choice(safe)
        sentence = make_distractor(rng, facts, person, gap)
        count += 1
        attempts = 0

        context.insert(gap, sentence)
        ids.insert(gap, f"d{count}")
        facts.insert(gap, parse_sentence(sentence))

        if count in LEVELS:
            versions[count] = {**example, "context": list(context), "context_ids": list(ids)}

    return versions


def keep_memory(example, level):
    """Keep what the model sees: the last ``MEMORY_LIMIT + level`` sentences."""
    size = MEMORY_LIMIT + level
    return {
        **example,
        "context": example["context"][-size:],
        "context_ids": example["context_ids"][-size:],
    }


def support_depth(example):
    """Number of sentences from the oldest supporting fact to the end, itself included."""
    return len(example["context"]) - min(support_positions(example))


def shifted_ages(versions, level, num_slots=MEMORY_LIMIT):
    """Age-shift control: age of each clean memory slot in the longer story.

    Slot ``k`` of the result is slot ``k`` of the clean story once encoded, that is after
    ``keep_memory``. Full stories and stories already shortened give the same result.
    Raises ValueError if a clean sentence does not fit, or is missing in the longer story.
    """
    import torch

    clean_ids = keep_memory(versions[0], 0)["context_ids"]
    longer_ids = keep_memory(versions[level], level)["context_ids"]

    if len(clean_ids) > num_slots:
        raise ValueError(f"{len(clean_ids)} clean sentences do not fit in {num_slots} slots")
    if [i for i in longer_ids if i in set(clean_ids)] != clean_ids:
        raise ValueError(f"Level {level} does not keep the same clean sentences in memory")

    ages = torch.zeros(num_slots, dtype=torch.long)
    for slot, i in enumerate(clean_ids):
        ages[slot] = len(longer_ids) - 1 - longer_ids.index(i)

    return ages
