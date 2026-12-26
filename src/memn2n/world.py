"""A small rule-based reader of bAbI QA1-QA3 stories.

It follows who is where and who holds what, without any neural network. We use it
to check independently that added sentences do not change the correct answer.
"""
from __future__ import annotations

import re

MOVES = ("went to", "went back to", "moved to", "journeyed to", "travelled to")
TAKES = ("got", "grabbed", "picked up", "took")
DROPS = ("dropped", "discarded", "left", "put down")

_SENTENCE = re.compile(
    rf"^(\w+) ({'|'.join(MOVES + TAKES + DROPS)}) the (\w+)(?: there)?\.?$"
)


def parse_sentence(sentence: str) -> dict[str, str]:
    """"Mary went to the kitchen." -> {"person": "Mary", "action": "move", "thing": "kitchen"}.

    ``action`` is "move", "take" or "drop". ``thing`` is a location for a move and
    an object otherwise.
    """
    match = _SENTENCE.match(sentence.strip())
    if match is None:
        raise ValueError(f"Sentence not understood: {sentence!r}")
    person, verb, thing = match.groups()
    action = "move" if verb in MOVES else "take" if verb in TAKES else "drop"
    return {"person": person, "action": action, "thing": thing}


def read_story(context: list[str]) -> dict:
    """Follow the story. Return people and object places, and any contradictions."""
    place: dict[str, str] = {}  # person -> current location
    holder: dict[str, str] = {}  # object -> person holding it
    path: dict[str, list[str]] = {}  # object -> successive locations
    problems = []

    def visit(thing, location):
        steps = path.setdefault(thing, [])
        if location is not None and (not steps or steps[-1] != location):
            steps.append(location)

    for i, sentence in enumerate(context):
        fact = parse_sentence(sentence)
        person, action, thing = fact["person"], fact["action"], fact["thing"]
        if action == "move":
            if place.get(person) == thing:
                problems.append((i, "moves to the place where they already are"))
            place[person] = thing
            for item, owner in holder.items():
                if owner == person:
                    visit(item, thing)
        elif action == "take":
            here = place.get(person)
            if thing in holder:
                problems.append((i, "takes an object that is already held"))
            elif here and path.get(thing) and path[thing][-1] != here:
                problems.append((i, "takes an object that is somewhere else"))
            holder[thing] = person
            visit(thing, here)
        else:
            if holder.get(thing) != person:
                problems.append((i, "drops an object they do not hold"))
            holder.pop(thing, None)
            visit(thing, place.get(person))
    return {"place": place, "path": path, "problems": problems}


def solve(context: list[str], question: str) -> str | None:
    """Answer a QA1, QA2 or QA3 question with rules. None if the story does not say."""
    world = read_story(context)
    words = question.strip().rstrip("? ").split()
    if words[1] == "was":  # "Where was the apple before the bathroom?"
        path = world["path"].get(words[3], [])
        if words[-1] not in path:
            return None
        last = len(path) - 1 - path[::-1].index(words[-1])
        return path[last - 1] if last > 0 else None
    if words[2] == "the":  # "Where is the football?"
        path = world["path"].get(words[3], [])
        return path[-1] if path else None
    return world["place"].get(words[2])  # "Where is Mary?"
