"""bAbI data pipeline: raw archive -> QA examples -> padded PyTorch tensors.

``flatten_story`` needs only the standard library. PyTorch and scikit-learn are
imported inside the functions that use them, so the offline checks stay light.
"""
from __future__ import annotations

import tarfile
from pathlib import Path
from typing import Any

ARCHIVE_PATH = Path(__file__).resolve().parents[2] / "data/raw/babi_tasks_1-20_v1-2.tar.gz"

TASK_NAMES = {
    "QA1": "qa1_single-supporting-fact",
    "QA2": "qa2_two-supporting-facts",
    "QA3": "qa3_three-supporting-facts",
}

PAD_ID = 0  # "<pad>": empty word position
UNK_ID = 1  # "<unk>": word never seen in the training stories


def flatten_story(record: dict[str, Any], *, source_id: str = "unknown") -> list[dict[str, Any]]:
    """Convert an official-style bAbI story dict into independent QA examples.

    The schema uses parallel ``id``, ``type``, ``text``, ``answer`` and
    ``supporting_ids`` arrays. Each question sees only preceding context,
    not future context sentences. Supporting IDs are diagnostic metadata.
    """
    story = record.get("story", record)
    fields = ("id", "type", "text", "answer", "supporting_ids")
    missing = [name for name in fields if name not in story]
    if missing:
        raise ValueError(f"Missing bAbI fields: {', '.join(missing)}")
    lengths = {len(story[name]) for name in fields}
    if len(lengths) != 1:
        raise ValueError("Parallel story arrays must have the same length")

    context: list[dict[str, str]] = []
    questions: list[dict[str, Any]] = []
    for line_id, kind, line, answer, supports in zip(
        story["id"], story["type"], story["text"],
        story["answer"], story["supporting_ids"], strict=True,
    ):
        is_question = (kind == 1 or str(kind).lower() in {"question", "1"})
        if not is_question:
            context.append({"id": str(line_id), "text": str(line)})
            continue
        if not answer:
            raise ValueError(f"Question {line_id} has no gold answer")
        ids = [str(x) for x in supports]
        context_ids = {s["id"] for s in context}
        if not set(ids).issubset(context_ids):
            raise ValueError(f"Question {line_id} references future/missing supporting facts")
        questions.append({
            "source_story": source_id,
            "question_id": str(line_id),
            "context": [s["text"] for s in context],
            "context_ids": [s["id"] for s in context],
            "question": str(line),
            "answer": str(answer),
            "supporting_ids": ids,
        })
    return questions


def parse_babi(lines: list[str]) -> list[dict[str, Any]]:
    """Group raw bAbI lines into story records (same layout as Lab 01)."""
    records = []
    story: dict[str, list] = {}
    for line in lines:
        number, content = line.split(" ", 1)
        if number == "1":  # line IDs restart at 1 for each new story
            story = {"id": [], "type": [], "text": [], "answer": [], "supporting_ids": []}
            records.append({"story": story})
        pieces = content.split("\t")
        is_question = len(pieces) == 3
        story["id"].append(number)
        story["type"].append(int(is_question))
        story["text"].append(pieces[0].strip())
        story["answer"].append(pieces[1] if is_question else "")
        story["supporting_ids"].append(pieces[2].split() if is_question else [])
    return records


def load_stories(task: str, split: str, archive_path: Path = ARCHIVE_PATH) -> list[dict[str, Any]]:
    """Read the ``en-10k`` stories of one task. ``split`` is "train" or "test"."""
    if not Path(archive_path).exists():
        raise FileNotFoundError(f"{archive_path} not found: run the download cell of Lab 01 first")
    filename = f"tasks_1-20_v1-2/en-10k/{TASK_NAMES[task]}_{split}.txt"
    with tarfile.open(archive_path, mode="r:gz") as archive:
        return parse_babi(archive.extractfile(filename).read().decode("utf-8").splitlines())


def flatten_stories(records: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    """Turn story records into one flat list of QA examples."""
    examples = []
    for i, record in enumerate(records):
        examples.extend(flatten_story(record, source_id=f"{name}-{i}"))
    return examples


def load_train_val(task: str, split_seed: int = 42) -> tuple[list[dict], list[dict]]:
    """Return (train, validation) QA examples, split by story exactly as in Lab 01.

    ``split_seed`` is fixed for the whole project. It is not the training seed.
    """
    from sklearn.model_selection import train_test_split

    records = load_stories(task, "train")
    train_ids, val_ids = train_test_split(
        list(range(len(records))), test_size=0.10, random_state=split_seed
    )
    examples = flatten_stories(records, f"{task}-train")
    val_sources = {f"{task}-train-{i}" for i in val_ids}
    train = [e for e in examples if e["source_story"] not in val_sources]
    val = [e for e in examples if e["source_story"] in val_sources]
    return train, val


def tokenize(text: str) -> list[str]:
    """Lab 02 word tokenizer. ``strip`` is needed: real questions end with "? "."""
    return text.lower().strip().rstrip(".?").split()


def build_vocab(train_examples: list[dict[str, Any]]) -> dict[str, int]:
    """Build word2id from training examples only, with <pad> = 0 and <unk> = 1."""
    words = set()
    for e in train_examples:
        for text in e["context"] + [e["question"], e["answer"]]:
            words.update(tokenize(text))
    word2id = {"<pad>": PAD_ID, "<unk>": UNK_ID}
    for word in sorted(words):
        word2id[word] = len(word2id)
    return word2id


def encode(text: str, word2id: dict[str, int]) -> list[int]:
    """Convert text to word IDs. Unknown words become <unk>, they are never dropped."""
    return [word2id.get(token, UNK_ID) for token in tokenize(text)]


def longest_story(examples: list[dict[str, Any]]) -> int:
    """Number of sentences in the longest story context."""
    return max(len(e["context"]) for e in examples)


def encode_examples(
    examples: list[dict[str, Any]],
    word2id: dict[str, int],
    num_slots: int,
    *,
    sentence_len: int = 8,
    question_len: int = 8,
    keep_recent: bool = False,
):
    """Encode QA examples as a TensorDataset of (stories, questions, answers).

    Shapes: stories (N, num_slots, sentence_len), questions (N, question_len),
    answers (N,). An answer label is the word ID of the answer, so it matches a
    model with one output score per vocabulary word.

    Sentences stay in story order and empty slots come last. A story longer than
    ``num_slots`` is an error unless ``keep_recent=True``, which keeps the latest
    sentences but still refuses to drop a supporting fact.
    """
    import torch
    from torch.utils.data import TensorDataset

    stories = torch.full((len(examples), num_slots, sentence_len), PAD_ID, dtype=torch.long)
    questions = torch.full((len(examples), question_len), PAD_ID, dtype=torch.long)
    answers = torch.zeros(len(examples), dtype=torch.long)

    for i, e in enumerate(examples):
        context = e["context"]
        extra = len(context) - num_slots
        if extra > 0:
            if not keep_recent:
                raise ValueError(f"Story with {len(context)} sentences needs more than {num_slots} slots")
            if set(e["context_ids"][:extra]) & set(e["supporting_ids"]):
                raise ValueError(f"num_slots={num_slots} would drop a supporting fact")
            context = context[extra:]
        for j, sentence in enumerate(context):
            ids = encode(sentence, word2id)
            stories[i, j, :len(ids)] = torch.tensor(ids)
        ids = encode(e["question"], word2id)
        questions[i, :len(ids)] = torch.tensor(ids)
        answers[i] = word2id.get(e["answer"].lower(), UNK_ID)

    return TensorDataset(stories, questions, answers)
