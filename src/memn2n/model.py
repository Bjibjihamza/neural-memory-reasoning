"""MemN2N from Lab 05, plus two options from the paper.

With ``max_slots=None`` and ``hop_matrix=False`` this is exactly the Lab 05 model: word-sum sentences,
A/B/C shared by all hops, masked attention, u = u + o, and logits = W u.
"""
import torch
import torch.nn as nn


def memory_read(m, c, u, valid_slots=None):
    """One attention-and-retrieval step (Lab 04). Returns scores, attention, readout."""
    s = (u.unsqueeze(1) * m).sum(dim=-1)

    if valid_slots is not None:
        s = s.masked_fill(~valid_slots, float("-inf"))

    p = torch.softmax(s, dim=1)
    o = (p.unsqueeze(-1) * c).sum(dim=1)

    return s, p, o


class MemN2N(nn.Module):
    """stories (batch, slots, words), questions (batch, words) -> logits (batch, vocab).

    ``max_slots`` turns on temporal encoding (paper, Section 4.1): one learned
    vector per sentence age, T_A for ``m`` and T_C for ``c``. Age 0 is the most
    recent sentence. Both tables are shared by all hops, so 1-hop and 3-hop models
    have the same parameters.

    ``hop_matrix=True`` adds the paper's H (Section 2.2, layer-wise weight tying):
    u = H u + o, with one H shared by all hops. Off by default: see P-06 in
    docs/DECISIONS.md.

    ``init_std`` draws every weight from N(0, init_std), as in Section 4.2 (0.1).
    """

    def __init__(self, vocab_size, embedding_dim, pad_id, num_hops, max_slots=None, init_std=None,
                 hop_matrix=False):
        super().__init__()
        self.A = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.B = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.C = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)
        self.W = nn.Linear(embedding_dim, vocab_size, bias=False)

        self.num_hops = num_hops
        self.pad_id = pad_id
        self.max_slots = max_slots

        if max_slots is not None:
            self.T_A = nn.Embedding(max_slots, embedding_dim)
            self.T_C = nn.Embedding(max_slots, embedding_dim)

        self.H = nn.Linear(embedding_dim, embedding_dim, bias=False) if hop_matrix else None

        if init_std is not None:
            for weight in self.parameters():
                nn.init.normal_(weight, mean=0.0, std=init_std)
            with torch.no_grad():
                for layer in (self.A, self.B, self.C):
                    layer.weight[pad_id] = 0  # the <pad> vector must stay zero

    def forward(self, stories, questions):
        m = self.A(stories).sum(dim=2)
        c = self.C(stories).sum(dim=2)
        u = self.B(questions).sum(dim=1)

        valid_slots = (stories != self.pad_id).any(dim=-1)

        if self.max_slots is not None:
            if stories.shape[1] > self.max_slots:
                raise ValueError(f"{stories.shape[1]} slots, but max_slots={self.max_slots}")
            # age = number of real sentences that come after this one
            slots = torch.arange(stories.shape[1], device=stories.device)
            age = (valid_slots.sum(dim=1, keepdim=True) - 1 - slots).clamp(min=0)
            m = m + self.T_A(age)
            c = c + self.T_C(age)

        attention = []
        for hop in range(self.num_hops):
            s, p, o = memory_read(m, c, u, valid_slots)
            u = (u if self.H is None else self.H(u)) + o
            attention.append(p)

        logits = self.W(u)

        return logits, torch.stack(attention, dim=1)
