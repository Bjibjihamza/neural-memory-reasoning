import pytest

torch = pytest.importorskip("torch")

from memn2n.model import MemN2N

STORIES = torch.tensor([
    [[3, 6, 5, 4, 2], [1, 6, 5, 2, 0]],
    [[1, 6, 5, 4, 2], [0, 0, 0, 0, 0]],
])
QUESTIONS = torch.tensor([[3, 6, 5], [1, 6, 5]])


def build(num_hops, max_slots=5, hop_matrix=False):
    torch.manual_seed(0)
    return MemN2N(8, 4, pad_id=0, num_hops=num_hops, max_slots=max_slots, init_std=0.1,
                  hop_matrix=hop_matrix)


@pytest.mark.parametrize("num_hops", [1, 3])
@pytest.mark.parametrize("max_slots", [None, 5])
def test_shapes_and_empty_slot_attention(num_hops, max_slots):
    logits, attention = build(num_hops, max_slots)(STORIES, QUESTIONS)
    assert logits.shape == (2, 8)
    assert attention.shape == (2, num_hops, 2)
    assert torch.all(attention[1, :, 1] == 0)


@pytest.mark.parametrize("max_slots", [None, 5])
def test_extra_empty_slots_do_not_change_logits(max_slots):
    model = build(3, max_slots)
    padded = torch.cat([STORIES, torch.zeros(2, 2, 5, dtype=torch.long)], dim=1)
    assert torch.allclose(model(STORIES, QUESTIONS)[0], model(padded, QUESTIONS)[0])


def test_temporal_encoding_makes_sentence_order_matter():
    story, question = STORIES[:1], QUESTIONS[:1]
    swapped = story.flip(dims=[1])
    without, with_time = build(1, None), build(1, 5)
    assert torch.allclose(without(story, question)[0], without(swapped, question)[0])
    assert not torch.allclose(with_time(story, question)[0], with_time(swapped, question)[0])


def test_one_and_three_hops_have_the_same_parameters():
    one, three = build(1).state_dict(), build(3).state_dict()
    assert one.keys() == three.keys()
    assert all(torch.equal(one[name], three[name]) for name in one)


def test_pad_vector_starts_at_zero_and_gets_no_gradient():
    model = build(3)
    model(STORIES, QUESTIONS)[0].sum().backward()
    assert torch.all(model.A.weight[0] == 0)
    assert torch.all(model.A.weight.grad[0] == 0)


def test_hop_matrix_is_opt_in_and_shared_by_all_hops():
    assert "H.weight" not in build(3).state_dict()
    one, three = build(1, hop_matrix=True).state_dict(), build(3, hop_matrix=True).state_dict()
    assert one["H.weight"].shape == (4, 4)
    assert one.keys() == three.keys()


def test_identity_hop_matrix_gives_the_lab_05_update():
    plain, with_h = build(3), build(3, hop_matrix=True)
    state = {**plain.state_dict(), "H.weight": torch.eye(4)}
    with_h.load_state_dict(state)
    assert torch.allclose(plain(STORIES, QUESTIONS)[0], with_h(STORIES, QUESTIONS)[0])
