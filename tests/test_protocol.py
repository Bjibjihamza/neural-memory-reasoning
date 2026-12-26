import pytest

from memn2n.protocol import check_run_allowed, freeze_problems, load_test_examples, require_frozen


def write(folder, status, box, hypothesis):
    grid, protocol = folder / "grid.yaml", folder / "protocol.md"
    grid.write_text(f"status: {status}\ntraining: {{seeds: [42, 43]}}\n", encoding="utf-8")
    protocol.write_text(f"# P\n\n## Hypotheses\n{hypothesis}\n\n## Freeze checklist\n- [x] a\n- [{box}] b\n\n## End\n- [ ] c\n",
                        encoding="utf-8")
    return {"grid_path": grid, "protocol_path": protocol}


def test_final_runs_need_every_condition(tmp_path):
    assert freeze_problems(**write(tmp_path, "frozen", "x", "H1: ...")) == []
    check_run_allowed({"seed": 42}, **write(tmp_path, "frozen", "x", "H1: ..."))

    for status, box, hypothesis in [("draft", "x", "H1"), ("frozen", " ", "H1"), ("frozen", "x", "TO WRITE")]:
        paths = write(tmp_path, status, box, hypothesis)
        assert len(freeze_problems(**paths)) == 1
        with pytest.raises(RuntimeError, match="not frozen"):
            require_frozen(**paths)
        with pytest.raises(RuntimeError, match="not frozen"):
            check_run_allowed({"seed": 42}, **paths)
        check_run_allowed({"seed": 1}, **paths)  # development seed


def test_the_test_set_is_closed_while_the_project_protocol_is_a_draft():
    if not freeze_problems():
        pytest.skip("protocol frozen")
    with pytest.raises(RuntimeError, match="not frozen"):
        load_test_examples("QA1")
