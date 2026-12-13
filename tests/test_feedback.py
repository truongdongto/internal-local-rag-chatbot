"""Feedback store: persistence, latest rating per answer, agreement with the LLM judge."""

import pytest

from pipeline.feedback import FeedbackStore


def test_add_load_and_latest_rating_wins(tmp_path):
    store = FeedbackStore(str(tmp_path / "sub" / "feedback.jsonl"))
    store.add({"response_id": "r1", "rating": "up", "question": "q1", "model": "gen"})
    store.add({"response_id": "r1", "rating": "down", "reason": "Incorrect", "question": "q1", "model": "gen"})
    store.add({"response_id": "r2", "rating": "up", "question": "q2", "model": "gen"})
    store.add({"response_id": "r3", "rating": "down", "question": "q3", "model": "other"})
    store.add({"response_id": "r3", "rating": "cleared", "question": "q3"})  # un-clicked -> not counted

    records = FeedbackStore(str(tmp_path / "sub" / "feedback.jsonl")).load()  # survives a restart
    assert len(records) == 5 and all(r["feedback_id"] and r["created_at"] for r in records)
    summary = FeedbackStore.summarize(records)
    assert summary["ratings"] == 2 and summary["up"] == 1 and summary["down"] == 1 and summary["satisfaction"] == 0.5
    assert summary["reasons"] == {"Incorrect": 1}
    assert summary["by_model"] == {"?:gen": {"up": 1, "down": 1}}
    assert summary["clicks_logged"] == 5


def test_judge_agreement(tmp_path):
    store = FeedbackStore(str(tmp_path / "f.jsonl"))
    store.add({"response_id": "a", "rating": "up", "judge": {"verdict": "pass"}})
    store.add({"response_id": "b", "rating": "down", "judge": {"verdict": "pass"}})  # judge too lenient
    store.add({"response_id": "c", "rating": "down", "judge": {"verdict": "fail"}})
    store.add({"response_id": "d", "rating": "up"})  # not judged
    agreement = store.recent()["summary"]["judge_agreement"]
    assert agreement == {"compared": 3, "agreement_rate": 0.667, "judge_pass_user_down": 1, "judge_fail_user_up": 0}


def test_invalid_rating_and_malformed_lines(tmp_path):
    path = tmp_path / "f.jsonl"
    store = FeedbackStore(str(path))
    with pytest.raises(ValueError):
        store.add({"rating": "meh"})
    store.add({"rating": "up", "question": "q"})
    with open(path, "a", encoding="utf-8") as fh:
        fh.write("{broken\n\n")
    assert len(store.load()) == 1
    assert FeedbackStore(str(tmp_path / "missing.jsonl")).recent() == {
        "summary": FeedbackStore.summarize([]), "items": []
    }
