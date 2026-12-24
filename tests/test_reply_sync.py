from datetime import datetime, timedelta, timezone

from engine.contracts import AccountSnapshot, Dataset, Observation, Post
from engine.datasets import read_import
from engine.reply_sync import reply_sync_summary

START = datetime(2026, 12, 1, tzinfo=timezone.utc)


def dataset(replies):
    """replies: (author, thread, offset seconds[, targets])"""
    posts = [
        Post(platform="threads", external_post_id=str(i), author_id=r[0], thread_id=r[1],
             created_at=START + timedelta(seconds=r[2]), is_reply=True,
             targets=r[3] if len(r) > 3 else None)
        for i, r in enumerate(replies)
    ]
    return Dataset(
        accounts=[AccountSnapshot(platform="threads", external_user_id=a) for a in sorted({r[0] for r in replies})],
        posts=posts,
        observation=Observation(start=START, end=START + timedelta(days=30), source="file_import"),
    )


def test_three_threads_within_window_make_a_pair_and_transitive_cluster():
    replies = [("a", f"t{i}", i * 9000) for i in range(6)]
    replies += [("b", f"t{i}", i * 9000 + 300) for i in range(3)]
    replies += [("c", f"t{i}", i * 9000 - 60) for i in range(3, 6)]
    summary = reply_sync_summary(dataset(replies))
    assert [(p["a"], p["b"], len(p["threads"])) for p in summary["pairs"]] == [
        ("threads:a", "threads:b", 3), ("threads:a", "threads:c", 3)]
    assert summary["clusters"] == [["threads:a", "threads:b", "threads:c"]]


def test_two_threads_late_replies_and_repeats_in_one_thread_are_not_enough():
    two = [(who, f"t{i}", i * 9000) for i in range(2) for who in "ab"]
    late = [("a", "t2", 90000), ("b", "t2", 90301)]
    repeats = [(who, "t0", 10 * k) for k in range(5) for who in "ab"]
    assert reply_sync_summary(dataset(two + late + repeats))["pairs"] == []


def test_conversation_between_accounts_is_ignored():
    replies = [("a", f"t{i}", i * 9000) for i in range(4)]
    replies += [("b", f"t{i}", i * 9000 + 30, ["a"]) for i in range(4)]
    assert reply_sync_summary(dataset(replies))["pairs"] == []


def test_pair_limit_is_reported():
    replies = [(who, f"t{i}", i * 9000) for i in range(4) for who in "ab"]
    assert reply_sync_summary(dataset(replies), max_pairs=1)["truncated"] is True


def test_row_import_keeps_thread_and_missing_thread_stays_unknown():
    csv = "author_id,post_id,created_at,is_reply,root_post_id\nu1,1,2026-12-01T00:00:00Z,true,r1\nu2,2,2026-12-01T00:01:00Z,true,\n"
    data = read_import(csv, "csv")
    assert [p.thread_id for p in data.posts] == ["r1", None]
    assert reply_sync_summary(data)["threads_observed"] == 1


def test_signal_warns_but_does_not_change_queue():
    from engine.inference import analyze_dataset

    class NoModel:
        bundle = None

        def status(self):
            return {"status": "model_not_ready", "model_version": None}

    result = analyze_dataset(dataset([(w, f"t{i}", i * 9000) for i in range(3) for w in "ab"]), NoModel())
    assert len(result["reply_sync"]["pairs"]) == 1
    for row in result["results"]:
        assert "reply_sync" in row["warnings"] and row["queue"] == "not_scored" and row["score"] is None
