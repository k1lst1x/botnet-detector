"""Check the reply-sync signal on collected Threads archives; prints aggregates only, no account names.

python -m scripts.threads_reply_sync_eval ARCHIVE.zip ... --evidence evidence.csv --labels labels.xlsx --model model.joblib
"""

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime
import json
from pathlib import Path
import random
from zipfile import ZipFile

from engine.contracts import AccountSnapshot, Dataset, Observation, Post
from engine.reply_sync import reply_sync_summary


def rows(archives, member):
    for path in archives:
        with ZipFile(path) as archive:
            for name in archive.namelist():
                if name.endswith(f"/{member}.jsonl"):
                    with archive.open(name) as stream:
                        yield from (json.loads(line) for line in stream if line.strip())


def load(archives):
    accounts, posts = {}, {}
    for r in rows(archives, "accounts"):
        if r["user_id"] not in accounts or r["followers"] is not None:
            accounts[r["user_id"]] = r
    for r in rows(archives, "posts"):
        if not r["created_at"] or datetime.fromisoformat(r["created_at"]) > datetime.fromisoformat(r["collected_at"]):
            continue
        if r["post_id"] not in posts or r["group"] == "main":
            posts[r["post_id"]] = r
    snapshots = [AccountSnapshot(
        platform="threads", external_user_id=u, username=r["username"], collected_at=r["collected_at"],
        followers=r["followers"], biography=r["biography"], display_name=r["display_name"],
        is_verified=r["is_verified"], avatar_default=r["avatar_default"],
        has_avatar=None if r["avatar_default"] is None else not r["avatar_default"],
    ) for u, r in sorted(accounts.items())]
    out = [Post(
        platform="threads", external_post_id=r["post_id"], author_id=r["author_id"], created_at=r["created_at"],
        text=r["text"], is_reply=r["post_type"] == "reply", urls=r["urls"], thread_id=r["root_post_id"],
        targets=[str(r["parent_author_id"])] if r["parent_author_id"] else None,
    ) for r in posts.values() if r["author_id"] in accounts]
    return snapshots, out


def dataset(accounts, posts):
    times = [p.created_at for p in posts]
    return Dataset(accounts=accounts, posts=posts,
                   observation=Observation(start=min(times), end=max(times), source="file_import"))


def shuffled(posts, rng):
    """Same people in the same threads, reply times exchanged inside each thread."""
    groups = defaultdict(list)
    for p in posts:
        if p.is_reply and p.thread_id:
            groups[p.thread_id].append(p)
    out = []
    for group in groups.values():
        times = [p.created_at for p in group]
        rng.shuffle(times)
        out += [p.model_copy(update={"created_at": t}) for p, t in zip(group, times, strict=True)]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archives", type=Path, nargs="+")
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--shuffles", type=int, default=20)
    args = parser.parse_args()
    accounts, posts = load(args.archives)
    replies = [p for p in posts if p.is_reply]
    data = dataset(accounts, posts)
    report = {"accounts": len(accounts), "posts": len(posts), "threads": len({p.thread_id for p in replies})}
    rng = random.Random(5)
    nulls = [dataset(accounts, shuffled(posts, rng)) for _ in range(args.shuffles)]
    for k in (2, 3):
        chance = [len(reply_sync_summary(d, min_threads=k)["pairs"]) for d in nulls]
        report[f"pairs_min_{k}"] = {"observed": len(reply_sync_summary(data, min_threads=k)["pairs"]),
                                    "chance_mean": sum(chance) / len(chance), "chance_max": max(chance)}
    if args.evidence:
        with args.evidence.open(encoding="utf-8") as stream:
            case = [Post(platform="threads", external_post_id=f"case-{r['reply_id']}", author_id=f"case:{r['account']}",
                         created_at=r["time_utc"] + "Z", is_reply=True, thread_id=r["target_post"])
                    for r in csv.DictReader(stream)]
        members = sorted({p.author_id for p in case})
        mixed = dataset(accounts + [AccountSnapshot(platform="threads", external_user_id=m) for m in members], posts + case)
        clusters = reply_sync_summary(mixed)["clusters"]
        report["known_case"] = {"members": len(members), "clusters": len(clusters),
                                "found": sum(k.startswith("threads:case:") for c in clusters for k in c),
                                "others": sum(not k.startswith("threads:case:") for c in clusters for k in c)}
    if args.model:
        from engine.inference import analyze_dataset
        from engine.model import ModelService
        result = analyze_dataset(data, ModelService(args.model))
        report["queue"] = Counter(r["queue"] for r in result["results"])
        report["groups"] = {"all": len(result["groups"]["groups"]), "flagged": sum(g["flagged"] for g in result["groups"]["groups"])}
        report["reply_sync_accounts"] = sum("reply_sync" in r["warnings"] for r in result["results"])
        if args.labels:
            from openpyxl import load_workbook
            from sklearn.metrics import roc_auc_score
            sheet = load_workbook(args.labels, read_only=True)["Все аккаунты"]
            kind = {r[0]: r[3] for r in sheet.iter_rows(min_row=2, values_only=True)}
            scored = [(kind.get(r["username"]), r["score"], r["queue"]) for r in result["results"] if r["score"] is not None]
            suspect = [x for x in scored if x[0] in ("Возможный заказной автор", "Автоматический бот")]
            normal = [x for x in scored if x[0] == "Независимый автор"]
            report["profile_model_vs_provisional_llm_labels"] = {
                "suspect": len(suspect), "independent": len(normal),
                "roc_auc": roc_auc_score([1] * len(suspect) + [0] * len(normal), [x[1] for x in suspect + normal]),
                "priority_suspect": sum(x[2] == "priority" for x in suspect),
                "priority_independent": sum(x[2] == "priority" for x in normal)}
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
