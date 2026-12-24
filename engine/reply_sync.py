"""Accounts that repeatedly reply next to each other in the same threads.

A supplementary signal for review: it says nothing about automation or payment.
The defaults were chosen on one observed case, see docs/reports/2026-12-24-threads-reply-sync.md.
"""

from collections import defaultdict


def reply_sync_summary(data, window_s=300, min_threads=3, max_pairs=1_000_000):
    threads = defaultdict(list)
    for post in data.posts:
        if post.is_reply and post.thread_id:
            threads[post.platform, post.thread_id].append(post)
    shared = defaultdict(set)
    seen = 0
    truncated = False
    for thread, posts in threads.items():
        posts.sort(key=lambda p: (p.created_at, p.external_post_id))
        # People answering each other are close in time because they are talking.
        talking = {(p.author_id, target) for p in posts for target in p.targets or []}
        for i, first in enumerate(posts):
            for second in posts[i + 1:]:
                if (second.created_at - first.created_at).total_seconds() > window_s:
                    break
                if seen >= max_pairs:
                    truncated = True
                    break
                seen += 1
                a, b = sorted((first.author_id, second.author_id))
                if a != b and (a, b) not in talking and (b, a) not in talking:
                    shared[first.platform, a, b].add(thread[1])
            if truncated:
                break
        if truncated:
            break
    pairs = [
        {"a": f"{platform}:{a}", "b": f"{platform}:{b}", "threads": sorted(ids)}
        for (platform, a, b), ids in sorted(shared.items()) if len(ids) >= min_threads
    ]
    partners = defaultdict(set)
    for pair in pairs:
        partners[pair["a"]].add(pair["b"])
        partners[pair["b"]].add(pair["a"])
    clusters, visited = [], set()
    for start in sorted(partners):
        if start in visited:
            continue
        members, stack = set(), [start]
        while stack:
            key = stack.pop()
            if key not in members:
                members.add(key)
                stack.extend(partners[key] - members)
        visited |= members
        clusters.append(sorted(members))
    return {
        "pairs": pairs,
        "clusters": clusters,
        "threads_observed": len(threads),
        "window_s": window_s,
        "min_threads": min_threads,
        "truncated": truncated,
        "note": "coordination_is_not_bot_probability",
    }
