"""Приёмочные тесты по docs/SPEC.md (чёрный ящик).

Ожидания взяты только из docs/SPEC.md, MVP_HANDOFF.md, docs/features.md и docs/MODELS.md.
Система проверяется через внутренний HTTP API (раздел 3.5) и страницы Django (раздел 3.4);
реализация не используется. Номера требований — в именах тестов.

Требования со статусом 🟡 в спеке оформлены как xfail(strict=True): тест начнёт проходить,
когда требование будет выполнено, и тогда xfail нужно снять.
"""

import hashlib
import json
import random
import re
import shutil
import string
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from service.app import create_app
from service.settings import Settings
from service.worker import execute_job

ROOT = Path(__file__).resolve().parents[1]
T0 = datetime(2026, 11, 1, 12, 0, tzinfo=timezone.utc)
KEY = "spec-secret"


# --- модели: только с контрольной суммой из docs/MODELS.md (SPEC N-6) -------------------


def trusted_model(name):
    path = ROOT / "media" / "models" / name / "model.joblib"
    if not path.exists():
        return None
    table = (ROOT / "docs" / "MODELS.md").read_text(encoding="utf-8")
    row = re.search(rf"`{re.escape(name)}/`.*?`([0-9a-f]{{64}})`", table)
    if not row or hashlib.sha256(path.read_bytes()).hexdigest() != row.group(1):
        return None
    return path


PROFILE_MODEL = trusted_model("review-profile-v2")
CRESCI_MODEL = trusted_model("cresci-account-v2")
needs_profile = pytest.mark.skipif(PROFILE_MODEL is None, reason="нет проверенной review-profile-v2")
needs_cresci = pytest.mark.skipif(CRESCI_MODEL is None, reason="нет проверенной cresci-account-v2")


# --- обвязка API ---------------------------------------------------------------------------


class Api:
    def __init__(self, tmp_path, model=None):
        self.settings = Settings(
            database_url=f"sqlite:///{tmp_path}/jobs.sqlite3",
            api_key=KEY,
            model_path=model or tmp_path / "absent.joblib",
        )
        self.client = TestClient(create_app(self.settings, dispatcher=lambda _: None))
        self.n = 0

    def headers(self, tenant="user:1", key=None):
        self.n += 1
        return {"Authorization": f"Bearer {KEY}", "X-Tenant-ID": tenant,
                "Idempotency-Key": key or f"k{self.n}"}

    def submit(self, path, payload, tenant="user:1", key=None):
        r = self.client.post(path, json=payload, headers=self.headers(tenant, key))
        assert r.status_code == 202, r.text
        job = r.json()["job_id"]
        execute_job(job, self.settings)
        return job

    def job(self, job, tenant="user:1"):
        return self.client.get(f"/v1/jobs/{job}", headers=self.headers(tenant))

    def imported(self, fmt, content):
        job = self.submit("/v1/imports", {"format": fmt, "content": content})
        return job, self.job(job).json()

    def analyze(self, dataset):
        job, state = self.imported("json", json.dumps(dataset))
        assert state["status"] == "completed", state
        analysis = self.submit("/v1/analyses", {"source_job_id": job})
        r = self.client.get(f"/v1/analyses/{analysis}", headers=self.headers())
        assert r.status_code == 200, r.text
        return r.json()


def by_id(result):
    return {row["external_user_id"]: row for row in result["results"]}


# --- построение наборов ---------------------------------------------------------------------


def words(rng, n=6):
    return " ".join("".join(rng.choice(string.ascii_lowercase) for _ in range(7)) for _ in range(n))


def account(uid, **kw):
    base = {"platform": "threads", "external_user_id": uid, "username": uid,
            "display_name": f"Name {uid}", "followers": 150, "following": 90,
            "biography": "Люблю горы и кофе", "has_avatar": True,
            "collected_at": (T0 + timedelta(days=30)).isoformat()}
    base.update(kw)
    return base


def post(uid, i, text, minutes=None, **kw):
    when = T0 + timedelta(minutes=minutes if minutes is not None else i * 97 + hash(uid) % 50)
    p = {"platform": "threads", "external_post_id": f"{uid}-{i}", "author_id": uid,
         "created_at": when.isoformat(), "text": text}
    p.update(kw)
    return p


def dataset(accounts, posts, complete=False, start=T0 - timedelta(days=1), end=T0 + timedelta(days=29)):
    return {"schema_version": "1", "accounts": accounts, "posts": posts,
            "observation": {"start": start.isoformat(), "end": end.isoformat(),
                            "source": "spec-test", "complete": complete}}


def background(n=40, seed=1, posts_each=6, extra=None):
    """Обычные аккаунты: у каждого свои тексты, ссылки и хэштеги."""
    rng = random.Random(seed)
    accounts, posts = [], []
    for a in range(n):
        uid = f"genuine{a:03d}"
        accounts.append(account(uid))
        for i in range(posts_each):
            tag = "".join(rng.choice(string.ascii_lowercase) for _ in range(8))
            text = f"{words(rng)} #{tag} https://site{a}.example/{rng.randrange(10**6)}"
            if extra:
                text += " " + extra
            posts.append(post(uid, i, text))
    return accounts, posts


def campaign(prefix, n, texts, posts_kw=None, minutes=None):
    """n аккаунтов публикуют один и тот же набор текстов."""
    accounts, posts = [], []
    for a in range(n):
        uid = f"{prefix}{a:02d}"
        accounts.append(account(uid))
        for i, text in enumerate(texts):
            posts.append(post(uid, i, text, minutes=None if minutes is None else minutes[i],
                              **(posts_kw or {})))
    return accounts, posts


PROMO = [  # общие объекты: 3 текста, 3 хэштега, 2 ссылки, 1 адресат
    "Скидка на курс только сегодня #sale #promo #deal https://promo.example/offer @brandshop",
    "Успей купить курс, места заканчиваются #sale #promo https://promo.example/join",
    "Лучший курс года, отзывы по ссылке #deal #promo https://promo.example/offer",
]


def world(n_campaign, texts=PROMO, posts_kw=None, prefix="bot"):
    accounts, posts = background()
    ca, cp = campaign(prefix, n_campaign, texts, posts_kw)
    return dataset(accounts + ca, posts + cp)


def flagged_members(result):
    return {r["external_user_id"] for r in result["results"]
            if r.get("group") and r["group"].get("flagged")}


# === 3.1 Вход ================================================================================


def test_F1_imports_json_jsonl_and_csv(tmp_path):
    api = Api(tmp_path)
    csv = "author_id,post_id,created_at,text\na,p1,2026-11-01T10:00:00Z,привет\n"
    jsonl = json.dumps({"author_id": "a", "post_id": "p1",
                        "created_at": "2026-11-01T10:00:00Z", "text": "привет"})
    full = json.dumps(dataset([account("a")], [post("a", 0, "привет")]))
    for fmt, content in [("csv", csv), ("jsonl", jsonl), ("json", full)]:
        assert api.imported(fmt, content)[1]["status"] == "completed", fmt


def test_F2_content_over_8_mb_is_rejected(tmp_path):
    api = Api(tmp_path)
    r = api.client.post("/v1/imports", json={"format": "csv", "content": "x" * 8_000_001},
                        headers=api.headers())
    assert 400 <= r.status_code < 500


def test_F2_more_than_10000_accounts_fails(tmp_path):
    api = Api(tmp_path)
    data = dataset([account(f"u{i}") for i in range(10_001)], [])
    assert api.imported("json", json.dumps(data))[1]["status"] == "failed"


def test_F3_unknown_is_not_zero(tmp_path):
    api = Api(tmp_path)
    data = dataset([account("zero", followers=0), account("unknown", followers=None)],
                   [post("zero", 0, "текст"), post("unknown", 0, "текст")])
    rows = by_id(api.analyze(data))
    assert rows["zero"]["features"] != rows["unknown"]["features"]
    assert None in rows["unknown"]["features"].values()


def test_F4_username_without_platform_id_is_marked_unstable(tmp_path):
    api = Api(tmp_path)
    job, state = api.imported("csv", "username,post_id,created_at,text\n@Someone,p1,2026-11-01T10:00:00Z,hi\n")
    assert state["status"] == "completed"
    analysis = api.submit("/v1/analyses", {"source_job_id": job})
    row = api.client.get(f"/v1/analyses/{analysis}", headers=api.headers()).json()["results"][0]
    assert "unstable_author_identity" in row["warnings"]


def test_F5_incomplete_observation_is_reported(tmp_path):
    api = Api(tmp_path)
    row = api.analyze(dataset([account("a")], [post("a", 0, "hi")], complete=False))["results"][0]
    assert "partial_observation" in row["warnings"]
    assert row["coverage"]["complete"] is False


@pytest.mark.parametrize("csv", [
    "author_id,post_id,created_at,text\na,p1,not-a-date,hi\n",
    "post_id,created_at,text\np1,2026-11-01T10:00:00Z,hi\n",  # нет автора
])
def test_F6_unparsable_file_gives_failed_job(tmp_path, csv):
    assert Api(tmp_path).imported("csv", csv)[1]["status"] == "failed"


def test_F7_threads_collection_without_access_fails_cleanly(tmp_path):
    api = Api(tmp_path)
    job = api.submit("/v1/collections/threads", {"query": "выборы"})
    assert api.job(job).json()["status"] == "failed"


# === 3.2 Модель аккаунта ======================================================================


def test_F13_without_model_import_works_and_no_score(tmp_path):
    api = Api(tmp_path)
    row = api.analyze(dataset([account("a")], [post("a", 0, "hi")]))["results"][0]
    assert row["decision"] == "model_not_ready"
    assert row["score"] is None


def test_F13_incompatible_model_file(tmp_path):
    import joblib

    path = tmp_path / "bad.joblib"
    joblib.dump({"unexpected": True}, path)
    row = Api(tmp_path, model=path).analyze(dataset([account("a")], [post("a", 0, "hi")]))["results"][0]
    assert row["decision"] == "model_incompatible"
    assert row["score"] is None


@needs_profile
def test_F11_F14_F17_profile_model_scores_and_queues(tmp_path):
    api = Api(tmp_path, model=PROFILE_MODEL)
    current = api.client.get("/v1/models/current", headers=api.headers()).json()
    accounts, posts = background(n=15)
    for row in api.analyze(dataset(accounts, posts))["results"]:
        assert row["model_version"] and row["model_version"] in json.dumps(current)
        assert 0 <= row["score"] <= 1
        assert row["threshold"] == pytest.approx(0.4543, abs=1e-4)
        expected = "priority_review" if row["score"] >= row["threshold"] else "standard_review"
        assert row["decision"] == expected
        assert "uncalibrated_score" in row["warnings"]
        assert "threads_quality_unverified" in row["warnings"]


@needs_profile
def test_F15_explanation_names_five_features_with_their_values(tmp_path):
    api = Api(tmp_path, model=PROFILE_MODEL)
    row = api.analyze(dataset([account("a")], [post("a", 0, "hi")]))["results"][0]
    assert len(row["explanation"]) == 5
    for item in row["explanation"]:
        names = [v for v in item.values() if isinstance(v, str) and v in row["features"]]
        assert len(names) == 1, item
        assert row["features"][names[0]] in item.values()


PROFILE_FIELDS = ["followers", "biography", "username", "display_name"]


@needs_profile
@pytest.mark.parametrize("missing", PROFILE_FIELDS)
def test_F12_profile_model_scores_with_three_of_four_fields(tmp_path, missing):
    api = Api(tmp_path, model=PROFILE_MODEL)
    row = api.analyze(dataset([account("a", **{missing: None})], [post("a", 0, "hi")]))["results"][0]
    assert row["score"] is not None


@needs_profile
@pytest.mark.parametrize("missing", [("followers", "biography"), ("username", "display_name")])
def test_F12_profile_model_refuses_with_two_of_four_fields(tmp_path, missing):
    api = Api(tmp_path, model=PROFILE_MODEL)
    row = api.analyze(dataset([account("a", **dict.fromkeys(missing))], [post("a", 0, "hi")]))["results"][0]
    assert row["decision"] == "insufficient_data"
    assert row["score"] is None


@needs_cresci
@pytest.mark.parametrize("n_posts, scored", [(19, False), (25, True)])
def test_F12_behaviour_model_needs_20_posts(tmp_path, n_posts, scored):
    api = Api(tmp_path, model=CRESCI_MODEL)
    rng = random.Random(3)
    flags = {"is_reply": False, "is_repost": False, "is_quote": False, "has_media": False,
             "targets": [], "urls": []}
    posts = [post("a", i, words(rng), minutes=i * 300, **flags) for i in range(n_posts)]
    row = api.analyze(dataset([account("a")], posts, complete=True,
                              start=T0 - timedelta(days=1), end=T0 + timedelta(days=10)))["results"][0]
    assert (row["score"] is not None) is scored
    if not scored:
        assert row["decision"] == "insufficient_data"


TIME_FEATURES = ["posts_per_day", "interval_median_s", "hour_entropy", "active_day_ratio"]


@pytest.mark.parametrize("complete", [False, True])
def test_F16_time_features_only_from_complete_history(tmp_path, complete):
    api = Api(tmp_path)
    posts = [post("a", i, f"текст {i}", minutes=i * 180) for i in range(10)]
    row = api.analyze(dataset([account("a")], posts, complete=complete,
                              start=T0 - timedelta(days=1), end=T0 + timedelta(days=2)))["results"][0]
    values = [row["features"][f] for f in TIME_FEATURES]
    if complete:
        assert all(v is not None for v in values)
    else:
        assert all(v is None for v in values)


# === 3.3 Группы ===============================================================================


def test_F24_campaign_of_nine_is_flagged_and_nobody_else(tmp_path):
    result = Api(tmp_path).analyze(world(9))
    assert flagged_members(result) == {f"bot{a:02d}" for a in range(9)}


def test_F24_campaign_of_seven_is_not_flagged(tmp_path):
    assert flagged_members(Api(tmp_path).analyze(world(7))) == set()


def test_F24_campaign_of_eight_is_flagged(tmp_path):
    assert flagged_members(Api(tmp_path).analyze(world(8))) == {f"bot{a:02d}" for a in range(8)}


def test_F23_two_independent_campaigns_are_two_groups(tmp_path):
    accounts, posts = background()
    other = [t.replace("promo", "travel").replace("курс", "тур").replace("brandshop", "agency")
             for t in PROMO]
    for prefix, texts in [("bot", PROMO), ("tur", other)]:
        ca, cp = campaign(prefix, 9, texts)
        accounts, posts = accounts + ca, posts + cp
    rows = by_id(Api(tmp_path).analyze(dataset(accounts, posts)))
    groups = {p: {rows[f"{p}{a:02d}"]["group"]["group_id"] for a in range(9)} for p in ("bot", "tur")}
    assert len(groups["bot"]) == 1 and len(groups["tur"]) == 1
    assert groups["bot"] != groups["tur"]
    assert all(rows[f"{p}00"]["group"]["flagged"] for p in ("bot", "tur"))


def test_F22_four_shared_objects_are_not_enough(tmp_path):
    rng = random.Random(7)
    texts = [f"{words(rng)} #alpha #beta #gamma #delta" for _ in range(3)]
    accounts, posts = background()
    for a in range(10):  # у каждого свои тексты, общие только 4 хэштега
        uid = f"bot{a:02d}"
        accounts.append(account(uid))
        posts += [post(uid, i, f"{words(rng)} #alpha #beta #gamma #delta") for i in range(len(texts))]
    assert flagged_members(Api(tmp_path).analyze(dataset(accounts, posts))) == set()


def test_F21_object_shared_by_almost_everyone_is_ignored(tmp_path):
    accounts, posts = background(extra="#news #today #city #life #weekend #mood")
    assert flagged_members(Api(tmp_path).analyze(dataset(accounts, posts))) == set()


def test_F20_truncated_links_are_not_shared_objects(tmp_path):
    rng = random.Random(11)
    links = " ".join(f"http://t.co/{c}…" for c in "abcdefg")
    accounts, posts = background()
    for a in range(10):
        uid = f"bot{a:02d}"
        accounts.append(account(uid))
        posts += [post(uid, i, f"{words(rng)} {links}") for i in range(3)]
    assert flagged_members(Api(tmp_path).analyze(dataset(accounts, posts))) == set()


def test_F20_identical_reposts_are_not_text_objects(tmp_path):
    rng = random.Random(13)
    texts = [words(rng, 12) for _ in range(6)]  # одинаковые тексты без ссылок и хэштегов
    assert flagged_members(Api(tmp_path).analyze(world(10, texts, {"is_repost": True}))) == set()
    # Контроль: те же тексты как обычные публикации образуют отмеченную группу.
    (tmp_path / "own").mkdir()
    assert len(flagged_members(Api(tmp_path / "own").analyze(world(10, texts)))) == 10


@needs_profile
def test_F26_flagged_group_raises_queue_but_not_score(tmp_path):
    data = world(9)
    with_group = by_id(Api(tmp_path, model=PROFILE_MODEL).analyze(data))
    (tmp_path / "solo").mkdir()
    alone = dataset([a for a in data["accounts"] if a["external_user_id"] == "bot00"],
                    [p for p in data["posts"] if p["author_id"] == "bot00"])
    solo = Api(tmp_path / "solo", model=PROFILE_MODEL).analyze(alone)["results"][0]
    assert with_group["bot00"]["score"] == pytest.approx(solo["score"])

    members = [r for k, r in with_group.items() if k.startswith("bot")]
    standard = [r for k, r in with_group.items()
                if not k.startswith("bot") and r["decision"] == "standard_review"]
    priority = [r for r in with_group.values()
                if not r["external_user_id"].startswith("bot") and r["decision"] == "priority_review"]
    assert standard, "нужен хотя бы один обычный аккаунт в обычной очереди"
    member_queue = {r["queue"] for r in members}
    assert len(member_queue) == 1
    assert member_queue != {standard[0]["queue"]}
    if priority:
        assert member_queue == {priority[0]["queue"]}


def test_F27_time_alone_does_not_flag_group(tmp_path):
    """Спека: синхронность во времени в правило групп не входит."""
    rng = random.Random(17)
    accounts, posts = background()
    for a in range(10):
        uid = f"bot{a:02d}"
        accounts.append(account(uid))
        posts += [post(uid, i, words(rng), minutes=i * 60) for i in range(6)]
    assert flagged_members(Api(tmp_path).analyze(dataset(accounts, posts))) == set()


# === 3.5 API и 4 Нефункциональные ============================================================


def test_api_requires_key(tmp_path):
    api = Api(tmp_path)
    assert api.client.post("/v1/imports", json={"format": "csv", "content": "x"}).status_code == 401
    assert api.client.get("/health/live").status_code == 200


def test_api_idempotency_key_reuses_job(tmp_path):
    api = Api(tmp_path)
    payload = {"format": "csv", "content": "author_id,post_id,created_at,text\na,p,2026-11-01T00:00:00Z,x\n"}
    first = api.client.post("/v1/imports", json=payload, headers=api.headers(key="same")).json()["job_id"]
    again = api.client.post("/v1/imports", json=payload, headers=api.headers(key="same")).json()["job_id"]
    assert first == again


def test_N1_jobs_are_isolated_between_tenants(tmp_path):
    api = Api(tmp_path)
    job, _ = api.imported("json", json.dumps(dataset([account("a")], [post("a", 0, "x")])))
    assert api.job(job, tenant="user:2").status_code == 404
    analysis = api.client.post("/v1/analyses", json={"source_job_id": job},
                               headers=api.headers(tenant="user:2"))
    assert analysis.status_code in (403, 404, 422)


def test_N2_jobs_survive_api_restart(tmp_path):
    api = Api(tmp_path)
    job, _ = api.imported("json", json.dumps(dataset([account("a")], [post("a", 0, "x")])))
    restarted = TestClient(create_app(api.settings, dispatcher=lambda _: None))
    r = restarted.get(f"/v1/jobs/{job}", headers=api.headers())
    assert r.json()["status"] == "completed"


@needs_profile
def test_N6_model_with_unknown_checksum_is_refused(tmp_path):
    copy = tmp_path / "copy.joblib"
    shutil.copy(PROFILE_MODEL, copy)
    with copy.open("ab") as f:
        f.write(b"\0")  # другая контрольная сумма
    row = Api(tmp_path, model=copy).analyze(dataset([account("a")], [post("a", 0, "x")]))["results"][0]
    assert row["score"] is None
    assert row["decision"] == "model_incompatible"


def test_N6_untrusted_checksum_never_loads_pickle(tmp_path, monkeypatch):
    import joblib

    untrusted = tmp_path / "untrusted.joblib"
    untrusted.write_bytes(b"not-a-trusted-model")

    def fail_load(*_args, **_kwargs):
        raise AssertionError("joblib.load must not be called for untrusted checksums")

    monkeypatch.setattr(joblib, "load", fail_load)
    row = Api(tmp_path, model=untrusted).analyze(dataset([account("a")], [post("a", 0, "x")]))["results"][0]
    assert row["decision"] == "model_incompatible"
    assert row["score"] is None


# === 3.4 Интерфейс Django ======================================================================

PAGES = ["/engine/", "/engine/import/", "/engine/collect/", "/engine/accounts/", "/engine/groups/"]


@pytest.mark.django_db
@pytest.mark.parametrize("url", PAGES)
def test_F30_pages_require_login(client, url):
    r = client.get(url)
    assert r.status_code == 302 and "login" in r["Location"]


@pytest.mark.django_db
@pytest.mark.parametrize("url", ["/engine/", "/engine/accounts/", "/engine/groups/"])
def test_F30_pages_open_for_logged_in_user(client, url):
    from django.contrib.auth import get_user_model

    client.force_login(get_user_model().objects.create_user("alice"))
    assert client.get(url).status_code == 200


@pytest.mark.django_db
def test_F36_label_and_note_are_saved_and_scoped(client):
    from django.contrib.auth import get_user_model

    from core.models import EngineAccount

    User = get_user_model()
    alice, bob = User.objects.create_user("alice"), User.objects.create_user("bob")
    mine = EngineAccount.objects.create(owner=alice, platform="threads", external_user_id="a", username="a")
    theirs = EngineAccount.objects.create(owner=bob, platform="threads", external_user_id="b", username="b")
    client.force_login(alice)
    client.post(f"/engine/accounts/{mine.pk}/", {"label": "bot", "notes": "одинаковые тексты"})
    mine.refresh_from_db()
    assert (mine.label, mine.notes) == ("bot", "одинаковые тексты")
    client.post(f"/engine/accounts/{mine.pk}/", {"label": "probably"})
    mine.refresh_from_db()
    assert mine.label in ("bot", "human", "unknown")
    assert client.post(f"/engine/accounts/{theirs.pk}/", {"label": "bot"}).status_code == 404
