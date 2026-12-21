import json
from io import BytesIO

import pytest
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from openpyxl import Workbook, load_workbook
from sklearn.metrics import cohen_kappa_score

from core.models import CoordinatorSession, LabelingBatch
from engine.labeling import (
    CANONICAL_LABELS,
    LABEL_BOT,
    LABEL_HUMAN,
    LABEL_UNCERTAIN,
    cohen_kappa,
    compare_with_llm,
    compute_agreement,
    evaluate_detection_model,
    export_done_workbook,
    generate_demo_labeling_package,
    parse_coordinator_key,
    parse_reviewer_workbook,
    resolve_final_labels,
)
from scripts.labeling_eval import main as eval_cli_main


def _custom_workbook_bytes() -> bytes:
    """Custom workbook with top title row, HYPERLINK formula, and English/mixed aliases."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Разметка профилей"
    ws.append(["Пилот Threads — слепая разметка"])
    ws.append(["Код", "Ник", "Метка", "Обоснование", "Подписчики"])
    ws.append(["R001", "alpha_user", "Бот", "Автоответы", 12])
    ws.append(["R002", "beta_user", "human", "Личный опыт", 340])
    ws.append(["R021", "gamma_user", "", "", 55])

    ws_mat = wb.create_sheet("Материалы")
    ws_mat.append(["Профиль", "Источник", "Публикация, UTC", "Текст публикации", "В Threads"])
    ws_mat.append(
        [
            "R001",
            "ветка 1",
            "2026-12-10T10:00:00Z",
            "Скидка по ссылке!",
            '=HYPERLINK("https://www.threads.net/@alpha_user/post/1", "Открыть")',
        ]
    )
    ws_mat.append(
        [
            "R002",
            "ветка 2",
            "2026-12-10T11:00:00Z",
            "Отличный совет по ремонту",
            "javascript:alert(1)",
        ]
    )

    ws_inst = wb.create_sheet("Инструкция")
    ws_inst.append(["x", "Как размечать профили"])
    ws_inst.append(["Инструкция"])
    ws_inst.append(["Правило 1", "Смотрим на связность ответов"])

    out = BytesIO()
    wb.save(out)
    return out.getvalue()


def test_parse_custom_workbook_hyperlink_and_roundtrip_export():
    raw = _custom_workbook_bytes()
    wb = parse_reviewer_workbook(raw)
    assert [i.code for i in wb.items] == ["R001", "R002", "R021"]
    assert wb.items[0].is_calibration is True
    assert wb.items[2].is_calibration is False
    assert wb.items[0].label == LABEL_BOT
    assert wb.items[1].label == LABEL_HUMAN
    assert wb.items[0].materials[0].url == "https://www.threads.net/@alpha_user/post/1"
    assert wb.items[0].materials[0].link_label == "Открыть"
    assert wb.items[0].materials[0].created_at == "2026-12-10T10:00:00Z"
    assert wb.items[0].materials[0].post_type == "ветка 1"
    assert wb.instructions == [
        "Как размечать профили",
        "Правило 1 — Смотрим на связность ответов",
    ]

    done_bytes = export_done_workbook(raw, {"R021": (LABEL_UNCERTAIN, "Мало постов")})
    reparsed = parse_reviewer_workbook(done_bytes)
    by_code = {i.code: i for i in reparsed.items}
    assert by_code["R001"].label == LABEL_BOT
    assert by_code["R021"].label == LABEL_UNCERTAIN
    assert by_code["R021"].reason == "Мало постов"
    # Verify non-target columns and formula hyperlinks survived untouched.
    raw_wb = load_workbook(BytesIO(done_bytes), data_only=False)
    assert raw_wb["Материалы"].cell(2, 5).value.startswith("=HYPERLINK(")
    assert raw_wb["Разметка профилей"].cell(5, 5).value == 55


def test_cohen_kappa_matches_sklearn():
    a = [LABEL_BOT, LABEL_HUMAN, LABEL_BOT, LABEL_UNCERTAIN, LABEL_HUMAN, LABEL_BOT]
    b = [LABEL_BOT, LABEL_HUMAN, LABEL_UNCERTAIN, LABEL_UNCERTAIN, LABEL_HUMAN, LABEL_HUMAN]
    expected = cohen_kappa_score(a, b, labels=list(CANONICAL_LABELS))
    assert cohen_kappa(a, b, CANONICAL_LABELS) == pytest.approx(expected)
    assert cohen_kappa([LABEL_BOT, LABEL_BOT], [LABEL_BOT, LABEL_BOT], CANONICAL_LABELS) is None
    assert cohen_kappa([], [], CANONICAL_LABELS) is None


def test_fast_auc_helpers_match_sklearn_with_ties():
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score

    from engine.labeling import _fast_pr_auc, _fast_roc_auc

    y = np.array([1, 0, 1, 1, 0, 0, 1, 0], dtype=int)
    scores = np.array([0.9, 0.8, 0.8, 0.5, 0.5, 0.5, 0.2, 0.1], dtype=float)
    assert _fast_roc_auc(y, scores) == pytest.approx(roc_auc_score(y, scores))
    assert _fast_pr_auc(y, scores) == pytest.approx(average_precision_score(y, scores))


def test_coordinator_pipeline_agreement_llm_and_stratified_metrics(tmp_path):
    pkg = generate_demo_labeling_package(n_items=40, seed=42, prefill_done=True)
    wb1 = parse_reviewer_workbook(pkg["reviewer-1.xlsx"])
    wb2 = parse_reviewer_workbook(pkg["reviewer-2.xlsx"])
    wb_llm = parse_reviewer_workbook(pkg["llm-annotator.xlsx"])
    key = parse_coordinator_key(pkg["coordinator-key.json"])

    r1 = {i.code: i for i in wb1.items}
    r2 = {i.code: i for i in wb2.items}
    agreement = compute_agreement(r1, r2)
    assert agreement["calibration"]["both_labeled"] == 20
    assert agreement["main"]["both_labeled"] == 20
    assert agreement["disagreement_count"] == 3
    assert agreement["all"]["kappa_3class"] is not None

    adj = {"R4": {"label": LABEL_BOT, "reason": "Подтверждённый бот"}}
    final_labels = resolve_final_labels(r1, r2, adj)
    assert final_labels["R004"]["source"] == "adjudicated"
    assert final_labels["R004"]["label"] == LABEL_BOT

    llm_cmp = compare_with_llm(final_labels, {i.code: i for i in wb_llm.items})
    assert llm_cmp["n_compared"] == 38  # 2 unresolved disagreements without adjudication
    assert 0 <= llm_cmp["kappa_bot_vs_rest"] <= 1

    with pytest.raises(ValueError, match="итоговой"):
        evaluate_detection_model(final_labels, key)
    for code in ("R015", "R025"):
        adj[code] = {"label": r1[code].label, "reason": "Проверено"}
    final_labels = resolve_final_labels(r1, r2, adj)
    model_eval = evaluate_detection_model(final_labels, key, r1_items=r1, n_bootstrap=100, seed=42)
    assert model_eval["definitive"]["precision_priority"] >= 0.70
    assert model_eval["target_precision_met"] is True
    assert model_eval["population_weighted"] is not None
    lo, hi = model_eval["bootstrap_95_ci"]["roc_auc"]
    assert lo <= model_eval["definitive"]["roc_auc"] <= hi

    # Test alternative list-based coordinator-key.json schema
    list_key = parse_coordinator_key(
        json.dumps([{"code": "R1", "stratum": "priority", "model_score": 0.9, "handle": "u1"}])
    )
    assert "R001" in list_key.entries and list_key.entries["R001"].queue == "priority"

    # Test real pilot coordinator-key.json schema (model, sampling.population_by_decision, review_id, model_decision)
    pilot_key = parse_coordinator_key(
        json.dumps(
            {
                "model": {"status": "ready", "model_version": "profile-review-v2"},
                "sampling": {
                    "population_by_decision": {"standard_review": 1594, "priority_review": 698}
                },
                "records": [
                    {
                        "review_id": "R001",
                        "external_user_id": "101",
                        "model_decision": "standard_review",
                        "score": 0.21,
                        "threshold": 0.4543,
                    },
                    {
                        "review_id": "R002",
                        "external_user_id": "102",
                        "model_decision": "priority_review",
                        "score": 0.82,
                        "threshold": 0.4543,
                    },
                ],
            }
        )
    )
    assert pilot_key.model_version == "profile-review-v2"
    assert pilot_key.threshold == pytest.approx(0.4543)
    assert (pilot_key.population_priority, pilot_key.population_standard) == (698, 1594)
    assert pilot_key.entries["R001"].queue == "standard"
    assert pilot_key.entries["R002"].queue == "priority"

    # End-to-end CLI smoke test
    for name, content in pkg.items():
        (tmp_path / name).write_bytes(content)
    with pytest.raises(SystemExit):
        eval_cli_main(["--r1", str(tmp_path / "reviewer-1.xlsx"), "--r2", str(tmp_path / "reviewer-2.xlsx"),
                       "--key", str(tmp_path / "coordinator-key.json")])
    (tmp_path / "adj.json").write_text(json.dumps(adj))
    out_json = tmp_path / "report.json"
    out_md = tmp_path / "report.md"
    eval_cli_main(
        [
            "--r1", str(tmp_path / "reviewer-1.xlsx"),
            "--r2", str(tmp_path / "reviewer-2.xlsx"),
            "--llm", str(tmp_path / "llm-annotator.xlsx"),
            "--key", str(tmp_path / "coordinator-key.json"),
            "--adjudicated", str(tmp_path / "adj.json"),
            "--bootstrap", "100",
            "--output-json", str(out_json),
            "--output-md", str(out_md),
        ]
    )
    parsed_json = json.loads(out_json.read_text(encoding="utf-8"))
    assert "model_evaluation" in parsed_json
    assert "Согласованность разметчиков" in out_md.read_text(encoding="utf-8")


@pytest.mark.django_db
def test_blind_labeling_and_coordinator_django_workflow_and_isolation(client):
    user_model = get_user_model()
    alice = user_model.objects.create_user("alice", password="pw")
    bob = user_model.objects.create_user("bob", password="pw")

    assert client.get("/engine/labeling/").status_code == 302
    client.force_login(alice)
    assert client.get("/engine/labeling/").status_code == 200

    # Upload custom workbook containing a javascript: XSS link to verify sanitization.
    raw = _custom_workbook_bytes()
    upload = SimpleUploadedFile("reviewer-1.xlsx", raw)
    resp = client.post("/engine/labeling/upload/", {"title": "Партия 1", "workbook": upload})
    assert resp.status_code == 302
    batch = LabelingBatch.objects.get(owner=alice)
    item = batch.items.get(code="R002")
    assert item.materials[0]["url"] == ""  # javascript: stripped

    # Blind page shows materials and instructions, never score/priority leakage.
    page = client.get(f"/engine/labeling/batches/{batch.pk}/?code=R021").content.decode()
    assert "Профиль R021" in page
    assert "priority_review" not in page
    assert "coordinator-key" not in page

    # Save label and jump to next item.
    r21 = batch.items.get(code="R021")
    save_resp = client.post(
        f"/engine/labeling/batches/{batch.pk}/items/{r21.pk}/",
        {"label": LABEL_BOT, "reason": "Одинаковые рекламные посты", "next": "1"},
    )
    assert save_resp.status_code == 302
    r21.refresh_from_db()
    assert r21.label == LABEL_BOT

    # Export reviewer-1-done.xlsx and confirm saved label is inside.
    export_resp = client.get(f"/engine/labeling/batches/{batch.pk}/export/")
    assert export_resp.status_code == 200
    assert 'filename="reviewer-1-done.xlsx"' in export_resp["Content-Disposition"]
    exported = parse_reviewer_workbook(export_resp.content)
    assert {i.code: i.label for i in exported.items}["R021"] == LABEL_BOT

    # Create demo coordinator session via UI endpoint.
    demo_resp = client.post("/engine/labeling/demo/", {"mode": "coordinator"})
    assert demo_resp.status_code == 302
    session = CoordinatorSession.objects.get(owner=alice)

    # Before key reveal, model metrics are hidden.
    coord_html = client.get(f"/engine/labeling/coordinator/{session.pk}/").content.decode()
    assert "Согласованность разметчиков" in coord_html
    assert "Раскрыть ключ" in coord_html
    assert "ROC-AUC" not in coord_html

    base = f"/engine/labeling/coordinator/{session.pk}/"
    client.post(base + "key/", {"action": "reveal"})
    client.post(base + "adjudicate/", {"code": "R004", "label": LABEL_BOT})
    session.refresh_from_db()
    assert not session.key_revealed and not session.adjudications
    blind = client.get(base + "export/json/").json()
    assert not blind.get("model_evaluation") and not blind.get("llm_comparison")
    for code in ("R015", "R025"):
        client.post(base + "adjudicate/", {"code": code, "label": LABEL_HUMAN, "reason": "Проверено"})

    client.post(
        f"/engine/labeling/coordinator/{session.pk}/adjudicate/",
        {"code": "R004", "label": LABEL_BOT, "reason": "Сверка: спам-ссылка"},
    )
    client.post(f"/engine/labeling/coordinator/{session.pk}/key/", {"action": "reveal"})
    revealed_html = client.get(f"/engine/labeling/coordinator/{session.pk}/").content.decode()
    assert "ROC-AUC" in revealed_html
    assert "PR-AUC" in revealed_html

    # Export reports (.md, .json, .xlsx).
    assert client.get(f"/engine/labeling/coordinator/{session.pk}/export/md/").status_code == 200
    json_rep = client.get(f"/engine/labeling/coordinator/{session.pk}/export/json/")
    assert json_rep.status_code == 200 and "model_evaluation" in json_rep.json()
    xlsx_rep = client.get(f"/engine/labeling/coordinator/{session.pk}/export/xlsx/")
    assert xlsx_rep.status_code == 200
    wb_out = load_workbook(BytesIO(xlsx_rep.content))
    assert "Итоговая разметка" in wb_out.sheetnames

    # Bad upload fails gracefully with flash error instead of 500.
    bad_upload = SimpleUploadedFile("bad.xlsx", b"not-an-xlsx")
    assert client.post("/engine/labeling/upload/", {"workbook": bad_upload}).status_code == 302

    # Tenant isolation: Bob cannot read or mutate Alice's batch or coordinator session.
    client.force_login(bob)
    assert client.get(f"/engine/labeling/batches/{batch.pk}/").status_code == 404
    assert client.post(
        f"/engine/labeling/batches/{batch.pk}/items/{r21.pk}/",
        {"label": LABEL_HUMAN},
    ).status_code == 404
    assert client.get(f"/engine/labeling/batches/{batch.pk}/export/").status_code == 404
    assert client.get(f"/engine/labeling/coordinator/{session.pk}/").status_code == 404
    assert client.post(
        f"/engine/labeling/coordinator/{session.pk}/adjudicate/",
        {"code": "R004", "label": LABEL_HUMAN},
    ).status_code == 404
    assert client.post(
        f"/engine/labeling/coordinator/{session.pk}/key/",
        {"action": "reveal"},
    ).status_code == 404
    assert client.get(f"/engine/labeling/coordinator/{session.pk}/export/json/").status_code == 404


def test_metrics_validate_codes_and_separate_score_from_queue():
    row = {"code": "R1", "queue": "priority", "score": 0.2, "threshold": 0.5}
    with pytest.raises(ValueError, match="Повторяющийся"):
        parse_coordinator_key([row, dict(row, code="R001")])
    with pytest.raises(ValueError, match="Неконечное"):
        parse_coordinator_key([dict(row, score="nan")])
    key = parse_coordinator_key([row])
    with pytest.raises(ValueError, match="не совпадают"):
        evaluate_detection_model({"R002": LABEL_HUMAN}, key)
    report = evaluate_detection_model({"R001": LABEL_HUMAN}, key)
    assert report["definitive"]["fp"] == 1
    assert report["definitive"]["recall_priority"] is None
    assert report["score_threshold"]["tn"] == 1
    assert report["score_threshold"]["precision_priority"] is None


def test_full_size_synthetic_pilot():
    from sklearn.metrics import average_precision_score, precision_score, recall_score, roc_auc_score
    from engine.labeling import validate_review

    pkg = generate_demo_labeling_package(n_items=200, prefill_done=True)
    r1, r2, llm = [
        {row.code: row for row in parse_reviewer_workbook(pkg[name + ".xlsx"]).items}
        for name in ("reviewer-1", "reviewer-2", "llm-annotator")
    ]
    key = parse_coordinator_key(pkg["coordinator-key.json"])
    agreement = compute_agreement(r1, r2)
    assert agreement["main"]["both_labeled"] == 180
    assert agreement["calibration"]["both_labeled"] == 20
    adj = {c: {"label": r1[c].label, "reason": "Synthetic"} for c in r1 if r1[c].label != r2[c].label}
    final = resolve_final_labels(r1, r2, adj)
    validate_review(r1, r2, final, llm=llm, key=key)
    assert compare_with_llm(final, llm)["n_compared"] == 200
    report = evaluate_detection_model(final, key)
    assert report["total_resolved"] == 200
    codes = [c for c in r1 if r1[c].label != LABEL_UNCERTAIN]
    y = [int(r1[c].label == LABEL_BOT) for c in codes]
    scores = [key.entries[c].score for c in codes]
    decisions = [int(key.entries[c].queue == "priority") for c in codes]
    metrics = report["definitive"]
    assert metrics["precision_priority"] == pytest.approx(precision_score(y, decisions))
    assert metrics["recall_priority"] == pytest.approx(recall_score(y, decisions))
    assert metrics["roc_auc"] == pytest.approx(roc_auc_score(y, scores))
    assert metrics["pr_auc"] == pytest.approx(average_precision_score(y, scores))
    assert all(report["bootstrap_95_ci"].values())
    with pytest.raises(ValueError, match="кодов"):
        validate_review(r1, {}, final)
    with pytest.raises(ValueError, match="языковой"):
        validate_review(r1, r2, final, llm={})
