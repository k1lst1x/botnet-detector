"""Owner-scoped Django views for blind Threads labeling and coordinator evaluation."""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import asdict
from pathlib import Path
from urllib.parse import urlencode
from zipfile import BadZipFile

from django.contrib import messages
from django.contrib.auth.decorators import login_required
from django.db import transaction
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_POST
from openpyxl.utils.exceptions import InvalidFileException

from engine.labeling import (
    CANONICAL_LABELS,
    LABEL_BOT,
    LABEL_HUMAN,
    LABEL_UNCERTAIN,
    WorkbookItem,
    WorkbookMaterial,
    compare_with_llm,
    compute_agreement,
    evaluate_detection_model,
    export_adjudicated_workbook,
    export_done_workbook,
    generate_demo_labeling_package,
    normalize_code,
    normalize_label,
    parse_coordinator_key,
    parse_reviewer_workbook,
    render_evaluation_markdown,
    resolve_final_labels,
    validate_review,
)

from .models import CoordinatorSession, LabelingBatch, LabelingItem

MAX_UPLOAD_BYTES = 16_000_000


def _safe_http_url(value: str | None) -> str:
    url = (value or "").strip()
    if url.lower().startswith(("https://", "http://")):
        return url
    return ""


def _sanitize_materials(materials: list[WorkbookMaterial]) -> list[dict]:
    out = []
    for m in materials:
        item = asdict(m)
        item["url"] = _safe_http_url(item.get("url"))
        out.append(item)
    return out


def _sanitize_fields(fields: list[dict]) -> list[dict]:
    out = []
    for entry in fields:
        cleaned = {"key": entry.get("key", ""), "value": entry.get("value", "")}
        url = _safe_http_url(entry.get("url"))
        if url:
            cleaned["url"] = url
        out.append(cleaned)
    return out


def _done_filename(original_name: str, fallback: str = "reviewer-done.xlsx") -> str:
    stem = Path(original_name or "").stem
    stem = re.sub(r"-done$", "", stem, flags=re.IGNORECASE)
    ascii_stem = re.sub(r"[^A-Za-z0-9._-]+", "-", stem).strip("-._")
    if not ascii_stem:
        return fallback
    return f"{ascii_stem}-done.xlsx"


def _serialize_items(items: list[WorkbookItem]) -> list[dict]:
    return [
        {
            "row_order": item.row_order,
            "code": item.code,
            "is_calibration": item.is_calibration,
            "label": item.label,
            "reason": item.reason,
            "profile_fields": _sanitize_fields(item.profile_fields),
            "materials": _sanitize_materials(item.materials),
        }
        for item in items
    ]


def _deserialize_items(payload: list[dict]) -> dict[str, WorkbookItem]:
    out: dict[str, WorkbookItem] = {}
    for row in payload or []:
        mats = [WorkbookMaterial(**m) for m in row.get("materials") or []]
        item = WorkbookItem(
            row_order=int(row.get("row_order", len(out))),
            code=normalize_code(row["code"]),
            is_calibration=bool(row.get("is_calibration")),
            label=normalize_label(row.get("label", "")),
            reason=str(row.get("reason") or ""),
            profile_fields=list(row.get("profile_fields") or []),
            materials=mats,
        )
        out[item.code] = item
    return out


def _create_batch(owner, *, title: str, filename: str, raw_bytes: bytes) -> LabelingBatch:
    parsed = parse_reviewer_workbook(raw_bytes)
    with transaction.atomic():
        batch = LabelingBatch.objects.create(
            owner=owner,
            title=title[:200],
            filename=Path(filename).name[:200],
            source_xlsx=raw_bytes,
            instructions=parsed.instructions,
            label_choices=parsed.label_choices,
        )
        LabelingItem.objects.bulk_create(
            [
                LabelingItem(
                    batch=batch,
                    row_order=item.row_order,
                    code=item.code,
                    is_calibration=item.is_calibration,
                    label=item.label,
                    reason=item.reason,
                    profile_fields=_sanitize_fields(item.profile_fields),
                    materials=_sanitize_materials(item.materials),
                )
                for item in parsed.items
            ]
        )
    return batch


def _create_session(
    owner,
    *,
    title: str,
    r1_name: str,
    r1_bytes: bytes,
    r2_name: str,
    r2_bytes: bytes,
    llm_name: str = "",
    llm_bytes: bytes | None = None,
    key_name: str = "",
    key_bytes: bytes | None = None,
) -> CoordinatorSession:
    wb1 = parse_reviewer_workbook(r1_bytes)
    wb2 = parse_reviewer_workbook(r2_bytes)
    llm_payload = _serialize_items(parse_reviewer_workbook(llm_bytes).items) if llm_bytes else []
    key_payload = None
    if key_bytes:
        # Validate JSON structure immediately before storing.
        parse_coordinator_key(key_bytes)
        key_payload = json.loads(key_bytes.decode("utf-8-sig"))

    return CoordinatorSession.objects.create(
        owner=owner,
        title=title[:200],
        r1_filename=Path(r1_name).name[:200],
        r2_filename=Path(r2_name).name[:200],
        llm_filename=Path(llm_name).name[:200] if llm_name else "",
        key_filename=Path(key_name).name[:200] if key_name else "",
        r1_payload=_serialize_items(wb1.items),
        r2_payload=_serialize_items(wb2.items),
        llm_payload=llm_payload,
        key_payload=key_payload,
    )


def _read_upload(uploaded, *, max_bytes: int = MAX_UPLOAD_BYTES) -> bytes:
    if uploaded is None or uploaded.size == 0 or uploaded.size > max_bytes:
        raise ValueError("Выберите непустой файл размером до 16 МБ")
    return uploaded.read()


@login_required
def index(request):
    batches = []
    for batch in LabelingBatch.objects.filter(owner=request.user).prefetch_related("items")[:50]:
        items = list(batch.items.all())
        done = sum(1 for i in items if i.label)
        cal_items = [i for i in items if i.is_calibration]
        cal_done = sum(1 for i in cal_items if i.label)
        batches.append(
            {
                "obj": batch,
                "total": len(items),
                "done": done,
                "cal_total": len(cal_items),
                "cal_done": cal_done,
                "export_name": _done_filename(batch.filename),
            }
        )
    sessions = list(CoordinatorSession.objects.filter(owner=request.user)[:50])
    return render(
        request,
        "core/labeling_index.html",
        {"batches": batches, "sessions": sessions},
    )


@login_required
@require_POST
def upload_batch(request):
    uploaded = request.FILES.get("workbook")
    try:
        raw = _read_upload(uploaded)
        title = (request.POST.get("title") or "").strip() or Path(uploaded.name).stem
        batch = _create_batch(request.user, title=title, filename=uploaded.name, raw_bytes=raw)
        messages.success(request, f"Загружено профилей для слепой разметки: {batch.items.count()}")
        return redirect("labeling_batch", pk=batch.pk)
    except (ValueError, TypeError, KeyError, OSError, BadZipFile, InvalidFileException, ET.ParseError) as exc:
        messages.error(request, f"Не удалось прочитать книгу: {exc}")
        return redirect("labeling_index")


@login_required
@require_POST
def create_demo(request):
    mode = request.POST.get("mode", "reviewer")
    pkg = generate_demo_labeling_package(n_items=40, seed=42, prefill_done=(mode == "coordinator"))
    if mode == "coordinator":
        session = _create_session(
            request.user,
            title="Учебная сдача (демо 40 профилей)",
            r1_name="reviewer-1-done.xlsx",
            r1_bytes=pkg["reviewer-1.xlsx"],
            r2_name="reviewer-2-done.xlsx",
            r2_bytes=pkg["reviewer-2.xlsx"],
            llm_name="llm-annotator.xlsx",
            llm_bytes=pkg["llm-annotator.xlsx"],
            key_name="coordinator-key.json",
            key_bytes=pkg["coordinator-key.json"],
        )
        messages.success(request, "Создана учебная сверка координатора на синтетических профилях.")
        return redirect("labeling_coordinator", pk=session.pk)

    batch = _create_batch(
        request.user,
        title="Учебная разметка (демо 40 профилей)",
        filename="reviewer-1.xlsx",
        raw_bytes=pkg["reviewer-1.xlsx"],
    )
    messages.success(request, "Создана учебная книга для слепой разметки.")
    return redirect("labeling_batch", pk=batch.pk)


@login_required
def batch_detail(request, pk: int):
    batch = get_object_or_404(LabelingBatch, pk=pk, owner=request.user)
    all_items = list(batch.items.all())
    stage = request.GET.get("stage", "all")
    query = (request.GET.get("q") or "").strip()

    filtered = []
    q_low = query.casefold()
    for item in all_items:
        if stage == "calibration" and not item.is_calibration:
            continue
        if stage == "main" and item.is_calibration:
            continue
        if stage == "todo" and item.label:
            continue
        if stage == "done" and not item.label:
            continue
        if q_low:
            haystack = " ".join(
                [item.code, item.reason]
                + [f"{f.get('key', '')} {f.get('value', '')}" for f in item.profile_fields]
                + [m.get("text", "") for m in item.materials]
            ).casefold()
            if q_low not in haystack:
                continue
        filtered.append(item)

    requested_code = request.GET.get("code")
    active = None
    if requested_code:
        norm = normalize_code(requested_code)
        active = next((i for i in filtered if i.code == norm), None) or next(
            (i for i in all_items if i.code == norm), None
        )
    if active is None and filtered:
        active = next((i for i in filtered if not i.label), filtered[0])

    total = len(all_items)
    done = sum(1 for i in all_items if i.label)
    cal_items = [i for i in all_items if i.is_calibration]
    main_items = [i for i in all_items if not i.is_calibration]
    counts = {lbl: sum(1 for i in all_items if i.label == lbl) for lbl in CANONICAL_LABELS}

    prev_code = next_code = None
    nav_list = filtered if active in filtered else all_items
    if active in nav_list:
        pos = nav_list.index(active)
        if pos > 0:
            prev_code = nav_list[pos - 1].code
        if pos + 1 < len(nav_list):
            next_code = nav_list[pos + 1].code

    return render(
        request,
        "core/labeling_batch.html",
        {
            "batch": batch,
            "items": filtered,
            "active": active,
            "prev_code": prev_code,
            "next_code": next_code,
            "stage": stage,
            "query": query,
            "stats": {
                "total": total,
                "done": done,
                "pct": round(100 * done / total) if total else 0,
                "cal_total": len(cal_items),
                "cal_done": sum(1 for i in cal_items if i.label),
                "main_total": len(main_items),
                "main_done": sum(1 for i in main_items if i.label),
                "bot": counts[LABEL_BOT],
                "human": counts[LABEL_HUMAN],
                "uncertain": counts[LABEL_UNCERTAIN],
            },
            "choices": CANONICAL_LABELS,
            "export_name": _done_filename(batch.filename),
        },
    )


@login_required
@require_POST
def save_item(request, pk: int, item_pk: int):
    batch = get_object_or_404(LabelingBatch, pk=pk, owner=request.user)
    item = get_object_or_404(LabelingItem, pk=item_pk, batch=batch)
    raw_label = (request.POST.get("label") or "").strip()
    reason = (request.POST.get("reason") or "").strip()[:4000]
    try:
        label = normalize_label(raw_label)
    except ValueError:
        if "application/json" in request.headers.get("Accept", ""):
            return JsonResponse({"error": "Недопустимая метка"}, status=400)
        messages.error(request, "Выберите одну из меток: Бот, Человек, Неопределённо")
        return redirect(f"{reverse('labeling_batch', args=[batch.pk])}?code={item.code}")

    item.label = label
    item.reason = reason
    item.save(update_fields=["label", "reason", "updated_at"])

    if "application/json" in request.headers.get("Accept", ""):
        return JsonResponse({"ok": True, "code": item.code, "label": item.label, "reason": item.reason})

    if label and not reason:
        messages.warning(
            request,
            f"{item.code}: метка «{label}» сохранена, но желательно указать 1–2 фразы в поле «Основание».",
        )
    else:
        messages.success(request, f"Сохранено: {item.code}")

    stage = request.POST.get("stage", "all")
    query = (request.POST.get("q") or "").strip()
    target_code = item.code
    if request.POST.get("next") == "1":
        qs = batch.items.filter(row_order__gt=item.row_order).order_by("row_order")
        if stage == "calibration":
            qs = qs.filter(is_calibration=True)
        elif stage == "main":
            qs = qs.filter(is_calibration=False)
        elif stage == "todo":
            qs = qs.filter(label="")
        elif stage == "done":
            qs = qs.exclude(label="")
        nxt = qs.first() or batch.items.filter(row_order__gt=item.row_order).order_by("row_order").first()
        if nxt is not None:
            target_code = nxt.code

    params = {"code": target_code, "stage": stage}
    if query:
        params["q"] = query
    return redirect(f"{reverse('labeling_batch', args=[batch.pk])}?{urlencode(params)}")


@login_required
def export_batch(request, pk: int):
    batch = get_object_or_404(LabelingBatch, pk=pk, owner=request.user)
    annotations = {
        item.code: (item.label, item.reason) for item in batch.items.all()
    }
    content = export_done_workbook(bytes(batch.source_xlsx), annotations)
    filename = _done_filename(batch.filename)
    resp = HttpResponse(
        content,
        content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
    resp["Content-Disposition"] = f'attachment; filename="{filename}"'
    return resp


@login_required
@require_POST
def coordinator_create(request):
    r1 = request.FILES.get("r1_file")
    r2 = request.FILES.get("r2_file")
    llm = request.FILES.get("llm_file")
    key = request.FILES.get("key_file")
    try:
        r1_bytes = _read_upload(r1)
        r2_bytes = _read_upload(r2)
        llm_bytes = _read_upload(llm) if llm else None
        key_bytes = _read_upload(key) if key else None
        title = (request.POST.get("title") or "").strip() or "Сверка разметки Threads"
        session = _create_session(
            request.user,
            title=title,
            r1_name=r1.name,
            r1_bytes=r1_bytes,
            r2_name=r2.name,
            r2_bytes=r2_bytes,
            llm_name=llm.name if llm else "",
            llm_bytes=llm_bytes,
            key_name=key.name if key else "",
            key_bytes=key_bytes,
        )
        messages.success(request, "Сессия координатора создана")
        return redirect("labeling_coordinator", pk=session.pk)
    except (ValueError, TypeError, KeyError, OSError, BadZipFile, InvalidFileException, ET.ParseError) as exc:
        messages.error(request, f"Ошибка загрузки файлов координатора: {exc}")
        return redirect("labeling_index")


def _session_analysis(session: CoordinatorSession):
    r1_map = _deserialize_items(session.r1_payload)
    r2_map = _deserialize_items(session.r2_payload)
    agreement = compute_agreement(r1_map, r2_map)
    final_labels = resolve_final_labels(r1_map, r2_map, session.adjudications)
    llm_report = model_report = None
    llm = _deserialize_items(session.llm_payload) if session.llm_payload else None
    session.review_error = ""
    try:
        validate_review(r1_map, r2_map, final_labels, llm=llm)
        if llm is not None:
            llm_report = compare_with_llm(final_labels, llm)
        if session.key_payload and session.key_revealed:
            key = parse_coordinator_key(session.key_payload)
            validate_review(r1_map, r2_map, final_labels, key=key)
            model_report = evaluate_detection_model(final_labels, key, r1_items=r1_map)
    except ValueError as exc:
        session.review_error = str(exc)
    return r1_map, r2_map, agreement, final_labels, llm_report, model_report


@login_required
def coordinator_detail(request, pk: int):
    session = get_object_or_404(CoordinatorSession, pk=pk, owner=request.user)
    r1_map, _r2_map, agreement, final_labels, llm_report, model_report = _session_analysis(session)

    disagreement_rows = []
    for d in agreement["disagreements"]:
        fin = final_labels.get(d["code"], {})
        disagreement_rows.append(
            {
                **d,
                "final_label": fin.get("label", ""),
                "final_reason": fin.get("reason", ""),
                "source": fin.get("source", "pending"),
            }
        )

    pending_count = sum(1 for row in final_labels.values() if row["source"] == "pending")
    adjudicated_count = sum(1 for row in final_labels.values() if row["source"] == "adjudicated")
    agreed_count = sum(1 for row in final_labels.values() if row["source"] == "agreed")

    return render(
        request,
        "core/labeling_coordinator.html",
        {
            "session": session,
            "agreement": agreement,
            "slices": [
                ("Калибровка (R001–R020)", agreement["calibration"]),
                ("Основная (R021+)", agreement["main"]),
                ("Итого (все)", agreement["all"]),
            ],
            "disagreements": disagreement_rows,
            "summary": {
                "total": len(final_labels),
                "agreed": agreed_count,
                "adjudicated": adjudicated_count,
                "pending": pending_count,
            },
            "llm_report": llm_report,
            "model_report": model_report,
            "choices": CANONICAL_LABELS,
            "has_materials": any(i.materials for i in r1_map.values()),
        },
    )


@login_required
@require_POST
def coordinator_adjudicate(request, pk: int):
    session = get_object_or_404(CoordinatorSession, pk=pk, owner=request.user)
    code = normalize_code(request.POST.get("code") or "")
    raw_label = (request.POST.get("label") or "").strip()
    reason = (request.POST.get("reason") or "").strip()[:4000]
    try:
        label = normalize_label(raw_label)
    except ValueError:
        messages.error(request, "Выберите корректную итоговую метку")
        return redirect("labeling_coordinator", pk=session.pk)

    r1 = _deserialize_items(session.r1_payload)
    r2 = _deserialize_items(session.r2_payload)
    if (session.key_revealed or code not in r1 or code not in r2
            or (label and (not reason or r1[code].label == r2[code].label))):
        messages.error(request, "Проверьте код, основание и статус раскрытия ключа")
        return redirect("labeling_coordinator", pk=session.pk)
    adj = dict(session.adjudications or {})
    if label:
        adj[code] = {"label": label, "reason": reason}
        messages.success(request, f"Итоговая метка для {code} сохранена: {label}")
    else:
        adj.pop(code, None)
        messages.info(request, f"Итоговая метка для {code} сброшена")
    session.adjudications = adj
    session.save(update_fields=["adjudications", "updated_at"])
    return redirect(f"{reverse('labeling_coordinator', args=[session.pk])}#diff-{code}")


@login_required
@require_POST
def coordinator_attach_or_reveal(request, pk: int):
    session = get_object_or_404(CoordinatorSession, pk=pk, owner=request.user)
    action = request.POST.get("action", "reveal")
    if action == "attach":
        llm = request.FILES.get("llm_file")
        key = request.FILES.get("key_file")
        try:
            if session.key_revealed:
                raise ValueError("Ключ уже раскрыт")
            if llm:
                wb_llm = parse_reviewer_workbook(_read_upload(llm))
                session.llm_filename = Path(llm.name).name[:200]
                session.llm_payload = _serialize_items(wb_llm.items)
            if key:
                raw_key = _read_upload(key)
                parse_coordinator_key(raw_key)
                session.key_filename = Path(key.name).name[:200]
                session.key_payload = json.loads(raw_key.decode("utf-8-sig"))
            session.save()
            messages.success(request, "Дополнительные файлы прикреплены")
        except (ValueError, TypeError, KeyError, OSError, BadZipFile, InvalidFileException, ET.ParseError) as exc:
            messages.error(request, f"Не удалось прочитать файл: {exc}")
    elif action == "reveal":
        if not session.key_payload:
            messages.error(request, "Сначала загрузите coordinator-key.json")
        else:
            r1, r2, _, final, _, _ = _session_analysis(session)
            try:
                if session.review_error:
                    raise ValueError(session.review_error)
                validate_review(r1, r2, final, key=parse_coordinator_key(session.key_payload))
            except ValueError as exc:
                messages.error(request, str(exc))
                return redirect("labeling_coordinator", pk=session.pk)
            session.key_revealed = True
            session.save(update_fields=["key_revealed", "updated_at"])
            messages.success(request, "Ключ раскрыт, метрики модели рассчитаны")
    elif action == "hide":
        session.key_revealed = False
        session.save(update_fields=["key_revealed", "updated_at"])
        messages.info(request, "Ключ снова скрыт")
    return redirect("labeling_coordinator", pk=session.pk)


@login_required
def coordinator_export(request, pk: int, fmt: str):
    session = get_object_or_404(CoordinatorSession, pk=pk, owner=request.user)
    r1_map, r2_map, agreement, final_labels, llm_report, model_report = _session_analysis(session)

    if fmt == "md":
        md = render_evaluation_markdown(
            agreement,
            llm_comparison=llm_report,
            model_eval=model_report,
            title=session.title,
        )
        resp = HttpResponse(md, content_type="text/markdown; charset=utf-8")
        resp["Content-Disposition"] = 'attachment; filename="threads-labeling-report.md"'
        return resp
    if fmt == "json":
        payload = {
            "title": session.title,
            "agreement": {k: v for k, v in agreement.items() if k != "disagreements"},
            "final_labels": final_labels,
            "llm_comparison": llm_report,
            "model_evaluation": model_report,
        }
        resp = HttpResponse(
            json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
            content_type="application/json; charset=utf-8",
        )
        resp["Content-Disposition"] = 'attachment; filename="threads-labeling-report.json"'
        return resp
    if fmt == "xlsx":
        data = export_adjudicated_workbook(r1_map, r2_map, final_labels)
        resp = HttpResponse(
            data,
            content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
        resp["Content-Disposition"] = 'attachment; filename="threads-adjudicated.xlsx"'
        return resp
    return HttpResponse(status=404)
