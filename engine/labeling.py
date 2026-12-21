"""Blind Threads profile XLSX labeling and coordinator evaluation (§6 LABELING_TASK.md, §5.3 SPEC.md).

No Django dependency; usable both from Django UI and CLI (`scripts.labeling_eval`).
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation
from scipy.stats import rankdata
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

LABEL_BOT = "Бот"
LABEL_HUMAN = "Человек"
LABEL_UNCERTAIN = "Неопределённо"
CANONICAL_LABELS = (LABEL_BOT, LABEL_HUMAN, LABEL_UNCERTAIN)
CALIBRATION_MAX_INDEX = 20
TARGET_QUEUE_PRECISION = 0.70

_LABEL_ALIASES = {
    "бот": LABEL_BOT,
    "bot": LABEL_BOT,
    "человек": LABEL_HUMAN,
    "human": LABEL_HUMAN,
    "неопределенно": LABEL_UNCERTAIN,
    "не определено": LABEL_UNCERTAIN,
    "неизвестно": LABEL_UNCERTAIN,
    "unknown": LABEL_UNCERTAIN,
    "uncertain": LABEL_UNCERTAIN,
    "unsure": LABEL_UNCERTAIN,
}

_CODE_RE = re.compile(r"^R(\d+)$", re.IGNORECASE)
_URL_RE = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
_HYPERLINK_FORMULA_RE = re.compile(
    r'^=\s*HYPERLINK\s*\(\s*"([^"]+)"\s*[,;]\s*"([^"]*)"\s*\)\s*$',
    re.IGNORECASE,
)

DEFAULT_INSTRUCTIONS = [
    "Бот — убедительные признаки автоматической работы: аккаунт сам пишет об этом, либо ответы шаблонные, повторяются и не связаны с разговором.",
    "Человек — осмысленное участие: развивает разговор, отвечает на уточнения, описывает личный опыт.",
    "Неопределённо — материалов мало, они противоречат друг другу, видна смесь автоматики и ручной работы, либо профиль закрыт.",
    "Сами по себе НЕ являются признаком бота: совпадение мнений, язык, пустая биография, мало подписчиков, активность только в одной ветке.",
    "Этапы работы: сначала независимо разметьте R001–R020 (калибровка), после сверки с координатором — R021–R200.",
    "В поле «Основание» укажите 1–2 фразы о наблюдаемом признаке (без персональных сведений). Если открывали живой профиль, отметьте это.",
]


def _norm_header(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().casefold().replace("ё", "е")


def _clean_text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()


def normalize_code(value: Any) -> str:
    text = _clean_text(value).upper()
    match = _CODE_RE.fullmatch(text)
    if match:
        return f"R{int(match.group(1)):03d}"
    return text


def code_index(code: str) -> int | None:
    match = _CODE_RE.fullmatch(code.strip())
    return int(match.group(1)) if match else None


def is_calibration_code(code: str) -> bool:
    idx = code_index(code)
    return idx is not None and 1 <= idx <= CALIBRATION_MAX_INDEX


def normalize_label(value: Any) -> str:
    text = _clean_text(value)
    if not text:
        return ""
    key = text.casefold().replace("ё", "е")
    if key in _LABEL_ALIASES:
        return _LABEL_ALIASES[key]
    raise ValueError(f"Недопустимая метка разметки: {value!r}")


def _cell_display(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _find_sheet(wb, keywords: tuple[str, ...], fallback_idx: int):
    for name in wb.sheetnames:
        norm = _norm_header(name)
        if any(kw in norm for kw in keywords):
            return wb[name]
    if 0 <= fallback_idx < len(wb.sheetnames):
        return wb[wb.sheetnames[fallback_idx]]
    return None


def _detect_header_row(ws, expected_tokens: set[str]) -> tuple[int, list[str]]:
    max_scan = min(ws.max_row or 1, 10)
    best_row = 1
    best_score = -1
    best_headers: list[str] = []
    for row_idx in range(1, max_scan + 1):
        vals = [_clean_text(ws.cell(row_idx, col).value) for col in range(1, (ws.max_column or 1) + 1)]
        if not any(vals):
            continue
        norms = {_norm_header(v) for v in vals if v}
        score = sum(1 for tok in expected_tokens if any(tok in h for h in norms))
        if score > best_score:
            best_score = score
            best_row = row_idx
            best_headers = vals
    return best_row, best_headers


def _match_col(headers: list[str], exact: tuple[str, ...], contains: tuple[str, ...] = ()) -> int | None:
    norms = [_norm_header(h) for h in headers]
    for target in exact:
        for idx, h in enumerate(norms, 1):
            if h == target:
                return idx
    for kw in contains:
        for idx, h in enumerate(norms, 1):
            if kw and kw in h:
                return idx
    return None


def _infer_code_col(ws, header_row: int, max_col: int) -> int | None:
    for col in range(1, max_col + 1):
        hits = 0
        for row in range(header_row + 1, min((ws.max_row or header_row) + 1, header_row + 25)):
            val = _clean_text(ws.cell(row, col).value)
            if _CODE_RE.fullmatch(val):
                hits += 1
        if hits >= 2:
            return col
    return None


@dataclass
class WorkbookMaterial:
    created_at: str = ""
    text: str = ""
    post_type: str = ""
    url: str = ""
    link_label: str = ""
    extra: dict[str, str] = field(default_factory=dict)


@dataclass
class WorkbookItem:
    row_order: int
    code: str
    is_calibration: bool
    label: str
    reason: str
    profile_fields: list[dict[str, str]]
    materials: list[WorkbookMaterial] = field(default_factory=list)


@dataclass
class ReviewerWorkbook:
    sheet_names: list[str]
    labeling_sheet: str
    header_row: int
    code_col: int
    label_col: int
    reason_col: int | None
    label_choices: list[str]
    instructions: list[str]
    items: list[WorkbookItem]


def _extract_label_choices(ws, label_col: int) -> list[str]:
    col_letter = ws.cell(1, label_col).column_letter
    for dv in ws.data_validations.dataValidation:
        if dv.type == "list" and dv.formula1 and col_letter in str(dv.sqref):
            raw = dv.formula1.strip().strip('"')
            parts = [p.strip() for p in re.split(r"[,;]", raw) if p.strip()]
            if parts:
                return parts
    return list(CANONICAL_LABELS)


def _parse_materials_sheet(ws) -> dict[str, list[WorkbookMaterial]]:
    if ws is None or (ws.max_row or 0) < 2:
        return {}
    header_row, headers = _detect_header_row(
        ws, {"код", "code", "текст", "сообщ", "публикац", "ссылка", "открыть", "threads"}
    )
    max_col = max(len(headers), ws.max_column or 1)
    code_col = _match_col(headers, ("код", "code", "id", "профиль", "автор"), ("код", "code"))
    if code_col is None:
        code_col = _infer_code_col(ws, header_row, max_col)
    if code_col is None:
        return {}
    time_col = _match_col(
        headers,
        ("дата", "время", "публикация, utc", "created_at", "timestamp"),
        ("дат", "врем", "created", "utc"),
    )
    text_col = _match_col(
        headers,
        ("текст", "текст публикации", "сообщение", "публикация", "пост", "text"),
        ("текст", "сообщ", "пост", "text"),
    )
    type_col = _match_col(
        headers,
        ("тип", "источник", "post_type", "вид"),
        ("тип", "источ", "type"),
    )
    url_col = _match_col(headers, ("ссылка", "открыть", "url", "link", "permalink"), ("ссыл", "откры", "url", "link", "threads"))

    grouped: dict[str, list[WorkbookMaterial]] = defaultdict(list)
    last_code = ""
    for row in range(header_row + 1, (ws.max_row or 0) + 1):
        raw_code = _clean_text(ws.cell(row, code_col).value)
        code = normalize_code(raw_code) if raw_code else last_code
        if not code:
            continue
        last_code = code
        row_values = [ws.cell(row, c) for c in range(1, max_col + 1)]
        if all(_clean_text(c.value) == "" and c.hyperlink is None for c in row_values if c.column != code_col):
            continue

        url = ""
        link_label = ""

        def _extract_cell_link(cell):
            if cell.hyperlink and cell.hyperlink.target:
                return cell.hyperlink.target.strip(), (_clean_text(cell.value) or "Открыть")
            raw_val = _clean_text(cell.value)
            f_match = _HYPERLINK_FORMULA_RE.match(raw_val)
            if f_match:
                return f_match.group(1).strip(), (f_match.group(2).strip() or "Открыть")
            u_match = _URL_RE.search(raw_val)
            if u_match:
                return u_match.group(0), "Открыть"
            return "", ""

        if url_col is not None:
            url, link_label = _extract_cell_link(ws.cell(row, url_col))
        if not url:
            for cell in row_values:
                url, link_label = _extract_cell_link(cell)
                if url:
                    break

        extra: dict[str, str] = {}
        handled = {code_col, time_col, text_col, type_col, url_col}
        for col_idx in range(1, max_col + 1):
            if col_idx in handled:
                continue
            header = headers[col_idx - 1] if col_idx - 1 < len(headers) else ""
            val = _cell_display(ws.cell(row, col_idx).value)
            if header and val:
                extra[header] = val

        text = _cell_display(ws.cell(row, text_col).value) if text_col else ""
        created_at = _cell_display(ws.cell(row, time_col).value) if time_col else ""
        post_type = _cell_display(ws.cell(row, type_col).value) if type_col else ""
        if not text and extra:
            text = " · ".join(f"{k}: {v}" for k, v in extra.items())
            extra = {}

        grouped[code].append(
            WorkbookMaterial(
                created_at=created_at,
                text=text,
                post_type=post_type,
                url=url,
                link_label=link_label,
                extra=extra,
            )
        )
    return dict(grouped)


def _parse_instructions_sheet(ws) -> list[str]:
    if ws is None:
        return list(DEFAULT_INSTRUCTIONS)
    lines: list[str] = []
    for row in range(1, (ws.max_row or 0) + 1):
        parts = [_cell_display(ws.cell(row, col).value) for col in range(1, (ws.max_column or 1) + 1)]
        parts = [p for p in parts if p]
        if len(parts) > 1 and parts[0].casefold() == "x":
            parts = parts[1:]
        if not parts or parts == ["Инструкция"]:
            continue
        lines.append(" — ".join(parts))
    return lines or list(DEFAULT_INSTRUCTIONS)


def parse_reviewer_workbook(source: bytes | Path) -> ReviewerWorkbook:
    """Parse a reviewer or llm-annotator .xlsx workbook without assuming exact column indexes."""
    raw = Path(source).read_bytes() if isinstance(source, Path) else source
    wb = load_workbook(BytesIO(raw), data_only=False)

    ws_main = _find_sheet(wb, ("разметк", "label", "аннотац"), 0)
    if ws_main is None:
        raise ValueError("В книге не найден лист с разметкой")
    ws_mat = _find_sheet(wb, ("материал", "пост", "сообщ", "material"), 1)
    if ws_mat is ws_main:
        ws_mat = None
    ws_inst = _find_sheet(wb, ("инструкц", "правил", "критер", "instruction"), 2)
    if ws_inst is ws_main or ws_inst is ws_mat:
        ws_inst = None

    header_row, headers = _detect_header_row(
        ws_main, {"код", "code", "метка", "label", "основание", "обоснование"}
    )
    max_col = max(len(headers), ws_main.max_column or 1)
    code_col = _match_col(headers, ("код", "code", "id", "профиль", "r_code"), ("код", "code"))
    if code_col is None:
        code_col = _infer_code_col(ws_main, header_row, max_col)
    label_col = _match_col(
        headers,
        ("метка", "label", "разметка", "итоговая метка", "вердикт"),
        ("метк", "label", "размет"),
    )
    reason_col = _match_col(
        headers,
        ("основание", "обоснование", "причина", "комментарий", "reason", "notes"),
        ("основан", "обоснов", "причин", "коммент", "reason", "note"),
    )
    if code_col is None or label_col is None:
        raise ValueError("На листе разметки не найдены колонки «Код» и «Метка»")

    materials_map = _parse_materials_sheet(ws_mat)
    instructions = _parse_instructions_sheet(ws_inst)
    choices = _extract_label_choices(ws_main, label_col)

    items: list[WorkbookItem] = []
    seen_codes: set[str] = set()
    for row in range(header_row + 1, (ws_main.max_row or 0) + 1):
        raw_code = _clean_text(ws_main.cell(row, code_col).value)
        if not raw_code:
            continue
        code = normalize_code(raw_code)
        if code in seen_codes:
            raise ValueError(f"Повторяющийся код профиля в книге: {code}")
        seen_codes.add(code)

        raw_label = ws_main.cell(row, label_col).value
        label = normalize_label(raw_label)
        reason = _cell_display(ws_main.cell(row, reason_col).value) if reason_col else ""

        profile_fields: list[dict[str, str]] = []
        for col_idx in range(1, max_col + 1):
            if col_idx in (code_col, label_col, reason_col):
                continue
            header = headers[col_idx - 1] if col_idx - 1 < len(headers) else ""
            if not header:
                continue
            cell = ws_main.cell(row, col_idx)
            val = _cell_display(cell.value)
            entry: dict[str, str] = {"key": header, "value": val if val != "" else "—"}
            if cell.hyperlink and cell.hyperlink.target:
                entry["url"] = cell.hyperlink.target.strip()
            profile_fields.append(entry)

        items.append(
            WorkbookItem(
                row_order=len(items),
                code=code,
                is_calibration=is_calibration_code(code),
                label=label,
                reason=reason,
                profile_fields=profile_fields,
                materials=materials_map.get(code, []),
            )
        )

    if not items:
        raise ValueError("На листе разметки нет ни одной строки с кодом профиля")

    return ReviewerWorkbook(
        sheet_names=list(wb.sheetnames),
        labeling_sheet=ws_main.title,
        header_row=header_row,
        code_col=code_col,
        label_col=label_col,
        reason_col=reason_col,
        label_choices=choices,
        instructions=instructions,
        items=items,
    )


def export_done_workbook(
    template_bytes: bytes,
    annotations: dict[str, tuple[str, str]],
) -> bytes:
    """Write updated (label, reason) pairs back into the original reviewer .xlsx template."""
    wb = load_workbook(BytesIO(template_bytes))
    parsed = parse_reviewer_workbook(template_bytes)
    ws = wb[parsed.labeling_sheet]

    choice_map: dict[str, str] = {}
    for choice in parsed.label_choices:
        try:
            choice_map[normalize_label(choice)] = choice
        except ValueError:
            continue

    reason_col = parsed.reason_col
    if reason_col is None:
        reason_col = (ws.max_column or parsed.label_col) + 1
        ws.cell(parsed.header_row, reason_col).value = "Основание"

    for row in range(parsed.header_row + 1, (ws.max_row or 0) + 1):
        raw_code = _clean_text(ws.cell(row, parsed.code_col).value)
        if not raw_code:
            continue
        code = normalize_code(raw_code)
        if code not in annotations:
            continue
        label, reason = annotations[code]
        canon = normalize_label(label)
        ws.cell(row, parsed.label_col).value = choice_map.get(canon, canon) if canon else ""
        ws.cell(row, reason_col).value = reason

    out = BytesIO()
    wb.save(out)
    return out.getvalue()


@dataclass
class CoordinatorKeyEntry:
    code: str
    queue: str  # "priority" or "standard"
    score: float | None = None
    threshold: float | None = None
    decision: str = ""
    external_user_id: str = ""
    username: str = ""
    group_flagged: bool | None = None


@dataclass
class CoordinatorKey:
    entries: dict[str, CoordinatorKeyEntry]
    population_priority: int | None = None
    population_standard: int | None = None
    model_version: str = ""
    threshold: float | None = None


def _norm_queue(raw_queue: Any, score: float | None, threshold: float | None) -> str:
    if raw_queue is not None:
        text = str(raw_queue).strip().casefold()
        if text in {"priority", "priority_review", "приоритетная", "приоритет", "high", "1", "true"}:
            return "priority"
        if text in {"standard", "standard_review", "обычная", "low", "0", "false"}:
            return "standard"
    if score is not None and threshold is not None:
        return "priority" if score >= threshold else "standard"
    raise ValueError(f"Не удалось определить очередь для записи ключа: {raw_queue!r}")


def _opt_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    number = float(value)
    if not np.isfinite(number):
        raise ValueError("Неконечное значение в ключе")
    return number


def _opt_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    return int(value)


def parse_coordinator_key(raw: bytes | str | dict | list) -> CoordinatorKey:
    """Parse coordinator-key.json across dict-by-code, {items: [...]}, or list formats."""
    if isinstance(raw, bytes):
        data = json.loads(raw.decode("utf-8-sig"))
    elif isinstance(raw, str):
        data = json.loads(raw)
    else:
        data = raw

    pop_priority: int | None = None
    pop_standard: int | None = None
    model_version = ""
    global_threshold: float | None = None

    if isinstance(data, dict):
        model_info = data.get("model") if isinstance(data.get("model"), dict) else {}
        model_version = _clean_text(data.get("model_version") or model_info.get("model_version"))
        global_threshold = _opt_float(data.get("threshold"))
        pop = data.get("population") or data.get("strata") or {}
        if not isinstance(pop, dict) or not pop:
            sampling = data.get("sampling") if isinstance(data.get("sampling"), dict) else {}
            pop = sampling.get("population_by_decision") if isinstance(sampling.get("population_by_decision"), dict) else {}
        if isinstance(pop, dict):
            pop_priority = _opt_int(
                pop.get("priority")
                or pop.get("priority_review")
                or pop.get("priority_total")
                or pop.get("n_priority")
            )
            pop_standard = _opt_int(
                pop.get("standard")
                or pop.get("standard_review")
                or pop.get("standard_total")
                or pop.get("n_standard")
            )
        pop_priority = pop_priority or _opt_int(data.get("population_priority"))
        pop_standard = pop_standard or _opt_int(data.get("population_standard"))

        records = None
        for list_key in ("items", "records", "profiles", "accounts", "key"):
            if isinstance(data.get(list_key), (list, dict)):
                records = data[list_key]
                break
        if records is None:
            records = data
    elif isinstance(data, list):
        records = data
    else:
        raise TypeError("Некорректный формат coordinator-key.json")

    entries: dict[str, CoordinatorKeyEntry] = {}
    if isinstance(records, dict):
        iterable = [
            {**(val if isinstance(val, dict) else {"queue": val}), "code": key}
            for key, val in records.items()
            if _CODE_RE.fullmatch(_clean_text(key))
        ]
    else:
        iterable = [r for r in records if isinstance(r, dict)]

    for rec in iterable:
        raw_code = (
            rec.get("code")
            or rec.get("review_id")
            or rec.get("id")
            or rec.get("r_code")
            or rec.get("anon_id")
        )
        if not raw_code:
            continue
        code = normalize_code(raw_code)
        if code in entries:
            raise ValueError(f"Повторяющийся код в ключе {code}")
        score = _opt_float(
            rec.get("score") if "score" in rec else rec.get("model_score", rec.get("probability"))
        )
        threshold = _opt_float(rec.get("threshold"))
        if threshold is None:
            threshold = global_threshold
        elif global_threshold is None:
            global_threshold = threshold
        raw_queue = (
            rec.get("queue")
            if "queue" in rec
            else rec.get("stratum", rec.get("bucket", rec.get("source_queue")))
        )
        if raw_queue is None:
            raw_queue = rec.get("model_decision", rec.get("decision"))
        queue = _norm_queue(raw_queue, score, threshold)
        raw_group = rec.get("group_flagged", rec.get("in_flagged_group"))
        entries[code] = CoordinatorKeyEntry(
            code=code,
            queue=queue,
            score=score,
            threshold=threshold,
            decision=_clean_text(rec.get("decision") or rec.get("model_decision")),
            external_user_id=_clean_text(rec.get("external_user_id") or rec.get("user_id") or rec.get("account_id")),
            username=_clean_text(rec.get("username") or rec.get("handle")),
            group_flagged=bool(raw_group) if raw_group is not None else None,
        )

    if not entries:
        raise ValueError("В coordinator-key.json не найдено ни одной записи R001–R200")
    return CoordinatorKey(
        entries=entries,
        population_priority=pop_priority,
        population_standard=pop_standard,
        model_version=model_version,
        threshold=global_threshold,
    )


def cohen_kappa(labels_a: list[str], labels_b: list[str], classes: tuple[str, ...] | list[str]) -> float | None:
    """Exact Cohen's kappa over a fixed set of classes."""
    if len(labels_a) != len(labels_b):
        raise ValueError("Длины списков меток не совпадают")
    n = len(labels_a)
    if n == 0:
        return None
    allowed = set(classes)
    pairs = [(a, b) for a, b in zip(labels_a, labels_b) if a in allowed and b in allowed]
    n = len(pairs)
    if n == 0:
        return None
    po = sum(1 for a, b in pairs if a == b) / n
    counts_a = Counter(a for a, _ in pairs)
    counts_b = Counter(b for _, b in pairs)
    pe = sum((counts_a[c] / n) * (counts_b[c] / n) for c in classes)
    if 1.0 - pe <= 1e-15:
        return None  # Expected agreement is 1, so kappa is undefined.
    return float((po - pe) / (1.0 - pe))


def _slice_agreement(
    codes: list[str],
    r1_map: dict[str, WorkbookItem],
    r2_map: dict[str, WorkbookItem],
) -> dict[str, Any]:
    paired_3: list[tuple[str, str]] = []
    missing_r1 = 0
    missing_r2 = 0
    matrix: dict[str, dict[str, int]] = {
        a: {b: 0 for b in CANONICAL_LABELS} for a in CANONICAL_LABELS
    }
    for code in codes:
        l1 = r1_map[code].label if code in r1_map else ""
        l2 = r2_map[code].label if code in r2_map else ""
        if not l1:
            missing_r1 += 1
        if not l2:
            missing_r2 += 1
        if l1 and l2:
            paired_3.append((l1, l2))
            matrix[l1][l2] += 1

    n = len(paired_3)
    a3 = [x for x, _ in paired_3]
    b3 = [y for _, y in paired_3]
    exact_share = (sum(1 for x, y in paired_3 if x == y) / n) if n else None
    kappa_3 = cohen_kappa(a3, b3, CANONICAL_LABELS)

    bin_a = [LABEL_BOT if x == LABEL_BOT else "Остальные" for x in a3]
    bin_b = [LABEL_BOT if y == LABEL_BOT else "Остальные" for y in b3]
    bot_share = (sum(1 for x, y in zip(bin_a, bin_b) if x == y) / n) if n else None
    kappa_bot = cohen_kappa(bin_a, bin_b, (LABEL_BOT, "Остальные"))

    return {
        "total_codes": len(codes),
        "both_labeled": n,
        "missing_r1": missing_r1,
        "missing_r2": missing_r2,
        "agreement_3class": exact_share,
        "kappa_3class": kappa_3,
        "agreement_bot_vs_rest": bot_share,
        "kappa_bot_vs_rest": kappa_bot,
        "confusion_3x3": matrix,
        "r1_counts": dict(Counter(r1_map[c].label or "Пусто" for c in codes if c in r1_map)),
        "r2_counts": dict(Counter(r2_map[c].label or "Пусто" for c in codes if c in r2_map)),
    }


def compute_agreement(
    r1_items: list[WorkbookItem] | dict[str, WorkbookItem],
    r2_items: list[WorkbookItem] | dict[str, WorkbookItem],
) -> dict[str, Any]:
    """Compute calibration/main/total agreement and collect disagreements."""
    r1_map = r1_items if isinstance(r1_items, dict) else {i.code: i for i in r1_items}
    r2_map = r2_items if isinstance(r2_items, dict) else {i.code: i for i in r2_items}
    all_codes = sorted(set(r1_map) | set(r2_map), key=lambda c: (code_index(c) or 999999, c))
    cal_codes = [c for c in all_codes if is_calibration_code(c)]
    main_codes = [c for c in all_codes if not is_calibration_code(c)]

    disagreements = []
    agreed_count = 0
    for code in all_codes:
        item1 = r1_map.get(code)
        item2 = r2_map.get(code)
        l1 = item1.label if item1 else ""
        l2 = item2.label if item2 else ""
        if l1 and l1 == l2:
            agreed_count += 1
        else:
            ref = item1 or item2
            disagreements.append(
                {
                    "code": code,
                    "is_calibration": is_calibration_code(code),
                    "r1_label": l1,
                    "r1_reason": item1.reason if item1 else "",
                    "r2_label": l2,
                    "r2_reason": item2.reason if item2 else "",
                    "profile_fields": ref.profile_fields if ref else [],
                    "materials": [asdict(m) for m in ref.materials] if ref else [],
                }
            )

    return {
        "calibration": _slice_agreement(cal_codes, r1_map, r2_map),
        "main": _slice_agreement(main_codes, r1_map, r2_map),
        "all": _slice_agreement(all_codes, r1_map, r2_map),
        "agreed_count": agreed_count,
        "disagreement_count": len(disagreements),
        "disagreements": disagreements,
    }


def resolve_final_labels(
    r1_items: list[WorkbookItem] | dict[str, WorkbookItem],
    r2_items: list[WorkbookItem] | dict[str, WorkbookItem],
    adjudications: dict[str, dict[str, str]] | None = None,
) -> dict[str, dict[str, str]]:
    """Combine unanimous reviewer labels with coordinator adjudications."""
    r1_map = r1_items if isinstance(r1_items, dict) else {i.code: i for i in r1_items}
    r2_map = r2_items if isinstance(r2_items, dict) else {i.code: i for i in r2_items}
    norm_adj = {normalize_code(k): v for k, v in (adjudications or {}).items()}
    all_codes = sorted(set(r1_map) | set(r2_map), key=lambda c: (code_index(c) or 999999, c))

    resolved: dict[str, dict[str, str]] = {}
    for code in all_codes:
        adj = norm_adj.get(code) or {}
        adj_label = normalize_label(adj.get("label", ""))
        if adj_label:
            resolved[code] = {
                "label": adj_label,
                "reason": _clean_text(adj.get("reason")),
                "source": "adjudicated",
            }
            continue
        l1 = r1_map[code].label if code in r1_map else ""
        l2 = r2_map[code].label if code in r2_map else ""
        if l1 and l1 == l2:
            resolved[code] = {
                "label": l1,
                "reason": "Совпадение обоих разметчиков",
                "source": "agreed",
            }
        else:
            resolved[code] = {
                "label": "",
                "reason": "",
                "source": "pending",
            }
    return resolved


def validate_review(r1, r2, final, *, llm=None, key=None):
    """Require complete independent inputs before exposing comparison results."""
    if not r1 or set(r1) != set(r2) or set(final) != set(r1):
        raise ValueError("Наборы кодов двух разметчиков должны совпадать")
    for code, item in r1.items():
        other = r2[code]
        if not item.label or not other.label:
            raise ValueError(f"{code} — отсутствует исходная метка")
        if item.profile_fields != other.profile_fields:
            raise ValueError(f"{code} — профильные поля двух книг различаются")
        row = final[code]
        if not row["label"] or not row["reason"].strip():
            raise ValueError(f"{code} — завершите сверку и укажите основание")
        if item.label == other.label and row["source"] != "agreed":
            raise ValueError(f"{code} — нельзя переопределить совпавшие метки")
    if llm is not None and (set(llm) != set(r1) or any(not i.label for i in llm.values())):
        raise ValueError("Проверьте коды и полноту разметки языковой модели")
    if key is not None and set(key.entries) != set(r1):
        raise ValueError("Коды ключа и разметки не совпадают")


def compare_with_llm(
    final_labels: dict[str, dict[str, str] | str],
    llm_items: list[WorkbookItem] | dict[str, WorkbookItem],
) -> dict[str, Any]:
    """Compare human final labels against preliminary LLM annotations (`llm-annotator.xlsx`)."""
    llm_map = llm_items if isinstance(llm_items, dict) else {i.code: i for i in llm_items}
    codes = sorted(set(final_labels) & set(llm_map), key=lambda c: (code_index(c) or 999999, c))

    human_3: list[str] = []
    llm_3: list[str] = []
    matrix: dict[str, dict[str, int]] = {
        a: {b: 0 for b in CANONICAL_LABELS} for a in CANONICAL_LABELS
    }
    mismatches = []
    for code in codes:
        raw_h = final_labels[code]
        h_lbl = normalize_label(raw_h["label"] if isinstance(raw_h, dict) else raw_h)
        l_item = llm_map[code]
        l_lbl = l_item.label
        if not h_lbl or not l_lbl:
            continue
        human_3.append(h_lbl)
        llm_3.append(l_lbl)
        matrix[h_lbl][l_lbl] += 1
        if h_lbl != l_lbl:
            mismatches.append(
                {
                    "code": code,
                    "human_label": h_lbl,
                    "llm_label": l_lbl,
                    "llm_reason": l_item.reason,
                }
            )

    n = len(human_3)
    agree_3 = (sum(1 for h, l in zip(human_3, llm_3) if h == l) / n) if n else None
    kappa_3 = cohen_kappa(human_3, llm_3, CANONICAL_LABELS)

    bin_h = [LABEL_BOT if h == LABEL_BOT else "Остальные" for h in human_3]
    bin_l = [LABEL_BOT if l == LABEL_BOT else "Остальные" for l in llm_3]
    agree_bot = (sum(1 for h, l in zip(bin_h, bin_l) if h == l) / n) if n else None
    kappa_bot = cohen_kappa(bin_h, bin_l, (LABEL_BOT, "Остальные"))

    y_true_all = [1 if h == LABEL_BOT else 0 for h in human_3]
    y_pred_all = [1 if l == LABEL_BOT else 0 for l in llm_3]

    def_pairs = [(h, l) for h, l in zip(human_3, llm_3) if h in (LABEL_BOT, LABEL_HUMAN)]
    y_true_def = [1 if h == LABEL_BOT else 0 for h, _ in def_pairs]
    y_pred_def = [1 if l == LABEL_BOT else 0 for _, l in def_pairs]

    return {
        "n_compared": n,
        "agreement_3class": agree_3,
        "kappa_3class": kappa_3,
        "agreement_bot_vs_rest": agree_bot,
        "kappa_bot_vs_rest": kappa_bot,
        "bot_vs_rest_metrics": {
            "precision": float(precision_score(y_true_all, y_pred_all, zero_division=0)) if any(y_pred_all) else None,
            "recall": float(recall_score(y_true_all, y_pred_all, zero_division=0)) if any(y_true_all) else None,
            "f1": float(f1_score(y_true_all, y_pred_all, zero_division=0)) if (any(y_true_all) or any(y_pred_all)) else None,
        },
        "definitive_bot_metrics": {
            "n": len(def_pairs),
            "precision": float(precision_score(y_true_def, y_pred_def, zero_division=0)) if any(y_pred_def) else None,
            "recall": float(recall_score(y_true_def, y_pred_def, zero_division=0)) if any(y_true_def) else None,
            "f1": float(f1_score(y_true_def, y_pred_def, zero_division=0)) if (any(y_true_def) or any(y_pred_def)) else None,
        },
        "confusion_3x3": matrix,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


def _fast_roc_auc(y: np.ndarray, scores: np.ndarray) -> float | None:
    n_pos = int(np.sum(y))
    n_neg = len(y) - n_pos
    if n_pos == 0 or n_neg == 0:
        return None
    ranks = rankdata(scores)
    return float((np.sum(ranks[y == 1]) - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _fast_pr_auc(y: np.ndarray, scores: np.ndarray) -> float | None:
    n_pos = int(np.sum(y))
    if n_pos == 0 or n_pos == len(y):
        return None
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y[order]
    s_sorted = scores[order]
    distinct = np.r_[np.flatnonzero(np.diff(s_sorted)), len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[distinct]
    prec = tps / (distinct + 1)
    rec = tps / n_pos
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def _bootstrap_ci(
    n_items: int,
    metric_fn,
    *,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> list[float] | None:
    if n_items < 2 or n_bootstrap < 1:
        return None
    rng = np.random.default_rng(seed)
    samples = rng.integers(0, n_items, size=(n_bootstrap, n_items))
    vals: list[float] = []
    for sample in samples:
        v = metric_fn(sample)
        if v is not None and np.isfinite(v):
            vals.append(float(v))
    if len(vals) < max(20, n_bootstrap // 10):
        return None
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return [float(lo), float(hi)]


def evaluate_detection_model(
    final_labels: dict[str, dict[str, str] | str],
    key: CoordinatorKey,
    *,
    r1_items: dict[str, WorkbookItem] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Unblind coordinator-key.json and evaluate detection model per SPEC §5.3."""
    if set(final_labels) != set(key.entries):
        raise ValueError("Коды ключа и разметки не совпадают")
    codes = sorted(set(final_labels), key=lambda c: (code_index(c) or 999999, c))

    breakdown = {
        q: {lbl: 0 for lbl in (*CANONICAL_LABELS, "Не размечено")}
        for q in ("priority", "standard")
    }
    label_counts = Counter()
    definitive_rows: list[dict[str, Any]] = []
    all_resolved_rows: list[dict[str, Any]] = []

    for code in codes:
        raw_h = final_labels[code]
        h_lbl = normalize_label(raw_h["label"] if isinstance(raw_h, dict) else raw_h)
        h_reason = _clean_text(raw_h.get("reason")) if isinstance(raw_h, dict) else ""
        k_entry = key.entries[code]
        bucket = h_lbl or "Не размечено"
        breakdown[k_entry.queue][bucket] += 1
        if not h_lbl:
            raise ValueError(f"{code} — нет итоговой метки")
        label_counts[h_lbl] += 1
        row_info = {
            "code": code,
            "queue": k_entry.queue,
            "y_pred": 1 if k_entry.queue == "priority" else 0,
            "score": k_entry.score,
            "threshold": k_entry.threshold,
            "decision": k_entry.decision,
            "external_user_id": k_entry.external_user_id,
            "username": k_entry.username,
            "group_flagged": k_entry.group_flagged,
            "human_label": h_lbl,
            "human_reason": h_reason,
            "profile_fields": r1_items[code].profile_fields if r1_items and code in r1_items else [],
        }
        all_resolved_rows.append(row_info)
        if h_lbl in (LABEL_BOT, LABEL_HUMAN):
            definitive_rows.append({**row_info, "y_true": 1 if h_lbl == LABEL_BOT else 0})

    def _binary_metrics(rows: list[dict[str, Any]], weights: np.ndarray | None = None) -> dict[str, Any]:
        if not rows:
            return {
                "n": 0,
                "tp": 0,
                "fp": 0,
                "fn": 0,
                "tn": 0,
                "precision_priority": None,
                "recall_priority": None,
                "f1_priority": None,
                "fpr_priority": None,
                "roc_auc": None,
                "pr_auc": None,
            }
        y = np.array([r["y_true"] for r in rows], dtype=int)
        pred = np.array([r["y_pred"] for r in rows], dtype=int)
        tp = int(np.sum((y == 1) & (pred == 1)))
        fp = int(np.sum((y == 0) & (pred == 1)))
        fn = int(np.sum((y == 1) & (pred == 0)))
        tn = int(np.sum((y == 0) & (pred == 0)))

        prec = float(precision_score(y, pred, sample_weight=weights, zero_division=0))
        rec = float(recall_score(y, pred, sample_weight=weights, zero_division=0))
        f1 = float(f1_score(y, pred, sample_weight=weights, zero_division=0))
        if not (tp + fp):
            prec = None
        if not (tp + fn):
            rec = None
        if not (tp + fp + fn):
            f1 = None
        if weights is None:
            neg = fp + tn
            fpr = float(fp / neg) if neg else None
        else:
            neg_w = float(np.sum(weights[y == 0]))
            fpr = float(np.sum(weights[(y == 0) & (pred == 1)]) / neg_w) if neg_w > 0 else None

        scores_avail = all(r["score"] is not None for r in rows)
        roc = pr = None
        if scores_avail and len(set(y.tolist())) == 2:
            s = np.array([float(r["score"]) for r in rows], dtype=float)
            roc = float(roc_auc_score(y, s, sample_weight=weights))
            pr = float(average_precision_score(y, s, sample_weight=weights))
        return {
            "n": len(rows),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision_priority": prec,
            "recall_priority": rec,
            "f1_priority": f1,
            "fpr_priority": fpr,
            "roc_auc": roc,
            "pr_auc": pr,
        }

    primary = _binary_metrics(definitive_rows)

    threshold_metrics = None
    if definitive_rows and all(r["score"] is not None and r["threshold"] is not None for r in definitive_rows):
        threshold_metrics = _binary_metrics([
            {**r, "y_pred": int(r["score"] >= r["threshold"])} for r in definitive_rows
        ])

    # Bootstrap 95% CI on definitive sample
    ci: dict[str, list[float] | None] = {
        "precision_priority": None,
        "recall_priority": None,
        "roc_auc": None,
        "pr_auc": None,
    }
    if len(definitive_rows) >= 2:
        y_arr = np.array([r["y_true"] for r in definitive_rows], dtype=int)
        p_arr = np.array([r["y_pred"] for r in definitive_rows], dtype=int)
        scores_ok = all(r["score"] is not None for r in definitive_rows)
        s_arr = np.array([float(r["score"]) for r in definitive_rows], dtype=float) if scores_ok else None
        n_def = len(definitive_rows)

        def _boot_prec(idx):
            sel_p = p_arr[idx]
            denom = int(np.sum(sel_p))
            if denom == 0:
                return None
            return float(np.sum(y_arr[idx] & sel_p) / denom)

        def _boot_rec(idx):
            sel_y = y_arr[idx]
            denom = int(np.sum(sel_y))
            if denom == 0:
                return None
            return float(np.sum(sel_y & p_arr[idx]) / denom)

        def _boot_roc(idx):
            if s_arr is None:
                return None
            return _fast_roc_auc(y_arr[idx], s_arr[idx])

        def _boot_pr(idx):
            if s_arr is None:
                return None
            return _fast_pr_auc(y_arr[idx], s_arr[idx])

        ci["precision_priority"] = _bootstrap_ci(n_def, _boot_prec, n_bootstrap=n_bootstrap, seed=seed)
        ci["recall_priority"] = _bootstrap_ci(n_def, _boot_rec, n_bootstrap=n_bootstrap, seed=seed + 1)
        if scores_ok:
            ci["roc_auc"] = _bootstrap_ci(n_def, _boot_roc, n_bootstrap=n_bootstrap, seed=seed + 2)
            ci["pr_auc"] = _bootstrap_ci(n_def, _boot_pr, n_bootstrap=n_bootstrap, seed=seed + 3)

    # Sensitivity check: treating Неопределённо as non-bot (conservative lower bound on precision)
    conservative_rows = [
        {**r, "y_true": 1 if r["human_label"] == LABEL_BOT else 0} for r in all_resolved_rows
    ]
    conservative = _binary_metrics(conservative_rows)

    # Population-weighted estimates if strata sizes were supplied in coordinator-key.json
    weighted = None
    if key.population_priority and key.population_standard and definitive_rows:
        n_pri = sum(1 for r in definitive_rows if r["queue"] == "priority")
        n_std = sum(1 for r in definitive_rows if r["queue"] == "standard")
        if n_pri > 0 and n_std > 0:
            w_arr = np.array(
                [
                    (key.population_priority / n_pri)
                    if r["queue"] == "priority"
                    else (key.population_standard / n_std)
                    for r in definitive_rows
                ],
                dtype=float,
            )
            weighted = {
                "population_priority": key.population_priority,
                "population_standard": key.population_standard,
                **_binary_metrics(definitive_rows, weights=w_arr),
            }

    false_positives = [r for r in definitive_rows if r["y_pred"] == 1 and r["y_true"] == 0]
    false_negatives = [r for r in definitive_rows if r["y_pred"] == 0 and r["y_true"] == 1]

    prec_val = primary["precision_priority"]
    return {
        "model_version": key.model_version,
        "threshold": key.threshold,
        "total_in_key": len(codes),
        "total_resolved": len(all_resolved_rows),
        "unresolved_count": len(codes) - len(all_resolved_rows),
        "uncertain_count": label_counts[LABEL_UNCERTAIN],
        "label_counts": dict(label_counts),
        "queue_breakdown": breakdown,
        "definitive": primary,
        "bot_share_definitive": label_counts[LABEL_BOT] / len(definitive_rows) if definitive_rows else None,
        "score_threshold": threshold_metrics,
        "bootstrap_95_ci": ci,
        "conservative_with_uncertain_as_human": conservative,
        "population_weighted": weighted,
        "target_precision": TARGET_QUEUE_PRECISION,
        "target_precision_met": (prec_val >= TARGET_QUEUE_PRECISION) if prec_val is not None else None,
        "false_positives": false_positives,
        "false_negatives": false_negatives,
    }


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value * 100:.1f} %"


def _fmt_num(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.3f}"


def _fmt_ci(ci: list[float] | None) -> str:
    if not ci:
        return "—"
    return f"[{ci[0]:.3f}; {ci[1]:.3f}]"


def render_evaluation_markdown(
    agreement: dict[str, Any],
    *,
    llm_comparison: dict[str, Any] | None = None,
    model_eval: dict[str, Any] | None = None,
    title: str = "Отчёт по разметке и проверке на Threads",
) -> str:
    """Render a reproducible Markdown report following docs/reports/ conventions."""
    lines = [f"# {title}", "", "## 1. Согласованность разметчиков", ""]
    lines.append("| Срез | Обе метки | Совпадения | κ (3 класса) | Совпадения (Бот/ост.) | κ (Бот/ост.) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for key, label in (("calibration", "Калибровка (R001–R020)"), ("main", "Основная (R021+)"), ("all", "Итого")):
        s = agreement[key]
        lines.append(
            f"| {label} | {s['both_labeled']}/{s['total_codes']} | {_fmt_pct(s['agreement_3class'])} | "
            f"{_fmt_num(s['kappa_3class'])} | {_fmt_pct(s['agreement_bot_vs_rest'])} | {_fmt_num(s['kappa_bot_vs_rest'])} |"
        )
    lines.append("")
    lines.append(
        f"Совпали сразу: **{agreement['agreed_count']}**, расхождений / неполных: **{agreement['disagreement_count']}**."
    )

    if llm_comparison is not None:
        lines.extend(["", "## 2. Сравнение с разметкой языковой модели", ""])
        lines.append(f"- Сравнено профилей: **{llm_comparison['n_compared']}**")
        lines.append(f"- Совпадение по 3 классам: **{_fmt_pct(llm_comparison['agreement_3class'])}** (κ = {_fmt_num(llm_comparison['kappa_3class'])})")
        lines.append(f"- Совпадение «Бот vs остальные»: **{_fmt_pct(llm_comparison['agreement_bot_vs_rest'])}** (κ = {_fmt_num(llm_comparison['kappa_bot_vs_rest'])})")
        m = llm_comparison["definitive_bot_metrics"]
        lines.append(
            f"- По определённым меткам (n={m['n']}): precision = {_fmt_num(m['precision'])}, "
            f"recall = {_fmt_num(m['recall'])}, F1 = {_fmt_num(m['f1'])}"
        )

    if model_eval is not None:
        d = model_eval["definitive"]
        ci = model_eval["bootstrap_95_ci"]
        lines.extend(["", "## 3. Качество модели обнаружения на Threads", ""])
        lines.append(
            f"- Размечено: **{model_eval['total_resolved']}** из {model_eval['total_in_key']} "
            f"(Бот: {model_eval['label_counts'].get(LABEL_BOT, 0)}, "
            f"Человек: {model_eval['label_counts'].get(LABEL_HUMAN, 0)}, "
            f"Неопределённо: {model_eval['uncertain_count']})."
        )
        lines.extend([
            "",
            f"Доля ботов среди определённых меток — {_fmt_pct(model_eval.get('bot_share_definitive'))}.",
            "PR-AUC рассчитана как Average Precision. Интервалы относятся к выборке без весов. "
            "При редком классе оценки нестабильны. Перенос на всю платформу не проверен.",
            "",
            "| Метрика (без «Неопределённо», n={n}) | Значение | 95 % ДИ (бутстреп) |".format(n=d["n"]),
            "|---|---:|---:|",
            f"| Precision (приоритетная очередь) | {_fmt_num(d['precision_priority'])} | {_fmt_ci(ci['precision_priority'])} |",
            f"| Recall (приоритетная очередь) | {_fmt_num(d['recall_priority'])} | {_fmt_ci(ci['recall_priority'])} |",
            f"| ROC-AUC | {_fmt_num(d['roc_auc'])} | {_fmt_ci(ci['roc_auc'])} |",
            f"| PR-AUC | {_fmt_num(d['pr_auc'])} | {_fmt_ci(ci['pr_auc'])} |",
        ])
        threshold = model_eval.get("score_threshold")
        if threshold:
            lines.append(
                f"\nПо порогу score без группового правила — precision {_fmt_num(threshold['precision_priority'])}, "
                f"recall {_fmt_num(threshold['recall_priority'])}."
            )
        if model_eval["population_weighted"]:
            w = model_eval["population_weighted"]
            lines.extend([
                "",
                (
                    f"Оценка с поправкой на стратификацию ({w['population_priority']} в приоритете / "
                    f"{w['population_standard']} в обычной): precision = {_fmt_num(w['precision_priority'])}, "
                    f"recall = {_fmt_num(w['recall_priority'])}, PR-AUC = {_fmt_num(w['pr_auc'])}."
                ),
            ])
        target_status = (
            "выполнен"
            if model_eval["target_precision_met"]
            else "не выполнен"
            if model_eval["target_precision_met"] is False
            else "—"
        )
        lines.extend([
            "",
            f"- Целевой ориентир precision ≥ {model_eval['target_precision']:.2f}: **{target_status}**.",
            (
                f"- Ложных срабатываний в приоритетной очереди (FP): **{len(model_eval['false_positives'])}**, "
                f"пропущенных ботов в обычной (FN): **{len(model_eval['false_negatives'])}**."
            ),
        ])

    return "\n".join(lines) + "\n"


def export_adjudicated_workbook(
    r1_items: list[WorkbookItem] | dict[str, WorkbookItem],
    r2_items: list[WorkbookItem] | dict[str, WorkbookItem],
    final_labels: dict[str, dict[str, str]],
) -> bytes:
    """Export coordinator consolidated workbook with R1, R2, final labels, and reasons."""
    r1_map = r1_items if isinstance(r1_items, dict) else {i.code: i for i in r1_items}
    r2_map = r2_items if isinstance(r2_items, dict) else {i.code: i for i in r2_items}
    all_codes = sorted(set(r1_map) | set(r2_map), key=lambda c: (code_index(c) or 999999, c))

    wb = Workbook()
    ws = wb.active
    ws.title = "Итоговая разметка"
    headers = [
        "Код",
        "Этап",
        "Разметчик 1",
        "Основание 1",
        "Разметчик 2",
        "Основание 2",
        "Итоговая метка",
        "Источник",
        "Причина итога",
    ]
    ws.append(headers)
    for col in range(1, len(headers) + 1):
        ws.cell(1, col).font = Font(bold=True)
        ws.cell(1, col).fill = PatternFill("solid", fgColor="EFECE4")

    source_labels = {
        "agreed": "Совпадение",
        "adjudicated": "Сверка координатора",
        "pending": "Не разобрано",
    }
    for code in all_codes:
        i1 = r1_map.get(code)
        i2 = r2_map.get(code)
        fin = final_labels.get(code, {})
        ws.append([
            code,
            "Калибровка" if is_calibration_code(code) else "Основная",
            i1.label if i1 else "",
            i1.reason if i1 else "",
            i2.label if i2 else "",
            i2.reason if i2 else "",
            fin.get("label", ""),
            source_labels.get(fin.get("source", ""), fin.get("source", "")),
            fin.get("reason", ""),
        ])

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def _build_workbook(
    rows: list[dict[str, Any]],
    materials: dict[str, list[WorkbookMaterial]],
    *,
    include_labels: bool = False,
) -> bytes:
    wb = Workbook()
    ws = wb.active
    ws.title = "Разметка"
    headers = ["Код", "Метка", "Основание", "Ник", "Имя", "Подписчики", "Описание"]
    ws.append(headers)
    for col in range(1, len(headers) + 1):
        cell = ws.cell(1, col)
        cell.font = Font(bold=True)
        cell.fill = PatternFill("solid", fgColor="EFECE4")
    for row in rows:
        ws.append([
            row["code"],
            row.get("label", "") if include_labels else "",
            row.get("reason", "") if include_labels else "",
            row["username"],
            row["display_name"],
            row["followers"],
            row["biography"],
        ])
    dv = DataValidation(type="list", formula1='"Бот,Человек,Неопределённо"', allow_blank=True)
    ws.add_data_validation(dv)
    if rows:
        dv.add(f"B2:B{len(rows) + 1}")
    ws.column_dimensions["A"].width = 10
    ws.column_dimensions["B"].width = 18
    ws.column_dimensions["C"].width = 42
    ws.column_dimensions["D"].width = 20
    ws.column_dimensions["E"].width = 22
    ws.column_dimensions["F"].width = 14
    ws.column_dimensions["G"].width = 45

    ws_mat = wb.create_sheet("Материалы")
    ws_mat.append(["Код", "Дата (UTC)", "Тип", "Текст", "Ссылка"])
    for col in range(1, 6):
        ws_mat.cell(1, col).font = Font(bold=True)
    for row in rows:
        for mat in materials.get(row["code"], []):
            r_idx = ws_mat.max_row + 1
            ws_mat.cell(r_idx, 1).value = row["code"]
            ws_mat.cell(r_idx, 2).value = mat.created_at
            ws_mat.cell(r_idx, 3).value = mat.post_type
            ws_mat.cell(r_idx, 4).value = mat.text
            link_cell = ws_mat.cell(r_idx, 5)
            if mat.url:
                link_cell.value = "Открыть"
                link_cell.hyperlink = mat.url
                link_cell.style = "Hyperlink"
    ws_mat.column_dimensions["D"].width = 64

    ws_inst = wb.create_sheet("Инструкция")
    ws_inst.append(["Критерии и порядок ручной разметки профилей Threads"])
    ws_inst.cell(1, 1).font = Font(bold=True)
    for line in DEFAULT_INSTRUCTIONS:
        r_idx = ws_inst.max_row + 1
        ws_inst.cell(r_idx, 1).value = line
        ws_inst.cell(r_idx, 1).alignment = Alignment(wrap_text=True)
    ws_inst.column_dimensions["A"].width = 95

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def generate_demo_labeling_package(
    *,
    n_items: int = 40,
    seed: int = 42,
    prefill_done: bool = False,
) -> dict[str, bytes]:
    """Generate a synthetic blind labeling package (never real user data) for UI/CLI testing."""
    if n_items < 20 or n_items % 2 != 0:
        raise ValueError("n_items должен быть чётным числом >= 20")
    rng = random.Random(seed)
    half = n_items // 2
    records = []
    for idx in range(n_items):
        is_pri = idx < half
        true_lbl = (
            LABEL_BOT if (is_pri and idx % 5 != 0) or (not is_pri and idx % 9 == 0) else LABEL_HUMAN
        )
        if idx in (7, n_items - 3):
            true_lbl = LABEL_UNCERTAIN
        score = round(
            rng.uniform(0.55, 0.94) if is_pri else rng.uniform(0.05, 0.42),
            4,
        )
        records.append({
            "true_label": true_lbl,
            "queue": "priority" if is_pri else "standard",
            "score": score,
            "username": f"demo_threads_{idx + 1:03d}",
            "display_name": (
                f"Promo Deal {idx + 1}" if true_lbl == LABEL_BOT else f"Айдана С. {idx + 1}"
            ),
            "followers": rng.randint(2, 45) if true_lbl == LABEL_BOT else rng.randint(80, 1400),
            "biography": (
                "Выгодные акции и быстрый доход по ссылке в шапке"
                if true_lbl == LABEL_BOT
                else "Алматы · дизайн, бег и кофе"
            ),
        })
    rng.shuffle(records)

    r1_rows, r2_rows, llm_rows = [], [], []
    materials: dict[str, list[WorkbookMaterial]] = {}
    key_entries: dict[str, dict[str, Any]] = {}

    for pos, rec in enumerate(records, 1):
        code = f"R{pos:03d}"
        is_bot = rec["true_label"] == LABEL_BOT
        is_unc = rec["true_label"] == LABEL_UNCERTAIN
        posts = (
            [
                WorkbookMaterial(
                    created_at=f"2026-12-10T10:0{pos % 9}:00Z",
                    post_type="reply",
                    text="Отличное предложение! Переходите по ссылке https://promo.example/deal #выгода",
                    url=f"https://www.threads.net/@{rec['username']}/post/demo{pos}a",
                ),
                WorkbookMaterial(
                    created_at=f"2026-12-10T10:1{pos % 9}:00Z",
                    post_type="reply",
                    text="Отличное предложение! Переходите по ссылке https://promo.example/deal #выгода",
                    url=f"https://www.threads.net/@{rec['username']}/post/demo{pos}b",
                ),
            ]
            if is_bot
            else [
                WorkbookMaterial(
                    created_at=f"2026-12-10T12:0{pos % 9}:00Z",
                    post_type="reply",
                    text=(
                        "Поддерживаю"
                        if is_unc
                        else "Вчера пробовал такой маршрут на Кок-Жайляу, снег уже плотный, лучше идти утром."
                    ),
                    url=f"https://www.threads.net/@{rec['username']}/post/demo{pos}a",
                )
            ]
        )
        materials[code] = posts

        base_row = {
            "code": code,
            "username": rec["username"],
            "display_name": rec["display_name"],
            "followers": rec["followers"],
            "biography": rec["biography"],
        }
        r1_lbl = rec["true_label"]
        r2_lbl = rec["true_label"]
        if pos in (4, 15, 25):
            r2_lbl = LABEL_UNCERTAIN if r1_lbl != LABEL_UNCERTAIN else LABEL_HUMAN
        llm_lbl = rec["true_label"]
        if pos in (6, 28):
            llm_lbl = LABEL_HUMAN if llm_lbl == LABEL_BOT else LABEL_BOT

        r1_rows.append({
            **base_row,
            "label": r1_lbl,
            "reason": "Шаблонные повторяющиеся ответы со ссылкой" if r1_lbl == LABEL_BOT else "Содержательный ответ по теме ветки" if r1_lbl == LABEL_HUMAN else "Слишком мало контекста",
        })
        r2_rows.append({
            **base_row,
            "label": r2_lbl,
            "reason": "Дубликаты и рекламная ссылка" if r2_lbl == LABEL_BOT else "Живое обсуждение личного опыта" if r2_lbl == LABEL_HUMAN else "Недостаточно данных для вывода",
        })
        llm_rows.append({
            **base_row,
            "label": llm_lbl,
            "reason": "LLM preliminary annotation",
        })
        key_entries[code] = {
            "code": code,
            "external_user_id": f"demo-{pos:03d}",
            "username": rec["username"],
            "queue": rec["queue"],
            "score": rec["score"],
            "threshold": 0.4543,
            "decision": "priority_review" if rec["queue"] == "priority" else "standard_review",
        }

    return {
        "reviewer-1.xlsx": _build_workbook(r1_rows, materials, include_labels=prefill_done),
        "reviewer-2.xlsx": _build_workbook(r2_rows, materials, include_labels=prefill_done),
        "llm-annotator.xlsx": _build_workbook(llm_rows, materials, include_labels=True),
        "coordinator-key.json": json.dumps(
            {
                "model_version": "profile-review-v2-demo",
                "threshold": 0.4543,
                "population": {"priority": half * 10, "standard": half * 100},
                "items": key_entries,
            },
            indent=2,
            ensure_ascii=False,
        ).encode("utf-8"),
    }
