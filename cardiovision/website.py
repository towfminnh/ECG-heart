"""Server-rendered portfolio pages and static assets."""

import json
import os
from html import escape
from pathlib import Path
from string import Template

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from cardiovision.inference import LABELS, LEADS, MODEL_VERSION, REVISION, THRESHOLDS, verified_bytes

WEB = Path(__file__).with_name("web")
EVIDENCE = WEB.parent.parent / "docs" / "evidence" / "fold10.json"
CASE_EVIDENCE = EVIDENCE.with_name("fold10-case.json")
CASE_SHA256 = "9991dd152068b0a48001abf169b3499442ff49be0f41f83b1b3ad5fbbe8428fd"
NAV = {"/": ("Demo", "Demo"), "/evaluation": ("Đánh giá", "Evaluation"), "/api-docs": ("Tài liệu API", "API Docs")}
LABEL_NAMES = ("Normal", "Myocardial infarction", "ST/T changes", "Conduction disturbance", "Hypertrophy")
LABEL_NAMES_VI = ("Bình thường", "Nhồi máu cơ tim", "Thay đổi ST/T", "Rối loạn dẫn truyền", "Phì đại")


def render(path: str, page: str, *, portal=False, **values) -> HTMLResponse:
    navigation = []
    links = NAV | ({"/workspace": ("Workspace", "Workspace")} if portal else {})
    for href, (vi, en) in links.items():
        current = ' aria-current="page"' if href == path else ""
        navigation.append(f'<a href="{href}"{current} data-en="{en}">{vi}</a>')
    content = Template((WEB / f"{page}.html").read_text()).substitute(values)
    title, title_en = links[path]
    html = Template((WEB / "layout.html").read_text()).substitute(
        title=title, title_en=title_en, content=content, navigation="".join(navigation), revision=REVISION,
        portal_marker="yes" if portal else "no",
    )
    return HTMLResponse(html)


def render_case() -> str:
    try:
        case = json.loads(verified_bytes(CASE_EVIDENCE, CASE_SHA256))
    except ValueError:
        return ""
    threshold = THRESHOLDS[LABELS.index("HYP")]
    if case["model_version"] != MODEL_VERSION or case["threshold"] != threshold or case["score"] >= threshold:
        return ""
    return Template((WEB / "fold10-case.html").read_text()).substitute(
        record=Path(case["record"]).name, score=f'{case["score"]:.4f}', threshold=f"{threshold:.2f}",
    )


def mount_website(app: FastAPI, *, portal=False) -> None:
    app.mount("/assets", StaticFiles(directory=WEB / "assets"), name="website-assets")

    @app.get("/", include_in_schema=False)
    def demo_page():
        leads = "".join(
            f'<option{" selected" if lead == "II" else ""}>{lead}</option>' for lead in LEADS
        )
        scores = "".join(
            f'<div class="score"><dt><strong>{code}</strong><span data-en="{en}">{vi}</span></dt>'
            f'<dd><output id="score-{code}" aria-label="Điểm {code}" data-en-label="{code} score">—</output>'
            f'<span data-cutoff="{cutoff:.2f}">{cutoff:.2f}</span></dd></div>'
            for code, vi, en, cutoff in zip(LABELS, LABEL_NAMES_VI, LABEL_NAMES, THRESHOLDS, strict=True)
        )
        private_link = '<a class="text-link" href="/workspace?next=test" data-en="Test your JSON">Thử JSON của bạn</a>' if portal else ""
        case = render_case()
        case_link = '<a class="text-link" href="#fold10-case" data-en="See the Fold-10 error ↓">Xem ca sai ở Fold-10 ↓</a>' if case else ""
        return render("/", "demo", portal=portal, leads=leads, scores=scores, private_link=private_link,
                      case=case, case_link=case_link)

    @app.get("/evaluation", include_in_schema=False)
    def evaluation_page():
        data = json.loads(EVIDENCE.read_bytes())
        rows = []
        per_label = data["per_label"]
        for label, metrics in per_label.items():
            rows.append(
                f'<tr><th scope="row">{escape(label)}</th><td>{metrics["threshold"]:.2f}</td>'
                f'<td>{metrics["support"]:,}</td><td>{metrics["auroc"]:.4f}</td>'
                f'<td>{metrics["average_precision"]:.4f}</td><td>{metrics["f1"]:.4f}</td>'
                f'<td>{metrics["fp"]:,}</td><td>{metrics["fn"]:,}</td></tr>'
            )
        errors = data["record_errors"]
        return render(
            "/evaluation", "evaluation", portal=portal, rows="".join(rows),
            auroc=f'{data["macro_auroc"]:.4f}', f1=f'{data["macro_f1"]:.4f}',
            ap=f'{data["macro_average_precision"]:.4f}', exact_match=f'{data["exact_match"]:.2%}',
            hamming=f'{data["hamming_loss"]:.2%}', records=f'{data["evaluated_records"]:,}',
            fold_records=f'{data["fold_records"]:,}', patients=f'{data["evaluated_patients"]:,}',
            excluded=data["excluded_without_diagnostic_superclass"],
            hyp_fp=per_label["HYP"]["fp"], hyp_fn=per_label["HYP"]["fn"], cd_fn=per_label["CD"]["fn"],
            norm_fpr=f'{per_label["NORM"]["false_positive_rate"]:.1%}',
            matched=f'{errors["exact_match"]:,}', extra=f'{errors["extra_only"]:,}',
            missing=f'{errors["missing_only"]:,}', both=f'{errors["extra_and_missing"]:,}',
        )

    @app.get("/evaluation/evidence.json", include_in_schema=False)
    def evaluation_evidence():
        return FileResponse(EVIDENCE, media_type="application/json")

    @app.get("/api-docs", include_in_schema=False)
    def api_guide(request: Request):
        key_link = '<a class="button outline" href="/workspace?next=keys" data-en="Create API key">Tạo API key</a>' if portal else ""
        origin = os.environ.get("CARDIO_PORTAL_ORIGIN") or f"http://127.0.0.1:{request.url.port or (8001 if portal else 8000)}"
        return render(
            "/api-docs", "api-docs", portal=portal, model_version=MODEL_VERSION,
            base_url=escape(origin.rstrip("/")), key_link=key_link,
        )

    if portal:
        @app.get("/workspace", include_in_schema=False)
        def workspace_page():
            return render("/workspace", "workspace", portal=True)
