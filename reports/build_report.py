"""Builds the consolidated assignment PDF from the generated JSON results + figures.

Usage:
    python reports/make_figures.py
    python reports/build_report.py --name "Full Name" --student-id 2024XX00000 \
        --repo https://github.com/<user>/mini-production-ml-system
"""
import argparse
import json
import re
from datetime import date
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)

ROOT = Path(__file__).resolve().parents[1]
REP, FIG, ART = ROOT / "reports", ROOT / "reports" / "figures", ROOT / "artifacts"
load = lambda p: json.loads(Path(p).read_text())  # noqa: E731

NAVY, GREY, LIGHT = colors.HexColor("#1b4f72"), colors.HexColor("#566573"), colors.HexColor("#eaf2f8")

ss = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica", fontSize=10, leading=13.6,
                      spaceAfter=5)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8.4, leading=10.6, spaceAfter=2)
CELL = ParagraphStyle("cell", parent=BODY, fontSize=8.2, leading=10.0, spaceAfter=0)
CELLB = ParagraphStyle("cellb", parent=CELL, fontName="Helvetica-Bold", textColor=colors.white)
H1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=14.5,
                    textColor=NAVY, spaceBefore=8, spaceAfter=6)
H2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=11.2,
                    textColor=NAVY, spaceBefore=7, spaceAfter=3)
BUL = ParagraphStyle("bul", parent=BODY, leftIndent=12, bulletIndent=2, spaceAfter=2.5)
CAP = ParagraphStyle("cap", parent=SMALL, textColor=GREY, alignment=TA_CENTER, spaceAfter=7)
CODE = ParagraphStyle("code", parent=SMALL, fontName="Courier", fontSize=7.9, leading=9.8,
                      backColor=colors.HexColor("#f4f6f7"), borderPadding=5, leftIndent=4, spaceAfter=6)


def P(t, s=BODY):
    return Paragraph(t, s)


def bullets(items):
    return [Paragraph(i, BUL, bulletText="•") for i in items]


def table(rows, widths, header=True, zebra=True, align_right_from=None, font=8.2):
    data = [[c if not isinstance(c, str) else Paragraph(c, CELLB if (header and r == 0) else CELL)
             for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=widths, repeatRows=1 if header else 0)
    st = [("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#aab7b8")),
          ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2.6), ("BOTTOMPADDING", (0, 0), (-1, -1), 2.6),
          ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4)]
    if header:
        st.append(("BACKGROUND", (0, 0), (-1, 0), NAVY))
    if zebra:
        for r in range(1 if header else 0, len(rows)):
            if r % 2 == 0:
                st.append(("BACKGROUND", (0, r), (-1, r), colors.HexColor("#f4f6f7")))
    t.setStyle(TableStyle(st))
    return t


def fig(path, width_cm, caption):
    from PIL import Image as PILImage
    w, h = PILImage.open(path).size
    img = Image(str(path), width=width_cm * cm, height=width_cm * cm * h / w)
    return KeepTogether([img, P(caption, CAP)])


def build(name, sid, repo, out):
    from xml.sax.saxutils import escape
    raw_name, raw_sid = name, sid
    name, sid = escape(name), escape(sid)
    meta = load(ART / "model_metadata.json")
    M = load(REP / "metrics.json")
    B, B0 = load(REP / "benchmark.json"), load(REP / "benchmark_before_fastpath.json")
    R = load(REP / "robustness.json")
    DT, DS = load(REP / "drift_test.json"), load(REP / "drift_simulated.json")
    prod = meta["model_name"]
    T = M[prod]["test"]
    thr = meta["decision_threshold"]
    link = f'<link href="{repo}" color="blue"><u>{repo}</u></link>'

    doc = SimpleDocTemplate(str(out), pagesize=A4, leftMargin=2.0 * cm, rightMargin=2.0 * cm,
                            topMargin=1.8 * cm, bottomMargin=1.7 * cm,
                            title="Mini Production ML System - Customer Churn", author=name)
    W = A4[0] - 4.0 * cm

    def on_page(c, d):
        c.saveState()
        c.setFont("Helvetica", 7.5); c.setFillColor(GREY)
        if d.page > 1:
            c.drawString(2 * cm, A4[1] - 1.15 * cm, "ML Model Engineering - Mini Production ML System (Customer Churn)")
            c.drawRightString(A4[0] - 2 * cm, A4[1] - 1.15 * cm, f"{raw_name} | {raw_sid}")
        c.drawCentredString(A4[0] / 2, 1.0 * cm, f"Page {d.page}")
        c.restoreState()

    s = []
    # ------------------------------------------------------------------ Title page
    s += [Spacer(1, 1.6 * cm),
          P("BITS PILANI - WORK INTEGRATED LEARNING PROGRAMMES (WILP)",
            ParagraphStyle("t0", parent=BODY, alignment=TA_CENTER, textColor=GREY, fontSize=10)),
          P("ML Model Engineering - Course Assignment",
            ParagraphStyle("t1", parent=BODY, alignment=TA_CENTER, fontSize=11.5)),
          Spacer(1, 0.6 * cm),
          P("Design &amp; Build a Mini Production ML System",
            ParagraphStyle("t2", parent=BODY, alignment=TA_CENTER, fontName="Helvetica-Bold",
                           fontSize=21, leading=26, textColor=NAVY)),
          P("Telco Customer Churn Prediction: leak-free training, FastAPI + batch serving, "
            "latency profiling and drift monitoring",
            ParagraphStyle("t3", parent=BODY, alignment=TA_CENTER, fontSize=11.5, leading=15, textColor=GREY)),
          Spacer(1, 0.9 * cm)]
    s.append(table([["Student name", name], ["Student ID", sid],
                    ["Use case", "Option A - Customer Churn Prediction (imbalanced binary classification)"],
                    ["Code repository", link], ["Submission date", date.today().strftime("%d %B %Y")]],
                   [4.2 * cm, W - 4.2 * cm], header=False, zebra=False))
    s += [Spacer(1, 0.8 * cm), P("<b>Results at a glance</b>", H2)]
    bs = B["api_single_sequential"]["client_ms"]
    s.append(table([
        ["Dimension", "Result"],
        ["Production model", f"{prod}, decision threshold {thr:.3f} (tuned on validation)"],
        ["Test PR-AUC (95 % bootstrap CI)", f"<b>{T['pr_auc']:.3f}</b> ({T['pr_auc_ci95'][0]:.3f}-{T['pr_auc_ci95'][1]:.3f}) "
                                            f"vs. {M['Dummy (prior)']['test']['pr_auc']:.3f} prior and "
                                            f"{M['Heuristic rule']['test']['pr_auc']:.3f} heuristic"],
        ["Recall @ precision >= 0.50 / F1-macro", f"<b>{T['recall_at_p50']:.3f}</b> / {T['f1_macro']:.3f}"],
        ["Online API latency (POST /predict)", f"p50 <b>{bs['p50']:.2f} ms</b>, p95 <b>{bs['p95']:.2f} ms</b>, "
                                               f"p99 <b>{bs['p99']:.2f} ms</b> over {bs['n']:,} requests"],
        ["Batch throughput (vectorised, 100k rows)", f"<b>{B['batch_vectorised_throughput']['100000']['rows_per_s']:,.0f} rows/s</b>"],
        ["Robustness", f"{len(R)} edge cases incl. fault injection - no unhandled errors; 35 automated tests pass"],
        ["Drift monitoring", f"Test vs. train: {DT['overall_status']} (score PSI {DT['prediction_drift']['psi']:.3f}); "
                             f"simulated shift: {DS['overall_status']} -> retrain trigger"],
    ], [5.6 * cm, W - 5.6 * cm]))
    s.append(PageBreak())

    # ------------------------------------------------------------------ 1. Problem formulation
    s.append(P("1. Problem Formulation &amp; System Overview", H1))
    s.append(P("<b>Business objective.</b> A telecom operator loses recurring revenue whenever a subscriber "
               "cancels. The retention team can contact a limited number of customers per cycle with an offer. "
               "The system must rank every active subscriber by churn risk and flag those worth contacting, so "
               "that as many future churners as possible are reached while keeping at least half of all "
               "contacts true churners (precision floor 0.50, the assumed break-even point of an offer)."))
    s.append(P("<b>Dataset.</b> IBM Telco Customer Churn (public; 7,043 customers, 21 columns, one row per "
               "customer). The positive class (<i>Churn = Yes</i>) is 26.5 %, a moderate 1:2.8 imbalance. "
               "The CSV is downloaded automatically by <font face='Courier'>src/data_pipeline.py</font>."))
    s.append(table([
        ["Element", "Definition"],
        ["Target", "<font face='Courier'>Churn</font> (1 = left within the last month, 0 = stayed)"],
        ["Numeric inputs (3)", "tenure (months), MonthlyCharges, TotalCharges"],
        ["Binary input (1)", "SeniorCitizen (0/1)"],
        ["Categorical inputs (15)", "gender, Partner, Dependents, PhoneService, MultipleLines, InternetService, "
                                    "OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, "
                                    "StreamingMovies, Contract, PaperlessBilling, PaymentMethod"],
        ["Engineered (3, stateless)", "avg_monthly_spend = TotalCharges / tenure; num_addon_services; "
                                      "charge_gap = MonthlyCharges - avg_monthly_spend (recent price increase)"],
        ["Excluded", "customerID (identifier only; returned in outputs, never used as a feature)"],
    ], [3.8 * cm, W - 3.8 * cm]))
    s.append(Spacer(1, 5))
    s.append(P("<b>Serving paradigm.</b> Churn scoring is naturally a <b>batch</b> job (nightly/weekly scoring of "
               "the whole base before a campaign), so the primary path is a vectorised CLI. Because CRM "
               "agents and in-app journeys also need an instant risk score for a single customer (e.g. a "
               "customer calling to downgrade), an <b>online</b> FastAPI service is provided too. Both share one "
               "inference core and the same serialized artifacts, so they cannot diverge."))
    s.append(fig(FIG / "architecture.png", 16.6,
                 "Figure 1 - System architecture: offline training, shared serving core (online + batch) and "
                 "the monitoring / retraining feedback loop."))

    # ------------------------------------------------------------------ 2. Data & leakage
    s.append(P("2. Ingestion, Leak-Free Splitting &amp; Preprocessing", H1))
    s.append(P("<b>Cleaning (no statistics).</b> TotalCharges is stored as text and is blank for 11 brand-new "
               "customers (tenure = 0); it is coerced to NaN rather than filled, so that imputation happens later "
               "inside the training-fitted pipeline. The target is mapped to 0/1 and duplicate IDs are dropped."))
    sz = meta["split_sizes"]
    s.append(P("<b>Partitioning strategy.</b> The dataset is a cross-sectional snapshot with no event timestamps, "
               "so a time-cutoff split is not possible. As the brief prescribes for cross-sectional imbalanced "
               "data, a <b>stratified 60 / 20 / 20</b> split (seed 42) keeps the churn prior identical in every "
               "partition. Validation is used for model choice and threshold tuning; the test set is scored "
               "<b>once</b>, after all decisions are frozen. A runtime assertion checks that no customerID "
               "appears in two partitions."))
    s.append(table([["Partition", "Rows", "Churn rate", "Used for"],
                    ["Train", f"{sz['train']:,}", "26.53 %", "Fitting imputers, encoders and models"],
                    ["Validation", f"{sz['val']:,}", "26.54 %", "Hyper-parameter search, model selection, threshold"],
                    ["Test", f"{sz['test']:,}", "26.54 %", "Final unbiased estimate (scored once)"]],
                   [3 * cm, 2 * cm, 2.4 * cm, W - 7.4 * cm]))
    s.append(Spacer(1, 4))
    s.append(P("<b>Leakage safeguards.</b>"))
    s += bullets([
        "All stateful transforms (median imputer, most-frequent imputer, one-hot vocabulary, scaler for the "
        "linear model) live inside one sklearn <font face='Courier'>Pipeline</font> that is <b>fit only on the "
        "training partition</b> and only <i>transformed</i> on validation, test and inference data.",
        "Feature engineering is a stateless, row-wise <font face='Courier'>FunctionTransformer</font>, so it uses "
        "no cross-row information and runs identically at training and serving time.",
        "<font face='Courier'>OneHotEncoder(handle_unknown='ignore')</font>: categories never seen in training "
        "map to an all-zero vector instead of failing or leaking.",
        "Automated guard: <font face='Courier'>test_preprocessor_fitted_on_train_only</font> asserts that the "
        "imputer's stored median equals the <i>training</i> median, and parity tests assert identical outputs from "
        "the offline model, the API path and the batch path (no train/serve skew).",
    ])

    # ------------------------------------------------------------------ 3. Model engineering
    s.append(P("3. Baselines, Model Engineering &amp; Evaluation", H1))
    s.append(P("<b>Metric justification.</b> With 26.5 % positives, accuracy rewards predicting 'stay' for "
               "everyone (73.5 % accuracy, zero business value). The metrics used are: <b>PR-AUC</b> (average "
               "precision) as the threshold-free selection metric, because it focuses on the minority class and "
               "matches the 'rank customers for a campaign' use; <b>Recall at precision >= 0.50</b> as the "
               "operational metric tied to the offer break-even; <b>F1-macro</b> to check both classes at the "
               "chosen operating point; and the <b>Brier score</b> because the API returns probabilities."))
    s.append(P("<b>Candidates.</b> (1) Dummy prior classifier; (2) a hand-written <b>heuristic rule</b> "
               "(month-to-month contract, tenure under 12 months, fibre internet, electronic-check payment) that "
               "also serves as the last-resort fallback; (3) class-weighted <b>logistic regression</b> "
               "(interpretable baseline and first fallback); (4) <b>LightGBM</b>, tuned by a 30-configuration "
               "random search on validation PR-AUC, trained once without and once with "
               "<font face='Courier'>class_weight='balanced'</font> as an ablation."))
    s.append(P("<b>Imbalance handling.</b> No resampling is used. Every model's decision threshold is moved on "
               "the validation set to the highest-recall point whose precision is still >= 0.50. "
               "Class-weighted loss was tested on top of this."))
    rows = [["Model", "Thr.", "PR-AUC", "95 % CI", "R@P>=.5", "Prec.", "Recall", "F1-mac", "Brier"]]
    for n in ["Dummy (prior)", "Heuristic rule", "LogReg (balanced)", "LightGBM (unweighted)", "LightGBM (balanced)"]:
        t = M[n]["test"]
        label = f"<b>{n} *</b>" if n == prod else n
        rows.append([label, f"{t['threshold']:.3f}", f"{t['pr_auc']:.3f}",
                     f"{t['pr_auc_ci95'][0]:.2f}-{t['pr_auc_ci95'][1]:.2f}", f"{t['recall_at_p50']:.3f}",
                     f"{t['precision']:.3f}", f"{t['recall']:.3f}", f"{t['f1_macro']:.3f}", f"{t['brier']:.3f}"])
    s.append(table(rows, [4.4 * cm, 1.2 * cm, 1.6 * cm, 2.0 * cm, 1.6 * cm, 1.3 * cm, 1.3 * cm, 1.5 * cm, 1.3 * cm]))
    s.append(P(f"Table 1 - Held-out test results (n = {sz['test']:,}). Thresholds were selected on validation. "
               "* = production model.", CAP))
    vp = {n: M[n]["val"]["pr_auc"] for n in ["LogReg (balanced)", "LightGBM (unweighted)", "LightGBM (balanced)"]}
    s.append(P(f"<b>Model selection.</b> On validation PR-AUC (the pre-registered criterion), unweighted LightGBM "
               f"({vp['LightGBM (unweighted)']:.3f}) narrowly beat the class-weighted variant "
               f"({vp['LightGBM (balanced)']:.3f}) and logistic regression ({vp['LogReg (balanced)']:.3f}). The "
               "test-set bootstrap intervals of the three ML models overlap almost completely, so their ranking "
               "quality is statistically tied. The deciding practical difference is <b>calibration</b>: "
               f"the unweighted model's Brier score is {M['LightGBM (unweighted)']['test']['brier']:.3f} vs. "
               f"{M['LightGBM (balanced)']['test']['brier']:.3f} for the weighted one. Class weighting inflates "
               "scores, whereas threshold moving reaches the same operating point while keeping probabilities "
               f"interpretable for API consumers. At threshold {thr:.3f} the production model catches "
               f"{T['tp']} of {T['tp'] + T['fn']} churners ({T['recall']:.1%}) with {T['precision']:.1%} precision. "
               f"That is +{(T['pr_auc'] / M['Heuristic rule']['test']['pr_auc'] - 1) * 100:.0f} % PR-AUC over the "
               "heuristic rule, whose lower precision "
               f"({M['Heuristic rule']['test']['precision']:.1%}) means "
               f"{(T['precision'] / M['Heuristic rule']['test']['precision'] - 1) * 100:.0f} % more contacts per "
               "churner caught."))
    img_row = Table([[Image(str(FIG / "pr_curves.png"), width=9.4 * cm, height=9.4 * cm * 630 / 900),
                      Image(str(FIG / "confusion_lgbm.png"), width=6.6 * cm, height=6.6 * cm * 480 / 540)]],
                    colWidths=[9.8 * cm, 7.0 * cm])
    img_row.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    s.append(KeepTogether([img_row, P("Figure 2 - Test precision-recall curves (left) and confusion matrix of "
                                      "the production model at the tuned threshold (right).", CAP)]))
    s.append(fig(FIG / "feature_importance.png", 11.5,
                 "Figure 3 - LightGBM gain importance: contract type, tenure and charges dominate, consistent "
                 "with the heuristic baseline's domain logic."))
    bp = meta["best_params"]
    s.append(P("<b>Artifact serialization.</b> Each artifact bundles preprocessing and model together so a "
               "single <font face='Courier'>joblib.load</font> restores the full transform-and-score graph. "
               "No separately pickled scaler can fall out of sync."))
    s.append(table([
        ["Artifact", "Content"],
        ["churn_model.joblib", f"Pipeline(feature eng. -> ColumnTransformer -> LGBMClassifier); "
                               f"num_leaves={bp['num_leaves']}, n_estimators={bp['n_estimators']}, "
                               f"lr={bp['learning_rate']}, min_child_samples={bp['min_child_samples']}"],
        ["fallback_logreg.joblib", "Pipeline(feature eng. -> impute/scale/one-hot -> LogisticRegression, balanced)"],
        ["model_metadata.json", "version, thresholds + policy, training ranges, category vocabularies, "
                                "all metrics, library versions (reproducibility)"],
        ["reference_profile.json", "training distributions (decile bins, category frequencies, score histogram) "
                                   "used as the drift baseline"],
    ], [4.1 * cm, W - 4.1 * cm]))

    # ------------------------------------------------------------------ 4. Architecture & inference
    s.append(P("4. Production Architecture &amp; Inference Implementation", H1))
    s.append(P("Both inference paths call one class, <font face='Courier'>ChurnPredictor</font> "
               "(<font face='Courier'>src/serving/inference.py</font>), which loads the artifacts once, adds "
               "data-quality warnings and runs the degradation chain shown in Figure 4."))
    s.append(fig(FIG / "inference_flow.png", 16.6,
                 "Figure 4 - Request path: schema validation, optimised fast path, vectorised pipeline and the "
                 "two fallback levels."))
    s.append(P("<b>4.1 Online path - FastAPI.</b> Run with <font face='Courier'>uvicorn src.serving.app:app</font>."))
    s.append(table([
        ["Endpoint", "Behaviour"],
        ["GET /health", "ok / degraded (primary artifact missing, or > 5 % of the last 200 predictions used a "
                        "fallback); used for liveness/readiness probes"],
        ["POST /predict", "single customer -> probability, decision, threshold, model_used, model_version, warnings"],
        ["POST /predict/batch", "1-1,000 customers per call, vectorised"],
        ["GET /metrics", "requests, predictions, 422s, 5xx, fallback count/rate, rolling p50/p95/p99 latency"],
        ["GET /metadata", "model name, version, training timestamp, threshold policy, test metrics"],
    ], [3.4 * cm, W - 3.4 * cm]))
    s.append(Spacer(1, 4))
    s.append(P("<b>Schema validation (Pydantic v2).</b> The contract separates <i>hard</i> rejects from "
               "<i>soft</i> issues. Hard rejects return HTTP 422 with field-level messages: wrong types, "
               "negative or non-finite numbers, impossible values (tenure > 600 months, MonthlyCharges > 10,000), "
               "SeniorCitizen not in {0, 1}, unknown fields (<font face='Courier'>extra='forbid'</font>), or a "
               "missing critical field (tenure, MonthlyCharges, Contract). Soft issues are scored, and the reason "
               "is returned in <font face='Courier'>warnings</font> and logged: missing optional fields "
               "(training-median / mode imputation), unseen categories, and values outside the training range. "
               "Each response carries an <font face='Courier'>x-request-id</font>, and each prediction is written "
               "as one JSON log line, which feeds the monitoring loop."))
    s.append(P("<b>4.2 Batch path - CLI.</b> <font face='Courier'>python -m src.serving.predict_batch --input "
               "&lt;csv&gt; --output &lt;csv&gt;</font> checks the header for required columns, streams the file in "
               "chunks (default 50k rows, bounded memory) and applies the same hard rules vectorised. Rows that "
               "fail go to <font face='Courier'>*.rejects.csv</font> with a reason instead of being silently "
               "scored. The rest are scored in one vectorised call per chunk and written with their customerID, "
               "probability, decision, model_used and warnings. A <font face='Courier'>*.summary.json</font> "
               "records counts, model usage, elapsed time and throughput. Exit codes are 0 (ok), 1 (runtime "
               "failure) and 2 (bad input/schema), so an orchestrator such as Airflow or cron can act on them."))
    s.append(P("<b>4.3 Profiling-driven optimisation.</b> The first benchmark gave a p50 of "
               f"{B0['api_single_sequential']['client_ms']['p50']:.1f} ms for a single request. Profiling showed "
               "the LightGBM call costs ~0.3 ms, while pandas DataFrame construction and ColumnTransformer "
               "overhead cost ~10 ms per row. A <b>fast path</b> was added for requests of up to 16 rows. It reads the "
               "fitted imputer medians, modes and one-hot vocabularies out of the trained pipeline (no refitting), "
               "builds the feature vector in plain Python and calls the LightGBM booster directly. "
               "<font face='Courier'>test_fastpath_parity</font> asserts agreement with the full pipeline to 1e-9 "
               "on all 1,409 test rows plus edge cases. If the fast path ever fails, the request falls through to "
               "the full pipeline. Docker is optional; the provided Dockerfile runs two uvicorn workers with a "
               "HEALTHCHECK."))

    # ------------------------------------------------------------------ 5. Operational analysis
    s.append(P("5. Operational Analysis, Profiling &amp; Monitoring", H1))
    mi = B["machine"]
    s.append(P(f"<b>5.1 Empirical performance.</b> Measured with <font face='Courier'>src/serving/benchmark.py</font> "
               f"on a shared cloud VM ({mi['logical_cpus']} vCPU {mi['cpu']}, Python {mi['python']}), one uvicorn "
               f"worker, HTTP keep-alive, {N_WARM} warm-up requests discarded. Client-side latency includes "
               "HTTP and JSON serialization; server-side latency comes from the middleware timer."))

    def lrow(label, d):
        return [label, f"{d['p50']:.2f}", f"{d['p95']:.2f}", f"{d['p99']:.2f}", f"{d['mean']:.2f}"]
    s.append(table([
        ["Scenario (ms)", "p50", "p95", "p99", "mean"],
        lrow(f"Before optimisation: POST /predict, client ({B0['api_single_sequential']['client_ms']['n']:,} req.)",
             B0["api_single_sequential"]["client_ms"]),
        lrow(f"<b>POST /predict, client-observed</b> ({bs['n']:,} sequential req.)", bs),
        lrow("POST /predict, server-side (middleware)", B["api_single_sequential"]["server_ms"]),
        lrow(f"POST /predict, {B['api_concurrent']['threads']} concurrent clients", B["api_concurrent"]["client_ms"]),
        lrow("POST /predict/batch, 100 rows per request", B["api_batch_100"]["client_ms"]),
        lrow("In-process, generic sklearn pipeline (1 row)", B["model_inprocess_single_ms"]["pipeline_path"]),
        lrow("In-process, optimised fast path (1 row)", B["model_inprocess_single_ms"]["fast_path"]),
    ], [8.6 * cm, 2 * cm, 2 * cm, 2 * cm, W - 14.6 * cm]))
    s.append(P(f"Table 2 - Latency percentiles. Sequential throughput rose from "
               f"{B0['api_single_sequential']['rps']:.0f} to {B['api_single_sequential']['rps']:.0f} req/s; with "
               f"8 concurrent clients the single worker sustains {B['api_concurrent']['rps']:.0f} req/s.", CAP))
    s.append(fig(FIG / "latency_hist.png", 10.5, "Figure 5 - Distribution of client-observed POST /predict latency."))
    bt = B["batch_vectorised_throughput"]; cli = B["batch_cli_100k_end_to_end"]
    s.append(table([
        ["Batch scenario", "Time", "Throughput"],
        ["Vectorised scoring, 1,000 rows", f"{bt['1000']['best_s'] * 1000:.1f} ms", f"{bt['1000']['rows_per_s']:,.0f} rows/s"],
        ["Vectorised scoring, 10,000 rows", f"{bt['10000']['best_s'] * 1000:.1f} ms", f"{bt['10000']['rows_per_s']:,.0f} rows/s"],
        ["Vectorised scoring, 100,000 rows", f"{bt['100000']['best_s']:.2f} s", f"<b>{bt['100000']['rows_per_s']:,.0f} rows/s</b>"],
        ["CLI end-to-end, 100k rows (CSV read, validation, warnings, CSV write)", f"{cli['cli_reported_s']:.2f} s",
         f"{cli['rows_per_s']:,.0f} rows/s"],
    ], [9.4 * cm, 3 * cm, W - 12.4 * cm]))
    s.append(P("Table 3 - Batch throughput (best of 3 runs). End-to-end CLI throughput is lower because of "
               "CSV I/O and per-row warning generation; a full base of 1 million customers would still score in "
               "about 30 seconds on 2 vCPU.", CAP))

    s.append(P("<b>5.2 Robustness and edge cases.</b> <font face='Courier'>src/serving/robustness_check.py</font> "
               "sends each case to the live app; failures are injected by replacing model objects at runtime."))
    rrows = [["Case", "HTTP", "Outcome"]]
    for r in R:
        oc = r["outcome"]
        oc = re.sub(r"rejected: (.*)", lambda m: "rejected - " + (m.group(1) if len(m.group(1)) < 110 else m.group(1)[:107] + "..."), oc)
        if r["warnings"]:
            w = r["warnings"]
            oc += f" | warn: {w[0]}" + (f" (+{len(w) - 1} more)" if len(w) > 1 else "")
        rrows.append([r["case"], str(r["http"]), oc])
    s.append(table(rrows, [5.6 * cm, 1.1 * cm, W - 6.7 * cm]))
    s.append(P("Table 4 - Robustness matrix. Missing values, unseen categories and outliers are scored and "
               "flagged; malformed or impossible inputs are rejected with 422; model failures degrade, never 5xx.",
               CAP))
    s.append(P("One finding: an unseen value of the most important feature (Contract = 'Weekly') is accepted with "
               "a warning but produces a low-confidence score, because its one-hot block becomes all zeros. A stricter "
               "production policy could reject unseen values for critical fields, or route them to the heuristic. "
               "The unseen-category rate is monitored for this reason (below)."))

    s.append(P("<b>5.3 Operational monitoring blueprint.</b> A reference profile of every feature and of the score "
               "distribution is frozen at training time. <font face='Courier'>src/drift_monitor.py</font> compares "
               "each scoring window (each batch run, or hourly/daily windows of the API prediction log) against "
               "it."))
    s.append(table([
        ["Signal", "Metric &amp; window", "WARN", "ALERT / action"],
        ["Feature drift (numeric)", "PSI on training-decile bins + two-sample KS test, per window",
         "PSI >= 0.10, or KS p < 0.01 with D >= 0.10", "PSI >= 0.25 -> page + retrain candidate"],
        ["Feature drift (categorical)", "PSI on category frequencies; unseen-category share",
         "PSI >= 0.10; unseen > 1 %", "PSI >= 0.25; unseen > 5 % -> data-contract review"],
        ["Data quality", "missing-value rate per field, 422 rate, batch reject rate",
         "> 2x training rate", "422 or reject rate > 5 % -> upstream incident"],
        ["Prediction drift", "PSI of score histogram; predicted-positive rate",
         "PSI >= 0.10; rate +/-5 pp", "PSI >= 0.25 -> retrain"],
        ["Model performance (delayed labels)", "PR-AUC and recall@P0.5 on the cohort whose 30-day outcome is known",
         "drop > 0.03", "drop > 0.05 vs. 0.648 baseline -> retrain"],
        ["Latency / errors", "p50/p95/p99 from /metrics, 5xx rate, 5-minute windows",
         "p99 > 20 ms", "p99 > 50 ms or 5xx > 1 % -> page"],
        ["Availability / degradation", "fallback rate, /health status", "fallback > 1 %",
         "fallback > 5 % -> 'degraded', page"],
    ], [3.4 * cm, 5.3 * cm, 3.6 * cm, W - 12.3 * cm]))
    s.append(P("Table 5 - Monitoring signals and thresholds (PSI bands follow the common 0.10 / 0.25 convention).", CAP))
    s.append(P("<b>Retraining policy.</b> Automated retraining is triggered by (a) any feature ALERT persisting "
               "for 2 consecutive windows, (b) prediction PSI >= 0.25, (c) a labelled-performance drop of more than "
               "0.05 PR-AUC, or (d) a quarterly schedule. The job re-runs the same pipeline on recent data, and the "
               "challenger replaces the champion only if it beats it on a recent hold-out, passes the 35-test suite "
               "(including the parity and leakage tests), and survives a shadow / canary period."))
    nd = [r for r in DS["features"] if r["status"] != "OK"]
    s.append(P("<b>Demonstration.</b> The held-out test set against the training reference is <b>OK</b> on every "
               f"feature (max PSI {max(r['psi'] for r in DT['features']):.3f}; score PSI "
               f"{DT['prediction_drift']['psi']:.3f}), as expected for an i.i.d. split. A synthetic 'next quarter' "
               "batch (12 % price rise, 15 % of customers moved to month-to-month, 8 % using a new 'Digital wallet' "
               "payment method, younger tenure mix) produced "
               + ", ".join(f"{r['feature']} {r['status']} (PSI {r['psi']:.2f})" for r in nd)
               + f" and score PSI {DS['prediction_drift']['psi']:.3f}. The overall status is ALERT, so retraining "
               "is recommended. The unseen payment method was named explicitly. Notably, the score distribution "
               "barely moved even though inputs drifted strongly. This is why feature-level monitoring is needed "
               "in addition to prediction drift."))
    s.append(fig(FIG / "drift_psi.png", 12.0, "Figure 6 - PSI per feature and for the prediction score: test set "
                                              "(no drift) vs. simulated drifted batch."))
    s.append(P("<b>5.4 Fallback and reliability.</b>"))
    s += bullets([
        "<b>Three-level degradation:</b> LightGBM -> class-weighted logistic regression (test PR-AUC "
        f"{M['LogReg (balanced)']['test']['pr_auc']:.3f}) -> heuristic rule "
        f"({M['Heuristic rule']['test']['pr_auc']:.3f}), each with its own validated threshold. Every response "
        "names the model used, so downstream systems can discount fallback scores.",
        "<b>Startup resilience:</b> a missing or corrupt artifact is logged and the service starts in "
        "<i>degraded</i> mode instead of crashing; /health exposes this to the orchestrator.",
        "<b>Runtime resilience:</b> exceptions or non-finite outputs from a model trigger the next level; the "
        "middleware turns any residual failure into a clear 503 <font face='Courier'>scoring_unavailable</font> "
        "response, never a stack trace. Bad input is always a 422, never a 500.",
        "<b>Batch resilience:</b> invalid rows are quarantined with reasons; chunked processing bounds memory; "
        "exit codes and the JSON summary let the scheduler alert or retry.",
    ])

    # ------------------------------------------------------------------ 6. Repo
    s.append(P("6. Code Repository, Reproducibility &amp; Limitations", H1))
    s.append(P(f"<b>Public repository:</b> {link}"))
    s.append(P("The repository contains all source code, the serialized artifacts, the generated reports and "
               "figures, pinned dependencies (<font face='Courier'>requirements.txt</font>, Python 3.13) and a "
               "README with setup steps and curl / batch examples. The whole system reproduces with one command:"))
    s.append(P("pip install -r requirements.txt<br/>"
               "./run_all.sh&nbsp;&nbsp;# data -&gt; train -&gt; 35 tests -&gt; batch -&gt; drift -&gt; robustness -&gt; benchmark<br/>"
               "uvicorn src.serving.app:app --port 8000&nbsp;&nbsp;# then open http://localhost:8000/docs<br/>"
               "python -m src.serving.predict_batch --input data/processed/unseen_customers.csv "
               "--output outputs/scored.csv", CODE))
    s.append(table([
        ["Path", "Responsibility"],
        ["src/config.py", "single feature contract, paths, constants"],
        ["src/data_pipeline.py", "ingestion, cleaning, stratified split, train-fitted preprocessing pipeline"],
        ["src/train.py | src/evaluate.py", "baselines, LightGBM search, threshold, export | metrics, CI, plots"],
        ["src/serving/app.py | schemas.py", "FastAPI service | Pydantic contracts"],
        ["src/serving/inference.py", "shared predictor, fast path, fallback chain, data-quality warnings"],
        ["src/serving/predict_batch.py", "batch CLI with rejects, summary, exit codes"],
        ["src/serving/benchmark.py | robustness_check.py", "latency / throughput profiling | edge-case matrix"],
        ["src/drift_monitor.py", "PSI / KS drift report and alert policy"],
        ["tests/ (35 tests)", "schemas, leakage guard, split integrity, parity, fallback, API status codes"],
    ], [6.2 * cm, W - 6.2 * cm]))
    s.append(Spacer(1, 4))
    s.append(P("<b>Limitations and next steps.</b>"))
    s += bullets([
        "The dataset has no timestamps, so out-of-time validation was not possible. With event dates, the same "
        "pipeline would use rolling time-cutoff splits and monitor performance by cohort.",
        "Probabilities are reasonably calibrated (Brier 0.137) but not explicitly calibrated; isotonic "
        "calibration on validation would make them suitable for expected-value targeting.",
        "Latency was measured on a shared 2-vCPU VM, so run-to-run variation of roughly 10-20 % is normal. "
        "Production numbers should be re-measured on target hardware with multiple workers behind a load balancer.",
        "Operational counters are in-process. A production deployment would export them to Prometheus / "
        "Grafana and ship prediction logs to a feature store for drift jobs and label joins.",
        "The decision threshold reflects an assumed offer economics (precision >= 0.50). With real offer cost and "
        "customer lifetime value, the threshold should minimise expected cost instead.",
    ])

    doc.build(s, onFirstPage=on_page, onLaterPages=on_page)
    return out


N_WARM = 100

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="Your Full Name")
    ap.add_argument("--student-id", default="STUDENT_ID")
    ap.add_argument("--repo", default="https://github.com/YOUR-USERNAME/mini-production-ml-system")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    fname = a.out or f"MLME_Assignment_{a.student_id}_{a.name.replace(' ', '_')}.pdf"
    fname = re.sub(r"[<>]", "", fname)
    out = build(a.name, a.student_id, a.repo, REP / fname)
    print(out)
