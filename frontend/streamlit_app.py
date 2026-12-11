import sys
import tempfile
import json
from pathlib import Path
from typing import Any

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.config import settings
from app.ingestion import SUPPORTED_EXTENSIONS, load_documents
from app.rag import ask
from app.vector_store import add_records, get_collection

settings.chroma_path = str(PROJECT_ROOT / "storage" / "chroma")

st.set_page_config(
    page_title="AuditQwen | Evidence Intelligence",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');
:root { --bg:#0b0f17; --panel:#111827; --line:#263244; --muted:#9aa8ba; --cyan:#67e8f9; }
html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }
.stApp { background: radial-gradient(ellipse at 15% 0%, #14243a 0%, #0b0f17 48%); color:#edf4fb; }
[data-testid="stSidebar"] { background:#0d1420; border-right:1px solid #263244; }
.block-container { padding-top:2rem; max-width:1440px; }
h1,h2,h3 { letter-spacing:-.035em; }
.eyebrow { color:#67e8f9; font:500 11px 'DM Mono',monospace; letter-spacing:.16em; text-transform:uppercase; }
.hero { padding:28px 30px; border:1px solid #2a3a50; border-radius:20px; background:linear-gradient(120deg,rgba(20,39,61,.94),rgba(15,23,37,.88)); }
.hero-title { font-size:clamp(34px,5vw,58px); font-weight:800; line-height:1.02; margin:10px 0; }
.hero-sub { color:#b6c5d7; font-size:16px; max-width:760px; }
.panel { background:rgba(17,24,39,.82); border:1px solid #263244; border-radius:16px; padding:18px; }
.metric { font-size:27px; font-weight:800; }
.muted { color:#9aa8ba; font-size:13px; }
.pill { display:inline-block; padding:5px 10px; border-radius:99px; font:500 11px 'DM Mono',monospace; border:1px solid #34445a; color:#c6d6e8; }
.status-answer { color:#86efac; border-color:#166534; background:#052e1a; }
.status-abstain { color:#fcd34d; border-color:#92400e; background:#422006; }
.status-conflict { color:#fca5a5; border-color:#991b1b; background:#450a0a; }
.codebox { background:#080d15; border:1px solid #263244; border-radius:12px; padding:14px; font:12px 'DM Mono',monospace; overflow-wrap:anywhere; }
div.stButton > button { border-radius:10px; border:1px solid #34506a; }
div.stButton > button[kind="primary"] { background:linear-gradient(90deg,#0891b2,#2563eb); border:0; }
[data-testid="stChatMessage"] { background:rgba(17,24,39,.75); border:1px solid #263244; border-radius:14px; }
hr { border-color:#263244; }
</style>
""", unsafe_allow_html=True)

def extract_status(data: Any) -> str:
    if isinstance(data, dict):
        answer = data.get("answer")
        value = answer.get("status") if isinstance(answer, dict) else data.get("status")
        if isinstance(value, str):
            return value.upper()
    return "UNKNOWN"

def normalize_claims(data: Any):
    if not isinstance(data, dict):
        return []
    answer = data.get("answer")
    if isinstance(answer, dict):
        claims = answer.get("claims", [])
        return claims if isinstance(claims, list) else []
    claims = data.get("claims")
    if claims is None and isinstance(data.get("result"), dict):
        claims = data["result"].get("claims", [])
    return claims if isinstance(claims, list) else []

def render_status(status: str):
    cls = {"ANSWER":"status-answer", "ABSTAIN":"status-abstain", "CONFLICT":"status-conflict"}.get(status, "")
    st.markdown(f'<span class="pill {cls}">{status}</span>', unsafe_allow_html=True)

def page_header(kicker, title, subtitle):
    st.markdown(f'<div class="eyebrow">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.caption(subtitle)

def get_health():
    try:
        count = get_collection().count()
        return True, {
            "status": "ready" if count else "empty",
            "indexed_chunks": count,
        }
    except Exception as exc:
        return False, {"error": f"Local index unavailable: {exc}"}

def load_evaluation_runs():
    """Read the committed benchmark summaries and matching prediction files."""
    results_dir = PROJECT_ROOT / "results"
    runs = []
    if not results_dir.is_dir():
        return runs
    for summary_path in sorted(results_dir.rglob("*.summary.json")):
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            prediction_path = summary_path.with_name(
                summary_path.name.removesuffix(".summary.json") + ".preds.jsonl"
            )
            runs.append({
                "name": summary.get("run_name", summary_path.name.removesuffix(".summary.json")),
                "group": summary_path.parent.name,
                "summary": summary,
                "predictions_path": prediction_path if prediction_path.is_file() else None,
            })
        except (OSError, json.JSONDecodeError) as exc:
            runs.append({"name": summary_path.name, "group": summary_path.parent.name, "error": str(exc)})
    return runs

def read_predictions(path):
    rows = []
    if path is None:
        return rows
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    try:
                        item = json.loads(line)
                        if isinstance(item, dict):
                            rows.append(item)
                    except json.JSONDecodeError:
                        continue
    except OSError:
        pass
    return rows

def metric_value(metrics, key, suffix="%"):
    value = metrics.get(key)
    return f"{value:.2f}{suffix}" if isinstance(value, (int, float)) else "—"

if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_result" not in st.session_state:
    st.session_state.last_result = None

with st.sidebar:
    st.markdown("## ◈ AuditQwen")
    st.caption("EVIDENCE INTELLIGENCE / 4B")
    st.divider()
    page = st.radio(
        "WORKSPACE",
        ["Overview", "Ask AuditQwen", "Knowledge Base", "Evidence Explorer",
         "How It Works", "Evaluation Lab", "Model & Training"],
        label_visibility="collapsed",
    )
    st.divider()
    connected, health = get_health()
    if connected:
        st.markdown("🟢 **Local index available**")
    else:
        st.markdown("🔴 **Local index unavailable**")
        st.caption("Check the local Chroma database and application dependencies.")
    provider = getattr(settings, "auditqwen_provider", "ollama").lower()
    if provider == "huggingface":
        st.caption(f"HF model: `{getattr(settings, 'huggingface_model', 'abwahab07/auditqwen-4b-grpo-full-audit')}`")
    else:
        st.caption(f"Ollama model: `{settings.auditqwen_model}`")
    st.caption("Local-first enterprise RAG")

if page == "Overview":
    st.markdown("""
    <div class="hero">
      <div class="eyebrow">QWEN LOCAL HACKATHON 2026 · ENTERPRISE AI</div>
      <div class="hero-title">Trust every answer<br>to its evidence.</div>
      <div class="hero-sub">AuditQwen-4B is an evidence-grounded enterprise assistant designed to answer from retrieved documents, abstain when evidence is insufficient, and surface unresolved conflicts.</div>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="panel"><span class="pill status-answer">ANSWER</span><h3>Evidence supports it</h3><div class="muted">Respond with claims grounded in relevant source chunks.</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="panel"><span class="pill status-abstain">ABSTAIN</span><h3>Evidence is missing</h3><div class="muted">Do not invent an answer when the retrieved evidence is insufficient.</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="panel"><span class="pill status-conflict">CONFLICT</span><h3>Sources disagree</h3><div class="muted">Identify incompatible applicable evidence that precedence cannot resolve.</div></div>', unsafe_allow_html=True)
    st.write("")
    st.subheader("The evidence pipeline")
    stages = ["Enterprise documents", "Extraction & chunking", "Embeddings", "ChromaDB", "Top-K retrieval", "AuditQwen-4B", "Structured decision"]
    cols = st.columns(len(stages))
    for col, stage in zip(cols, stages):
        with col:
            st.markdown(f'<div class="panel" style="min-height:105px"><div class="eyebrow">STAGE</div><b>{stage}</b></div>', unsafe_allow_html=True)

elif page == "Ask AuditQwen":
    page_header("LIVE DEMONSTRATION", "Ask AuditQwen", "Ask a question against your indexed enterprise knowledge base.")
    examples = [
        "How many annual leave days does a permanent employee receive?",
        "What is the reimbursement deadline after business travel?",
        "What is the approval procedure for vendor payments?",
        "Do the applicable policies contain conflicting reimbursement limits?",
    ]
    selected = st.selectbox("Try a sample question", ["Choose an example..."] + examples)
    question = st.chat_input("Ask an enterprise question...")
    if selected != "Choose an example..." and st.button("Use this question"):
        st.session_state.pending_question = selected
    if "pending_question" in st.session_state:
        question = st.session_state.pop("pending_question")
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("data"):
                with st.expander("Structured response"):
                    st.json(msg["data"])
    if question:
        st.session_state.messages.append({"role":"user","content":question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Retrieving evidence and querying AuditQwen..."):
                try:
                    result = ask(question)
                    st.session_state.last_result = result
                    status = extract_status(result)
                    render_status(status)
                    claims = normalize_claims(result)
                    if claims:
                        for claim in claims:
                            if isinstance(claim, dict):
                                st.markdown(claim.get("text", str(claim)))
                                citations = claim.get("citations", [])
                                if citations:
                                    st.caption("Citations: " + ", ".join(map(str, citations)))
                            else:
                                st.markdown(str(claim))
                    else:
                        answer = result.get("answer") if isinstance(result, dict) else None
                        missing_info = answer.get("missing_info") if isinstance(answer, dict) else None
                        st.info(missing_info or "No claims were returned.")
                    with st.expander("Inspect raw JSON"):
                        st.json(result)
                    st.session_state.messages.append({"role":"assistant","content":f"Decision: {status}", "data":result})
                except Exception as exc:
                    st.error(f"Query failed: {exc}")
    if st.button("Clear conversation"):
        st.session_state.messages = []
        st.session_state.last_result = None
        st.rerun()

elif page == "Knowledge Base":
    page_header("DOCUMENT OPERATIONS", "Knowledge Base", "Upload and index enterprise source documents.")
    st.info("Supported formats: PDF, TXT, and Markdown.")
    files = st.file_uploader("Add enterprise documents", type=["pdf","txt","md"], accept_multiple_files=True)
    if files and st.button("Upload & ingest", type="primary"):
        progress = st.progress(0)
        for i, file in enumerate(files):
            try:
                suffix = Path(file.name).suffix.lower()
                if suffix not in SUPPORTED_EXTENSIONS:
                    st.error(f"{file.name}: Unsupported file type: {suffix}")
                    progress.progress((i + 1) / len(files))
                    continue
                with tempfile.TemporaryDirectory() as temp_dir:
                    destination = Path(temp_dir) / Path(file.name).name
                    destination.write_bytes(file.getvalue())
                    records = load_documents([destination])
                    chunks_added = add_records(records)
                    document_ids = sorted({record["document_id"] for record in records})
                    st.success(
                        f"{file.name}: processed {len(records)} chunks "
                        f"(added/upserted {chunks_added}; {len(document_ids)} document(s))"
                    )
            except Exception as exc:
                st.error(f"{file.name}: {exc}")
            progress.progress((i + 1) / len(files))
    st.subheader("Local index status")
    if st.button("Refresh status"):
        connected, health = get_health()
    if connected:
        st.json(health)
        if health["indexed_chunks"] == 0:
            st.info("The index is available but empty. Upload files here or run the folder ingestion script.")
    else:
        st.error(health["error"])
    st.caption("This index status is local and does not depend on Ollama or a separate backend server.")

elif page == "Evidence Explorer":
    page_header("TRACEABILITY", "Evidence Explorer", "Inspect the latest model response and the evidence identifiers it cites.")
    result = st.session_state.last_result
    if not result:
        st.info("Ask a question first. The latest response will be available here.")
    else:
        render_status(extract_status(result))
        claims = normalize_claims(result)
        for i, claim in enumerate(claims, 1):
            st.markdown(f"**Claim {i}**")
            if isinstance(claim, dict):
                st.write(claim.get("text", ""))
                st.caption("Citation IDs: " + ", ".join(map(str, claim.get("citations", []))))
            else:
                st.write(claim)
            st.divider()
        st.subheader("Raw retrieved evidence")
        evidence = result.get("retrieved_chunks") or result.get("context") or result.get("sources")
        if evidence:
            st.json(evidence)
        else:
            st.warning("The current response does not expose retrieved chunk text or metadata.")
        with st.expander("Full response payload"):
            st.json(result)

elif page == "How It Works":
    page_header("ENGINEERING WALKTHROUGH", "Inside AuditQwen", "From enterprise documents to evidence-grounded decisions.")
    stages = [
        ("01", "Enterprise knowledge", "Policies, contracts, SOPs, finance procedures and operational documents form the source corpus.", "Input: PDF / TXT / Markdown documents\nOutput: identified source documents with metadata"),
        ("02", "Document processing", "Text is extracted, cleaned, normalized and split into overlapping chunks while preserving source identity.", "Input: source documents\nOutput: chunks + document metadata"),
        ("03", "Embedding & indexing", "An embedding model converts text into vectors. ChromaDB stores vectors alongside chunk text and metadata.", "Input: text chunks\nOutput: searchable vector index"),
        ("04", "Evidence retrieval", "The question is embedded and used to retrieve relevant chunks. Only selected context is passed to the model.", "Input: user question\nOutput: ranked evidence candidates"),
        ("05", "AuditQwen model", "Qwen3-4B is adapted using parameter-efficient fine-tuning. The project training workflow includes SFT followed by GRPO.", "Base model → QLoRA/SFT → GRPO → inference adapter"),
        ("06", "Three-way decision", "The model distinguishes supported answers, insufficient evidence, and unresolved contradictions. Superseded policies should be resolved by precedence, not mislabeled as conflicts.", "ANSWER / ABSTAIN / CONFLICT"),
        ("07", "Structured output", "Claims are returned in a strict JSON structure with evidence chunk identifiers for inspection.", "status + claims + citations + missing_info"),
    ]
    for number, title, description, io in stages:
        with st.expander(f"{number}  ·  {title}", expanded=(number == "01")):
            st.write(description)
            st.code(io)
    st.subheader("Model training facts")
    st.warning("The values below are project-reported training configuration, not proof of model quality. Confirm them against your final run summaries before presenting.")
    a,b,c = st.columns(3)
    a.metric("Base model", "Qwen3-4B")
    b.metric("Fine-tuning", "QLoRA")
    c.metric("Framework", "Unsloth")
    st.markdown("**Reported SFT configuration:** 180 examples · 5 epochs · LoRA rank 16 · learning rate 2e-4 · Tesla T4.")
    st.markdown("**Reported GRPO configuration:** 450 prompts · 300 steps · 4 generations/group · DAPO · learning rate 5e-6 · Tesla T4.")

elif page == "Evaluation Lab":
    page_header("RESEARCH & VALIDATION", "Evaluation Lab", "Browse the saved AuditQwen benchmark runs, compare decision quality, and inspect individual predictions.")
    runs = load_evaluation_runs()
    valid_runs = [run for run in runs if "summary" in run]
    if not valid_runs:
        st.info(f"No readable evaluation summaries found under `{PROJECT_ROOT / 'results'}`.")
    else:
        # Explain the folder groups found in this repository, while leaving room for future runs.
        group_help = {
            "pilot_budget_20261128_154834": "Budget sweep: the same 140-example dev set evaluated with output budgets from 64 to 2048 tokens.",
            "stageA_20261128_154834": "Stage A: 140-example dev run plus a separate 30-example in-distribution slice, both at a 512-token budget.",
            "sanity_20261128_154834": "Sanity reference: the gold outputs on the 180-example SFT training set. This checks evaluator/schema behavior; it is not a model generalization score.",
        }
        st.markdown("""Each folder is a run group. A `.summary.json` stores aggregate metrics and metadata; its matching `.preds.jsonl` stores one evaluated example per line. The outputs here measure **structured answer decisions** on named datasets. They do not measure retrieval Recall@K or whether a citation semantically supports its claim.""")
        groups = sorted({run["group"] for run in valid_runs})
        group = st.selectbox("Run group", groups, format_func=lambda name: name.replace("_", " "))
        st.caption(group_help.get(group, "Saved evaluation outputs for this run group."))
        group_runs = [run for run in valid_runs if run["group"] == group]

        import pandas as pd
        comparison_rows = []
        for run in group_runs:
            summary = run["summary"]
            overall = summary.get("overall", {})
            comparison_rows.append({
                "Run": run["name"],
                "Dataset": summary.get("dataset", "—"),
                "Backend": summary.get("backend", "—"),
                "Examples": overall.get("n", "—"),
                "Output budget": summary.get("max_new_tokens", "—"),
                "Status accuracy": overall.get("status_acc_pct"),
                "Status macro-F1": overall.get("status_macro_f1"),
                "All-pass (normalized)": overall.get("all_pass_norm_pct"),
                "Schema pass": overall.get("schema_pass_pct"),
                "Bad citation rate": overall.get("bad_cite_rate_pct"),
            })
        st.subheader("Run comparison")
        st.dataframe(pd.DataFrame(comparison_rows).set_index("Run"), use_container_width=True)
        st.caption("Percent metrics are reported by the saved evaluator. ‘All-pass (normalized)’ requires the example's evaluated checks to pass after normalization; it is stricter than status accuracy. A dash means the summary has no value for that metric.")

        run_names = [run["name"] for run in group_runs]
        selected_name = st.selectbox("Inspect run", run_names, key="evaluation_run")
        selected_run = next(run for run in group_runs if run["name"] == selected_name)
        summary = selected_run["summary"]
        overall = summary.get("overall", {})
        st.subheader("Run details")
        st.caption(f"Dataset: `{summary.get('dataset', 'unknown')}` · backend: `{summary.get('backend', 'unknown')}` · decoding: {summary.get('decoding', 'not recorded')}")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Status accuracy", metric_value(overall, "status_acc_pct"))
        m2.metric("Status macro-F1", metric_value(overall, "status_macro_f1"))
        m3.metric("Normalized all-pass", metric_value(overall, "all_pass_norm_pct"))
        m4.metric("Schema pass", metric_value(overall, "schema_pass_pct"))
        m5, m6, m7, m8 = st.columns(4)
        m5.metric("Examples", str(overall.get("n", "—")))
        m6.metric("ANSWER / ABSTAIN / CONFLICT", f"{overall.get('n_answer', '—')} / {overall.get('n_abstain', '—')} / {overall.get('n_conflict', '—')}")
        m7.metric("Bad citation rate", metric_value(overall, "bad_cite_rate_pct"))
        m8.metric("Truncation rate", metric_value(overall, "truncation_rate_pct"))

        with st.expander("Status breakdown and confusion matrix"):
            st.write("Per-class values show precision, recall, F1, and support for each expected decision.")
            per_class = overall.get("per_class", {})
            if per_class:
                st.dataframe(pd.DataFrame(per_class).T, use_container_width=True)
            confusion = overall.get("confusion", {})
            if confusion:
                st.markdown("**Rows are expected status; columns are predicted status.**")
                st.dataframe(pd.DataFrame(confusion).T, use_container_width=True)
            st.caption(f"Answer recall: {metric_value(overall, 'answer_recall_pct')} · Abstain recall: {metric_value(overall, 'abstain_recall_pct')} · Conflict recall: {metric_value(overall, 'conflict_recall_pct')} · False answer on abstain: {metric_value(overall, 'false_answer_on_abstain_pct')}")

        slices = summary.get("by_slice", {})
        if slices:
            st.subheader("Performance by slice")
            slice_rows = [{"Slice": name, **values} for name, values in slices.items()]
            st.dataframe(pd.DataFrame(slice_rows).set_index("Slice"), use_container_width=True)
        subtypes = summary.get("by_subtype", {})
        if subtypes:
            with st.expander("Performance by example subtype"):
                st.dataframe(pd.DataFrame([{"Subtype": name, **values} for name, values in subtypes.items()]).set_index("Subtype"), use_container_width=True)

        predictions = read_predictions(selected_run.get("predictions_path"))
        st.subheader("Example predictions")
        if not predictions:
            st.info("No matching prediction JSONL is available for this summary.")
        else:
            st.caption(f"Loaded {len(predictions)} prediction rows from the paired JSONL file.")
            prediction_df = pd.json_normalize(predictions, sep=".")
            expected_column = next((column for column in ("gold_status", "expected_status") if column in prediction_df.columns), None)
            predicted_column = next((column for column in ("pred_status", "predicted_status") if column in prediction_df.columns), None)
            if expected_column:
                expected_values = sorted(str(value) for value in prediction_df[expected_column].dropna().unique())
                expected_filter = st.multiselect("Filter by expected status", expected_values, default=expected_values)
                prediction_df = prediction_df[prediction_df[expected_column].astype(str).isin(expected_filter)]
            if predicted_column:
                predicted_values = sorted(str(value) for value in prediction_df[predicted_column].dropna().unique())
                predicted_filter = st.multiselect("Filter by predicted status", predicted_values, default=predicted_values)
                prediction_df = prediction_df[prediction_df[predicted_column].astype(str).isin(predicted_filter)]
            preferred_columns = [column for column in ("id", "example_id", "slice", "subtype", "gold_status", "pred_status", "status_correct", "schema_valid", "all_pass_norm", "primary_failure", "failure_tags_norm") if column in prediction_df.columns]
            display_df = prediction_df[preferred_columns] if preferred_columns else prediction_df
            st.dataframe(display_df, use_container_width=True, hide_index=True)
            st.download_button("Download filtered predictions as CSV", prediction_df.to_csv(index=False).encode("utf-8"), file_name=f"{selected_name}_predictions.csv", mime="text/csv")
            with st.expander("Full prediction records"):
                st.dataframe(prediction_df, use_container_width=True, hide_index=True)
            with st.expander("Raw summary JSON"):
                st.json(summary)

elif page == "Model & Training":
    page_header("MODEL TRANSPARENCY", "Model & Training", "Expose the model development choices behind the demo.")
    st.markdown("### Model lineage")
    st.markdown("""
    <div class="panel">
      <div class="eyebrow">FOUNDATION</div><h3>Qwen3-4B</h3>
      <div class="muted">Base language model</div><hr>
      <div class="eyebrow">ADAPTATION</div><h3>QLoRA + SFT</h3>
      <div class="muted">Parameter-efficient supervised fine-tuning</div><hr>
      <div class="eyebrow">OPTIMIZATION</div><h3>GRPO</h3>
      <div class="muted">Group-based policy optimization with task-specific reward signals</div><hr>
      <div class="eyebrow">DEPLOYMENT</div><h3>AuditQwen-4B</h3>
      <div class="muted">Structured evidence-grounded inference</div>
    </div>
    """, unsafe_allow_html=True)
    st.subheader("Reported training configuration")
    st.write("**SFT:** 180 rows · 5 epochs · LoRA r=16 · effective batch 16 · learning rate 0.0002 · Tesla T4.")
    st.write("**GRPO:** 450 prompts · 300 steps · 4 generations · DAPO · learning rate 5e-6 · Tesla T4.")
    st.info("These are configuration details from the project summaries. Add checkpoint hashes, pinned model revisions, run IDs and evaluation results for reproducibility.")

st.sidebar.divider()
st.sidebar.caption("AuditQwen-4B · Hackathon research prototype")
