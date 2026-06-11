"""
VC Copilot – Streamlit Frontend Dashboard
Run with: streamlit run frontend/app.py
"""

import os
import json
import time
import requests
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

# ─── Config ────────────────────────────────────────────────────────────────────
API_BASE = os.getenv("API_BASE_URL", "http://localhost:8000")
st.set_page_config(
    page_title="VC Copilot – Deal Intelligence Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 50%, #0f3460 100%);
        padding: 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        text-align: center;
        color: white;
    }
    .metric-card {
        background: #f8f9fa;
        border: 1px solid #e9ecef;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    .source-card {
        background: #f1f8ff;
        border-left: 4px solid #0366d6;
        padding: 0.8rem;
        border-radius: 0 8px 8px 0;
        margin: 0.5rem 0;
    }
    .answer-box {
        background: #ffffff;
        border: 1px solid #dee2e6;
        border-radius: 10px;
        padding: 1.5rem;
        font-size: 0.95rem;
        line-height: 1.7;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08);
    }
    .risk-badge {
        background: #fff3cd;
        border: 1px solid #ffc107;
        border-radius: 20px;
        padding: 0.2rem 0.8rem;
        font-size: 0.8rem;
        margin: 0.2rem;
        display: inline-block;
    }
    .stAlert > div { border-radius: 10px; }
</style>
""", unsafe_allow_html=True)

# ─── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>📊 VC Copilot</h1>
    <p style="font-size: 1.1rem; opacity: 0.85; margin: 0;">
        Deal Intelligence Platform · AI-Powered Financial Document Analysis
    </p>
</div>
""", unsafe_allow_html=True)


# ─── API Helpers ───────────────────────────────────────────────────────────────
def api_get(endpoint: str):
    try:
        r = requests.get(f"{API_BASE}{endpoint}", timeout=10)
        r.raise_for_status()
        return r.json(), None
    except requests.ConnectionError:
        return None, "⚠️ Cannot connect to API. Make sure the backend is running: `uvicorn backend.main:app --reload`"
    except Exception as e:
        return None, str(e)


def api_post(endpoint: str, data=None, files=None):
    try:
        if files:
            r = requests.post(f"{API_BASE}{endpoint}", data=data, files=files, timeout=60)
        else:
            r = requests.post(f"{API_BASE}{endpoint}", json=data, timeout=60)
        r.raise_for_status()
        return r.json(), None
    except requests.ConnectionError:
        return None, "⚠️ Cannot connect to API. Make sure the backend is running."
    except Exception as e:
        return None, f"API Error: {str(e)}"


# ─── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/money-bag.png", width=60)
    st.markdown("### VC Copilot")
    st.markdown("---")

    page = st.radio(
        "Navigation",
        ["🏠 Dashboard", "📤 Upload Documents", "💬 Query Assistant", "📈 Analytics", "🕸️ Knowledge Graph", "⚗️ Evaluate"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("**API Status**")
    health_data, err = api_get("/health")
    if health_data:
        st.success("✅ Backend Online")
    else:
        st.error("❌ Backend Offline")
        st.caption(err)

    st.markdown("---")
    st.caption("VC Copilot v1.0.0 · Powered by Claude AI")


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: DASHBOARD
# ════════════════════════════════════════════════════════════════════════════════
if page == "🏠 Dashboard":
    st.markdown("## 🏠 Dashboard")

    # Quick stats from API
    docs_data, _ = api_post("/graph-query", {"query_type": "all_companies"})
    health_detail, _ = api_get("/health/detailed")

    col1, col2, col3, col4 = st.columns(4)

    companies = docs_data.get("companies", []) if docs_data else []
    total_docs = health_detail.get("components", {}).get("vector_store", {}).get("documents", 0) if health_detail else 0
    total_chunks = health_detail.get("components", {}).get("vector_store", {}).get("total_chunks", 0) if health_detail else 0
    kg_entities = health_detail.get("components", {}).get("knowledge_graph", {}).get("total_entities", 0) if health_detail else 0

    with col1:
        st.metric("📄 Indexed Documents", total_docs)
    with col2:
        st.metric("🧩 Vector Chunks", total_chunks)
    with col3:
        st.metric("🕸️ KG Entities", kg_entities)
    with col4:
        llm_status = health_detail.get("components", {}).get("llm", {}).get("status", "unknown") if health_detail else "unknown"
        st.metric("🤖 LLM Status", "Active" if llm_status == "ok" else "No Key")

    st.markdown("---")

    # Quick Start Guide
    col_left, col_right = st.columns([1, 1])

    with col_left:
        st.markdown("### 🚀 Quick Start")
        st.markdown("""
1. **Seed Demo Data** — Load the built-in VC dataset
2. **Upload Documents** — Add your own PDFs
3. **Query Assistant** — Ask financial questions
4. **Knowledge Graph** — Explore company relationships
5. **Evaluate** — Benchmark RAG quality
        """)

        if st.button("🌱 Seed Demo Dataset", type="primary", use_container_width=True):
            with st.spinner("Loading VC dataset into vector store and knowledge graph..."):
                result, err = api_post("/upload/seed-dataset")
                if result:
                    st.success(f"✅ Seeded {result.get('companies_loaded', 0)} companies · {result.get('chunks_indexed', 0)} chunks indexed")
                else:
                    st.error(err)

    with col_right:
        st.markdown("### 📊 Example Companies in Demo Dataset")
        demo_companies = [
            {"Company": "NovaPay", "Industry": "FinTech", "ARR": "$18.4M", "Round": "Series B"},
            {"Company": "CortexMD", "Industry": "HealthTech/AI", "ARR": "$28.7M", "Round": "Series C"},
            {"Company": "StackFleet", "Industry": "SaaS/DevOps", "ARR": "$9.8M", "Round": "Series A"},
            {"Company": "GreenLedger", "Industry": "Climate Tech", "ARR": "$22.1M", "Round": "Series B"},
            {"Company": "Cargowise AI", "Industry": "Logistics AI", "ARR": "$3.34M", "Round": "Pre-A"},
            {"Company": "Meld Health", "Industry": "Digital Health", "ARR": "$11.4M", "Round": "Series A"},
            {"Company": "Silo Commerce", "Industry": "E-commerce SaaS", "ARR": "$19.8M", "Round": "Series B*"},
        ]
        st.dataframe(pd.DataFrame(demo_companies), use_container_width=True, hide_index=True)

    # Example queries
    st.markdown("---")
    st.markdown("### 💡 Try These Queries")
    example_queries = [
        "What is NovaPay's ARR growth rate and burn multiple?",
        "Which company has the highest LTV/CAC ratio?",
        "Summarize the key risks across all HealthTech companies",
        "Compare valuation multiples across Series B companies",
        "Which companies have regulatory compliance risks?",
    ]
    cols = st.columns(2)
    for i, q in enumerate(example_queries):
        with cols[i % 2]:
            if st.button(f"💬 {q[:60]}...", key=f"eq_{i}", use_container_width=True):
                st.session_state["prefill_query"] = q
                st.session_state["go_to_query"] = True


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: UPLOAD DOCUMENTS
# ════════════════════════════════════════════════════════════════════════════════
elif page == "📤 Upload Documents":
    st.markdown("## 📤 Upload Financial Documents")
    st.markdown("Upload PDF deal memos, P&L statements, investor reports, or pitch decks.")

    col1, col2 = st.columns([1.5, 1])

    with col1:
        with st.form("upload_form"):
            uploaded_file = st.file_uploader(
                "Select Document", type=["pdf", "txt", "md"],
                help="Max 50MB. Supports PDF, TXT, Markdown"
            )
            col_a, col_b = st.columns(2)
            with col_a:
                company_name = st.text_input("Company Name (optional)", placeholder="e.g. Acme Ventures")
            with col_b:
                industry = st.text_input("Industry (optional)", placeholder="e.g. FinTech, SaaS")
            extract_entities = st.checkbox("Extract entities to Knowledge Graph", value=True)
            submit = st.form_submit_button("📤 Upload & Index", type="primary", use_container_width=True)

        if submit and uploaded_file:
            with st.spinner(f"Processing {uploaded_file.name}..."):
                files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
                form_data = {"extract_entities": str(extract_entities).lower()}
                if company_name:
                    form_data["company_name"] = company_name
                if industry:
                    form_data["industry"] = industry

                result, err = api_post("/upload", data=form_data, files=files)

            if result and result.get("success"):
                st.success(f"✅ **{result['filename']}** successfully indexed!")
                cols = st.columns(4)
                cols[0].metric("Chunks Indexed", result["chunks_indexed"])
                cols[1].metric("Total Words", result["total_words"])
                cols[2].metric("Pages", result["page_count"])
                cols[3].metric("Doc ID", result["doc_id"][:8] + "...")

                if result.get("entities_extracted"):
                    with st.expander("🔍 Extracted Entities"):
                        st.json(result["entities_extracted"])
            elif err:
                st.error(err)

    with col2:
        st.markdown("### 📋 Indexed Documents")
        docs_data, err = api_get("/upload/list")
        if docs_data:
            docs = docs_data.get("documents", [])
            if docs:
                for doc in docs:
                    with st.container():
                        st.markdown(f"**{doc.get('filename', 'Unknown')}**")
                        st.caption(f"ID: `{doc.get('doc_id', '')[:12]}...`")
                        if st.button("🗑️ Delete", key=f"del_{doc.get('doc_id', '')}", use_container_width=True):
                            res, err = api_post(f"/upload/{doc.get('doc_id')}", data={})
                            if res:
                                st.rerun()
                        st.markdown("---")
            else:
                st.info("No documents indexed yet. Upload one or seed the demo dataset.")
        elif err:
            st.warning(err)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: QUERY ASSISTANT
# ════════════════════════════════════════════════════════════════════════════════
elif page == "💬 Query Assistant":
    st.markdown("## 💬 AI Query Assistant")
    st.markdown("Ask questions about your indexed financial documents. Answers are grounded with source citations.")

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Prefill from dashboard quick-start
    prefill = st.session_state.pop("prefill_query", "")

    # Settings sidebar
    with st.expander("⚙️ Query Settings", expanded=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            top_k = st.slider("Chunks to Retrieve (top-k)", 1, 15, 5)
        with col2:
            show_sources = st.checkbox("Show Source Citations", value=True)
        with col3:
            run_eval = st.checkbox("Run Evaluation Metrics", value=False)

    # Chat history display
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources") and show_sources:
                with st.expander(f"📚 {len(msg['sources'])} Sources", expanded=False):
                    for src in msg["sources"]:
                        score_color = "🟢" if src["relevance_score"] > 0.7 else "🟡" if src["relevance_score"] > 0.5 else "🔴"
                        st.markdown(f"""
<div class="source-card">
{score_color} <strong>{src['filename']}</strong> · Score: <code>{src['relevance_score']:.3f}</code><br>
<small>{src['content_preview'][:250]}...</small>
</div>
""", unsafe_allow_html=True)
            if msg.get("eval") and run_eval:
                with st.expander("📊 Evaluation Metrics"):
                    eval_data = msg["eval"]
                    m_cols = st.columns(4)
                    m_cols[0].metric("Answer Relevance", f"{eval_data.get('answer_relevance', 0):.2f}")
                    m_cols[1].metric("Context Precision", f"{eval_data.get('context_precision', 0):.2f}")
                    m_cols[2].metric("Faithfulness", f"{eval_data.get('faithfulness', 0):.2f}")
                    m_cols[3].metric("Overall Score", f"{eval_data.get('overall_score', 0):.2f}")

    # Query input
    query = st.chat_input("Ask about financials, risks, strategy, valuations...") or prefill

    if query:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # Query API
        with st.chat_message("assistant"):
            with st.spinner("🔍 Retrieving context · 🤖 Generating answer..."):
                start = time.time()
                result, err = api_post("/query", {
                    "query": query,
                    "top_k": top_k,
                    "evaluate": run_eval,
                })
                elapsed = time.time() - start

            if result:
                answer = result.get("answer", "No answer generated.")
                sources = result.get("sources", [])
                confidence = result.get("confidence", 0)
                proc_time = result.get("processing_time_ms", elapsed * 1000)

                # Display answer
                st.markdown(answer)

                # Metadata bar
                meta_cols = st.columns(4)
                meta_cols[0].caption(f"🎯 Confidence: {confidence:.2f}")
                meta_cols[1].caption(f"📚 Sources: {len(sources)}")
                meta_cols[2].caption(f"⏱️ {proc_time:.0f}ms")
                meta_cols[3].caption(f"🤖 {result.get('model_used', 'unknown')[:20]}")

                if sources and show_sources:
                    with st.expander(f"📚 {len(sources)} Source Citations", expanded=True):
                        for src in sources:
                            score_color = "🟢" if src["relevance_score"] > 0.7 else "🟡" if src["relevance_score"] > 0.5 else "🔴"
                            st.markdown(f"""
<div class="source-card">
{score_color} <strong>{src['filename']}</strong> &nbsp;·&nbsp; Score: <code>{src['relevance_score']:.3f}</code> &nbsp;·&nbsp; Chunk #{src['chunk_index']}<br>
<small style="color:#555">{src['content_preview'][:300]}...</small>
</div>
""", unsafe_allow_html=True)

                eval_scores = result.get("evaluation")

                # Save to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources,
                    "eval": eval_scores,
                    "confidence": confidence,
                })
            else:
                st.error(f"Query failed: {err}")
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": f"❌ Error: {err}"
                })

    if st.session_state.messages:
        if st.button("🗑️ Clear Chat", use_container_width=False):
            st.session_state.messages = []
            st.rerun()


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: ANALYTICS
# ════════════════════════════════════════════════════════════════════════════════
elif page == "📈 Analytics":
    st.markdown("## 📈 Portfolio Analytics")

    # Load dataset for analytics
    try:
        with open("data/raw/vc_dataset.json") as f:
            dataset = json.load(f)

        # Build DataFrame
        rows = []
        for d in dataset:
            e = d.get("entities", {})
            rev_str = e.get("revenue", "").replace("$", "").replace("M", "").replace("ARR", "").split("(")[0].strip()
            try:
                rev = float(rev_str.split()[0]) if rev_str else 0
            except:
                rev = 0

            growth_str = e.get("growth_rate", "0%").replace("%", "").split()[0]
            try:
                growth = float(growth_str)
            except:
                growth = 0

            rows.append({
                "Company": d.get("company"),
                "Industry": d.get("industry"),
                "ARR_M": rev,
                "YoY_Growth_%": growth,
                "Round": e.get("funding_round", "").split("–")[0].strip(),
                "Investors": len(e.get("investors", [])),
                "Risks": len(e.get("risks", [])),
            })

        df = pd.DataFrame(rows)

        col1, col2 = st.columns(2)

        with col1:
            fig_arr = px.bar(
                df.sort_values("ARR_M", ascending=True),
                x="ARR_M", y="Company", orientation="h",
                color="Industry", title="ARR by Company ($M)",
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            fig_arr.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig_arr, use_container_width=True)

        with col2:
            fig_growth = px.bar(
                df.sort_values("YoY_Growth_%", ascending=True),
                x="YoY_Growth_%", y="Company", orientation="h",
                color="Industry", title="YoY Growth Rate (%)",
                color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            fig_growth.update_layout(height=400, showlegend=False)
            st.plotly_chart(fig_growth, use_container_width=True)

        col3, col4 = st.columns(2)

        with col3:
            fig_bubble = px.scatter(
                df, x="ARR_M", y="YoY_Growth_%",
                size="Investors", color="Industry",
                hover_name="Company", text="Company",
                title="ARR vs Growth Rate (bubble size = # investors)",
                size_max=30,
            )
            fig_bubble.update_traces(textposition="top center")
            fig_bubble.update_layout(height=400)
            st.plotly_chart(fig_bubble, use_container_width=True)

        with col4:
            fig_ind = px.pie(
                df, names="Industry",
                title="Portfolio Distribution by Industry",
                color_discrete_sequence=px.colors.qualitative.Bold,
            )
            fig_ind.update_layout(height=400)
            st.plotly_chart(fig_ind, use_container_width=True)

        st.markdown("### 📋 Full Portfolio Table")
        st.dataframe(df, use_container_width=True, hide_index=True)

    except FileNotFoundError:
        st.warning("⚠️ Dataset not found. Please seed the demo dataset from the Dashboard first.")
    except Exception as e:
        st.error(f"Analytics error: {e}")


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: KNOWLEDGE GRAPH
# ════════════════════════════════════════════════════════════════════════════════
elif page == "🕸️ Knowledge Graph":
    st.markdown("## 🕸️ Knowledge Graph Explorer")

    tab1, tab2, tab3 = st.tabs(["🏢 Company Lookup", "💼 Investor Portfolio", "📊 Graph Stats"])

    with tab1:
        company_input = st.text_input("Enter company name", placeholder="e.g. NovaPay, CortexMD")
        if st.button("🔍 Look Up", type="primary") and company_input:
            result, err = api_post("/graph-query", {"query_type": "company", "entity_name": company_input})
            if result and "error" not in result:
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Company Details**")
                    company_data = result.get("company", {})
                    for k, v in company_data.items():
                        if v and k != "entity_id":
                            st.markdown(f"**{k.replace('_', ' ').title()}:** {v}")

                    st.markdown("**Industries**")
                    for ind in result.get("industries", []):
                        st.markdown(f"- {ind.get('name', '')}")

                with col2:
                    st.markdown("**Investors**")
                    investors = result.get("investors", [])
                    if investors:
                        for inv in investors:
                            st.markdown(f"- 🏦 {inv.get('name', '')}")
                    else:
                        st.caption("No investors found")

                    st.markdown("**Key Risks**")
                    risks = result.get("risks", [])
                    for risk in risks:
                        st.markdown(f"""<span class="risk-badge">⚠️ {risk.get('name', '')[:60]}</span>""",
                                    unsafe_allow_html=True)
            elif result and "error" in result:
                st.warning(result["error"] + ". Try seeding the dataset first.")
            elif err:
                st.error(err)

    with tab2:
        investor_input = st.text_input("Enter investor name", placeholder="e.g. Andreessen, Bessemer")
        if st.button("🔍 Find Portfolio", type="primary") and investor_input:
            result, err = api_post("/graph-query", {"query_type": "investor", "entity_name": investor_input})
            if result:
                portfolio = result.get("portfolio_companies", [])
                st.markdown(f"**{result.get('investor')}** has backed **{result.get('total', 0)}** companies:")
                if portfolio:
                    st.dataframe(pd.DataFrame(portfolio), use_container_width=True, hide_index=True)
                else:
                    st.info("No portfolio companies found for this investor.")

    with tab3:
        stats_result, _ = api_post("/graph-query", {"query_type": "stats"})
        if stats_result:
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Entities", stats_result.get("total_entities", 0))
            col2.metric("Total Relationships", stats_result.get("total_relationships", 0))
            col3.metric("Storage Backend", stats_result.get("storage", "unknown").title())

            if stats_result.get("entity_types"):
                fig = px.pie(
                    values=list(stats_result["entity_types"].values()),
                    names=list(stats_result["entity_types"].keys()),
                    title="Entity Type Distribution",
                )
                st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════════════════════════════
# PAGE: EVALUATE
# ════════════════════════════════════════════════════════════════════════════════
elif page == "⚗️ Evaluate":
    st.markdown("## ⚗️ RAG Evaluation Framework")
    st.markdown("Benchmark the RAG pipeline quality: semantic similarity, answer relevance, context precision, and faithfulness.")

    tab1, tab2 = st.tabs(["🧪 Single Query Eval", "📊 Full Benchmark"])

    with tab1:
        with st.form("eval_form"):
            eval_query = st.text_input("Query", placeholder="What is NovaPay's burn multiple?")
            ground_truth = st.text_area("Ground Truth Answer (optional)", height=100,
                                        placeholder="The expected answer for comparison...")
            eval_submit = st.form_submit_button("🧪 Evaluate", type="primary")

        if eval_submit and eval_query:
            with st.spinner("Running evaluation..."):
                result, err = api_post("/evaluate", {
                    "query": eval_query,
                    "ground_truth": ground_truth if ground_truth else None,
                    "run_benchmark": False,
                })

            if result:
                eval_data = result.get("evaluation", {})
                st.markdown("### Evaluation Results")

                metrics = {
                    "Answer Relevance": eval_data.get("answer_relevance", 0),
                    "Context Precision": eval_data.get("context_precision", 0),
                    "Context Recall": eval_data.get("context_recall", 0),
                    "Faithfulness": eval_data.get("faithfulness", 0),
                    "Semantic Similarity": eval_data.get("semantic_similarity", 0),
                    "Overall Score": eval_data.get("overall_score", 0),
                }

                cols = st.columns(3)
                for i, (name, score) in enumerate(metrics.items()):
                    color = "🟢" if score > 0.7 else "🟡" if score > 0.5 else "🔴"
                    with cols[i % 3]:
                        st.metric(f"{color} {name}", f"{score:.3f}")

                # Radar chart
                fig = go.Figure(data=go.Scatterpolar(
                    r=list(metrics.values()),
                    theta=list(metrics.keys()),
                    fill='toself',
                    line_color='#0366d6',
                    fillcolor='rgba(3,102,214,0.2)',
                ))
                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    title="RAG Quality Radar",
                    height=400,
                )
                st.plotly_chart(fig, use_container_width=True)

                if eval_data.get("answer_preview"):
                    with st.expander("📝 Generated Answer"):
                        st.markdown(eval_data["answer_preview"])
            elif err:
                st.error(err)

    with tab2:
        st.markdown("Run a full benchmark using the built-in Q&A test suite from the VC dataset.")
        threshold = st.slider("Pass/Fail Threshold", 0.3, 0.9, 0.6, 0.05)

        if st.button("🚀 Run Full Benchmark", type="primary"):
            with st.spinner("Running benchmark (this may take 1-2 minutes)..."):
                result, err = api_post("/evaluate", {
                    "query": "benchmark",
                    "run_benchmark": True,
                    "threshold": threshold,
                })

            if result:
                bench = result.get("benchmark", {})
                st.markdown("### Benchmark Results")

                kpi_cols = st.columns(3)
                kpi_cols[0].metric("Total Queries", bench.get("total_queries", 0))
                kpi_cols[1].metric("Pass Rate", f"{bench.get('pass_rate', 0)*100:.1f}%")
                kpi_cols[2].metric("Avg Overall Score", f"{bench.get('avg_overall_score', 0):.3f}")

                summary_data = {
                    "Metric": ["Semantic Similarity", "Answer Relevance", "Context Precision", "Faithfulness", "Overall"],
                    "Score": [
                        bench.get("avg_semantic_similarity", 0),
                        bench.get("avg_answer_relevance", 0),
                        bench.get("avg_context_precision", 0),
                        bench.get("avg_faithfulness", 0),
                        bench.get("avg_overall_score", 0),
                    ]
                }
                summary_df = pd.DataFrame(summary_data)

                fig = px.bar(
                    summary_df, x="Metric", y="Score",
                    color="Score", color_continuous_scale="RdYlGn",
                    title="Average Evaluation Metrics",
                    range_y=[0, 1],
                )
                st.plotly_chart(fig, use_container_width=True)

                if bench.get("individual_results"):
                    st.markdown("### Individual Query Results")
                    ind_df = pd.DataFrame(bench["individual_results"])
                    st.dataframe(ind_df, use_container_width=True, hide_index=True)
            elif err:
                st.error(err)
