"""
Retrieval Explorer Page for SupplyChain Copilot.
Compare semantic, BM25, hybrid, and reranked search results.
"""
import streamlit as st
import pandas as pd

# Page config
st.set_page_config(
    page_title="Retrieval Explorer - SupplyChain Copilot",
    page_icon="🔍",
    layout="wide",
)

# Initialize retrieval systems
if "retrieval_systems" not in st.session_state:
    st.session_state.retrieval_systems = {}

def get_retrieval_system(name: str):
    if name not in st.session_state.retrieval_systems:
        if name == "semantic":
            from src.retrieval import create_semantic_search
            st.session_state.retrieval_systems[name] = create_semantic_search()
        elif name == "bm25":
            from src.retrieval import create_bm25_search
            st.session_state.retrieval_systems[name] = create_bm25_search()
            if not st.session_state.retrieval_systems[name].index._built:
                st.session_state.retrieval_systems[name].build_index()
        elif name == "hybrid":
            from src.retrieval import create_hybrid_search
            st.session_state.retrieval_systems[name] = create_hybrid_search()
        elif name == "hybrid_reranked":
            from src.retrieval import create_hybrid_search
            from src.retrieval.reranker import create_reranker
            st.session_state.retrieval_systems[name] = create_hybrid_search()
    return st.session_state.retrieval_systems[name]

# Header
st.markdown("# 🔍 Retrieval Explorer")
st.markdown("Compare different retrieval strategies side by side.")

# Search interface
col1, col2 = st.columns([3, 1])

with col1:
    query = st.text_input(
        "Search Query",
        placeholder="Enter your search query...",
        key="retrieval_query",
    )

with col2:
    top_k = st.number_input("Top-K", min_value=1, max_value=20, value=10)

# Strategy selection
st.markdown("### Strategies to Compare")
col1, col2, col3, col4 = st.columns(4)

strategies = {}
with col1:
    strategies["semantic"] = st.checkbox("🧠 Semantic", value=True)
with col2:
    strategies["bm25"] = st.checkbox("🔤 BM25", value=True)
with col3:
    strategies["hybrid"] = st.checkbox("🔀 Hybrid (RRF)", value=True)
with col4:
    strategies["hybrid_reranked"] = st.checkbox("⚡ Hybrid + Reranked", value=True)

# Search button
if st.button("🔍 Search", type="primary", disabled=not query):
    if not any(strategies.values()):
        st.warning("Select at least one strategy")
    else:
        # Run searches
        results = {}
        
        progress = st.progress(0)
        status = st.empty()
        
        selected_strategies = [k for k, v in strategies.items() if v]
        
        for i, strategy_name in enumerate(selected_strategies):
            status.text(f"Running {strategy_name}...")
            
            try:
                system = get_retrieval_system(strategy_name)
                
                if strategy_name == "semantic":
                    results[strategy_name] = system.search(query, top_k=top_k)
                elif strategy_name == "bm25":
                    results[strategy_name] = system.search(query, top_k=top_k)
                elif strategy_name == "hybrid":
                    results[strategy_name] = system.search(query, top_k=top_k)
                elif strategy_name == "hybrid_reranked":
                    # Get hybrid results then rerank
                    hybrid_results = system.search(query, top_k=top_k * 2)
                    from src.retrieval.reranker import create_reranker
                    reranker = create_reranker()
                    if reranker.is_available():
                        results[strategy_name] = reranker.rerank(query, hybrid_results, top_k=top_k)
                    else:
                        results[strategy_name] = hybrid_results[:top_k]
                        
            except Exception as e:
                st.error(f"Error in {strategy_name}: {e}")
                results[strategy_name] = []
            
            progress.progress((i + 1) / len(selected_strategies))
        
        status.text("Done!")
        
        # Store in session state for display
        st.session_state.retrieval_results = results
        st.session_state.retrieval_query = query

# Display results
if "retrieval_results" in st.session_state:
    results = st.session_state.retrieval_results
    query = st.session_state.retrieval_query
    
    st.markdown(f"## Results for: *{query}*")
    
    # Create tabs for each strategy
    strategy_tabs = st.tabs([name.replace("_", " ").title() for name in results.keys()])
    
    for tab, (name, strategy_results) in zip(strategy_tabs, results.items()):
        with tab:
            if not strategy_results:
                st.info("No results found")
                continue
            
            # Summary metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Results", len(strategy_results))
            with col2:
                avg_score = sum(r.score for r in strategy_results) / len(strategy_results)
                st.metric("Avg Score", f"{avg_score:.3f}")
            with col3:
                top_score = strategy_results[0].score if strategy_results else 0
                st.metric("Top Score", f"{top_score:.3f}")
            
            # Results table
            df_data = []
            for r in strategy_results:
                df_data.append({
                    "Rank": r.rank,
                    "Score": f"{r.score:.4f}",
                    "Document": r.chunk.filename,
                    "Page": r.chunk.page_number or "-",
                    "Section": r.chunk.section or "-",
                    "Chars": r.chunk.char_count,
                    "Preview": r.chunk.text[:150] + "...",
                })
            
            df = pd.DataFrame(df_data)
            st.dataframe(df, use_container_width=True, hide_index=True)
            
            # Detailed view
            with st.expander("📄 View Full Passages"):
                for r in strategy_results:
                    st.markdown(f"**Rank {r.rank}** | Score: {r.score:.4f} | {r.chunk.filename} | Page: {r.chunk.page_number or 'N/A'}")
                    st.text(r.chunk.text)
                    st.markdown("---")
    
    # Comparison view
    st.markdown("## 📊 Side-by-Side Comparison")
    
    # Compare top 5 from each
    comparison_data = []
    max_results = max(len(r) for r in results.values()) if results else 0
    
    for rank in range(1, min(6, max_results + 1)):
        row = {"Rank": rank}
        for name, strategy_results in results.items():
            if rank <= len(strategy_results):
                r = strategy_results[rank - 1]
                row[f"{name} (Score)"] = f"{r.score:.4f}"
                row[f"{name} (Doc)"] = r.chunk.filename
            else:
                row[f"{name} (Score)"] = "-"
                row[f"{name} (Doc)"] = "-"
        comparison_data.append(row)
    
    if comparison_data:
        comp_df = pd.DataFrame(comparison_data)
        st.dataframe(comp_df, use_container_width=True, hide_index=True)
    
    # Score distribution chart
    st.markdown("### Score Distribution")
    
    chart_data = []
    for name, strategy_results in results.items():
        for r in strategy_results:
            chart_data.append({
                "Strategy": name.replace("_", " ").title(),
                "Rank": r.rank,
                "Score": r.score,
            })
    
    if chart_data:
        chart_df = pd.DataFrame(chart_data)
        st.line_chart(
            chart_df.pivot(index="Rank", columns="Strategy", values="Score"),
            use_container_width=True,
        )