"""
Evaluation Lab Page for SupplyChain Copilot.
Run benchmarks and evaluate RAG system performance.
"""
import streamlit as st
import pandas as pd
import json
import time
from datetime import datetime

# Page config
st.set_page_config(
    page_title="Evaluation Lab - SupplyChain Copilot",
    page_icon="🧪",
    layout="wide",
)

# Header
st.markdown("# 🧪 Evaluation Lab")
st.markdown("Run benchmarks and evaluate retrieval/generation quality.")

# Initialize components
if "evaluation_dataset" not in st.session_state:
    from src.evaluation import create_evaluation_dataset
    st.session_state.evaluation_dataset = create_evaluation_dataset()

if "vector_store" not in st.session_state:
    from src.vectorstore import create_vector_store
    st.session_state.vector_store = create_vector_store()

dataset = st.session_state.evaluation_dataset
vector_store = st.session_state.vector_store

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📊 Dataset", "🏃 Run Benchmark", "📈 Results", "📤 Export"])

with tab1:
    st.markdown("### Evaluation Dataset")
    
    stats = dataset.get_stats()
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Examples", stats.get("total", 0))
    with col2:
        st.metric("Categories", len(stats.get("categories", {})))
    with col3:
        st.metric("Difficulties", len(stats.get("difficulties", {})))
    
    # Category distribution
    if stats.get("categories"):
        st.markdown("#### Category Distribution")
        cat_df = pd.DataFrame(list(stats["categories"].items()), columns=["Category", "Count"])
        st.bar_chart(cat_df.set_index("Category"))
    
    # Difficulty distribution
    if stats.get("difficulties"):
        st.markdown("#### Difficulty Distribution")
        diff_df = pd.DataFrame(list(stats["difficulties"].items()), columns=["Difficulty", "Count"])
        st.bar_chart(diff_df.set_index("Difficulty"))
    
    # View examples
    st.markdown("#### Examples")
    
    filter_col1, filter_col2 = st.columns(2)
    with filter_col1:
        category_filter = st.selectbox(
            "Filter by Category",
            ["All"] + dataset.get_categories(),
        )
    with filter_col2:
        difficulty_filter = st.selectbox(
            "Filter by Difficulty",
            ["All"] + dataset.get_difficulties(),
        )
    
    examples = dataset.filter(
        category=None if category_filter == "All" else category_filter,
        difficulty=None if difficulty_filter == "All" else difficulty_filter,
    )
    
    for ex in examples:
        with st.expander(f"{ex.id}: {ex.question[:80]}..."):
            st.markdown(f"**Question:** {ex.question}")
            st.markdown(f"**Expected Answer:** {ex.expected_answer}")
            st.markdown(f"**Category:** {ex.category} | **Difficulty:** {ex.difficulty}")
            st.markdown(f"**Relevant Docs:** {', '.join(ex.relevant_doc_ids) if ex.relevant_doc_ids else 'Not specified'}")

with tab2:
    st.markdown("### Run Benchmark")
    
    # Strategy selection
    st.markdown("#### Strategies to Evaluate")
    all_strategies = ["semantic_only", "bm25_only", "hybrid", "hybrid_reranked"]
    selected_strategies = st.multiselect(
        "Select strategies",
        all_strategies,
        default=all_strategies,
    )
    
    # Parameters
    col1, col2 = st.columns(2)
    with col1:
        retrieval_top_k = st.number_input("Retrieval Top-K", 1, 20, 10)
    with col2:
        rerank_top_k = st.number_input("Rerank Top-K", 1, 10, 5)
    
    include_generation = st.checkbox("Include Generation Evaluation", value=True)
    
    # Filter options
    st.markdown("#### Filter Dataset")
    eval_category = st.selectbox("Category", ["All"] + dataset.get_categories(), key="eval_cat")
    eval_difficulty = st.selectbox("Difficulty", ["All"] + dataset.get_difficulties(), key="eval_diff")
    
    if st.button("🚀 Run Benchmark", type="primary", disabled=not selected_strategies):
        # Filter examples
        eval_examples = dataset.filter(
            category=None if eval_category == "All" else eval_category,
            difficulty=None if eval_difficulty == "All" else eval_difficulty,
        )
        
        if not eval_examples:
            st.warning("No examples match the filter criteria")
        else:
            st.info(f"Running benchmark on {len(eval_examples)} examples...")
            
            # Create benchmark runner
            from src.evaluation import BenchmarkRunner, BenchmarkConfig
            
            config = BenchmarkConfig(
                strategies=selected_strategies,
                k_values=[1, 3, 5, 10],
                retrieval_top_k=retrieval_top_k,
                rerank_top_k=rerank_top_k,
                include_generation=include_generation,
            )
            
            runner = BenchmarkRunner(dataset, vector_store, config)
            
            # Override dataset examples
            runner.dataset.examples = eval_examples
            
            # Run with progress
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            start_time = time.time()
            
            try:
                # Run retrieval benchmark
                status_text.text("Running retrieval benchmark...")
                strategy_results = runner.run_retrieval_benchmark(selected_strategies)
                progress_bar.progress(0.5)
                
                # Run generation benchmark
                if include_generation:
                    status_text.text("Running generation benchmark...")
                    strategy_results = runner.run_generation_benchmark(strategy_results)
                
                progress_bar.progress(1.0)
                status_text.text("Benchmark completed!")
                
                # Store results
                st.session_state.benchmark_results = {
                    "timestamp": datetime.now().isoformat(),
                    "config": config,
                    "strategy_results": strategy_results,
                    "dataset_stats": dataset.get_stats(),
                    "num_examples": len(eval_examples),
                    "duration": time.time() - start_time,
                }
                
                st.success(f"Benchmark completed in {time.time() - start_time:.1f}s")
                
            except Exception as e:
                st.error(f"Benchmark failed: {e}")
                import traceback
                st.code(traceback.format_exc())

with tab3:
    st.markdown("### Benchmark Results")
    
    if "benchmark_results" in st.session_state:
        results = st.session_state.benchmark_results
        strategy_results = results["strategy_results"]
        
        # Summary table
        st.markdown("#### Retrieval Metrics Summary")
        
        summary_data = []
        for name, result in strategy_results.items():
            m = result.retrieval_metrics
            summary_data.append({
                "Strategy": name.replace("_", " ").title(),
                "MRR": f"{m.mrr:.4f}",
                "MAP": f"{m.map:.4f}",
                "P@1": f"{m.precision_at_k.get(1, 0):.4f}",
                "P@3": f"{m.precision_at_k.get(3, 0):.4f}",
                "P@5": f"{m.precision_at_k.get(5, 0):.4f}",
                "P@10": f"{m.precision_at_k.get(10, 0):.4f}",
                "R@1": f"{m.recall_at_k.get(1, 0):.4f}",
                "R@5": f"{m.recall_at_k.get(5, 0):.4f}",
                "Hit@5": f"{m.hit_rate_at_k.get(5, 0):.4f}",
                "nDCG@10": f"{m.ndcg_at_k.get(10, 0):.4f}",
                "Avg Latency (ms)": f"{result.avg_latency_ms:.1f}",
            })
        
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, use_container_width=True, hide_index=True)
        
        # Generation metrics
        if any(r.generation_metrics for r in strategy_results.values()):
            st.markdown("#### Generation Metrics")
            
            gen_data = []
            for name, result in strategy_results.items():
                if result.generation_metrics:
                    g = result.generation_metrics
                    gen_data.append({
                        "Strategy": name.replace("_", " ").title(),
                        "Faithfulness": f"{g.faithfulness:.4f}",
                        "Answer Relevance": f"{g.answer_relevance:.4f}",
                        "Context Relevance": f"{g.context_relevance:.4f}",
                        "Citation Correctness": f"{g.citation_correctness:.4f}",
                        "Answer Completeness": f"{g.answer_completeness:.4f}",
                    })
            
            if gen_data:
                gen_df = pd.DataFrame(gen_data)
                st.dataframe(gen_df, use_container_width=True, hide_index=True)
        
        # Detailed per-strategy view
        st.markdown("#### Detailed Results")
        
        for name, result in strategy_results.items():
            with st.expander(f"📊 {name.replace('_', ' ').title()} Details"):
                m = result.retrieval_metrics
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Precision@K**")
                    st.json(m.precision_at_k)
                    st.markdown("**Recall@K**")
                    st.json(m.recall_at_k)
                
                with col2:
                    st.markdown("**Hit Rate@K**")
                    st.json(m.hit_rate_at_k)
                    st.markdown("**nDCG@K**")
                    st.json(m.ndcg_at_k)
                
                st.markdown(f"**MRR:** {m.mrr:.4f} | **MAP:** {m.map:.4f} | **Avg Latency:** {result.avg_latency_ms:.1f}ms")
                
                if result.errors:
                    st.markdown("**Errors:**")
                    for err in result.errors:
                        st.error(err)
    else:
        st.info("Run a benchmark first to see results.")

with tab4:
    st.markdown("### Export Results")
    
    if "benchmark_results" in st.session_state:
        results = st.session_state.benchmark_results
        
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("📥 Export JSON"):
                import json
                
                def serialize(obj):
                    if hasattr(obj, '__dict__'):
                        return {k: serialize(v) for k, v in obj.__dict__.items()}
                    elif isinstance(obj, dict):
                        return {k: serialize(v) for k, v in obj.items()}
                    elif isinstance(obj, (list, tuple)):
                        return [serialize(v) for v in obj]
                    elif isinstance(obj, (str, int, float, bool)) or obj is None:
                        return obj
                    else:
                        return str(obj)
                
                serializable = serialize(results)
                json_str = json.dumps(serializable, indent=2)
                
                st.download_button(
                    label="Download JSON",
                    data=json_str,
                    file_name=f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                    mime="application/json",
                )
        
        with col2:
            if st.button("📊 Export CSV Summary"):
                strategy_results = results["strategy_results"]
                
                csv_data = []
                for name, result in strategy_results.items():
                    m = result.retrieval_metrics
                    row = {
                        "strategy": name,
                        "mrr": m.mrr,
                        "map": m.map,
                        "avg_latency_ms": result.avg_latency_ms,
                    }
                    for k in [1, 3, 5, 10]:
                        row[f"precision_at_{k}"] = m.precision_at_k.get(k, 0)
                        row[f"recall_at_{k}"] = m.recall_at_k.get(k, 0)
                        row[f"hit_rate_at_{k}"] = m.hit_rate_at_k.get(k, 0)
                        row[f"ndcg_at_{k}"] = m.ndcg_at_k.get(k, 0)
                    
                    if result.generation_metrics:
                        g = result.generation_metrics
                        row["faithfulness"] = g.faithfulness
                        row["answer_relevance"] = g.answer_relevance
                        row["context_relevance"] = g.context_relevance
                        row["citation_correctness"] = g.citation_correctness
                        row["answer_completeness"] = g.answer_completeness
                    
                    csv_data.append(row)
                
                csv_df = pd.DataFrame(csv_data)
                csv_str = csv_df.to_csv(index=False)
                
                st.download_button(
                    label="Download CSV",
                    data=csv_str,
                    file_name=f"benchmark_summary_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                    mime="text/csv",
                )
        
        # Show raw JSON
        with st.expander("📄 View Raw Results"):
            st.json(results)
    else:
        st.info("Run a benchmark first to export results.")