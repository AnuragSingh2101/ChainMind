"""
Knowledge Chat Page for SupplyChain Copilot.
Ask questions and get grounded answers with citations.
"""
import streamlit as st
from datetime import datetime

# Page config
st.set_page_config(
    page_title="Knowledge Chat - SupplyChain Copilot",
    page_icon="💬",
    layout="wide",
)

# Initialize session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "answer_generator" not in st.session_state:
    from src.generation import create_answer_generator
    st.session_state.answer_generator = create_answer_generator()

if "retrieval_systems" not in st.session_state:
    st.session_state.retrieval_systems = {}

def get_answer_generator():
    return st.session_state.answer_generator

def get_retrieval_system(strategy: str):
    if strategy not in st.session_state.retrieval_systems:
        if strategy == "semantic_only":
            from src.retrieval import create_semantic_search
            st.session_state.retrieval_systems[strategy] = create_semantic_search()
        elif strategy == "bm25_only":
            from src.retrieval import create_bm25_search
            st.session_state.retrieval_systems[strategy] = create_bm25_search()
            if not st.session_state.retrieval_systems[strategy].index._built:
                st.session_state.retrieval_systems[strategy].build_index()
        elif strategy == "hybrid":
            from src.retrieval import create_hybrid_search
            st.session_state.retrieval_systems[strategy] = create_hybrid_search()
        elif strategy == "hybrid_reranked":
            from src.retrieval import create_hybrid_search
            from src.retrieval.reranker import create_reranker
            st.session_state.retrieval_systems[strategy] = create_hybrid_search()
    return st.session_state.retrieval_systems[strategy]

# Header
st.markdown("# 💬 Knowledge Chat")
st.markdown("Ask questions about your supply-chain documents. Answers are grounded in uploaded content with citations.")

# Sidebar settings
with st.sidebar:
    st.markdown("### ⚙️ Chat Settings")
    
    strategy = st.selectbox(
        "Retrieval Strategy",
        ["hybrid_reranked", "hybrid", "semantic_only", "bm25_only"],
        index=0,
        help="Hybrid + Reranked combines semantic + keyword search with cross-encoder reranking"
    )
    
    backend = st.selectbox(
        "LLM Backend",
        ["gemini", "ollama", "extractive"],
        index=0,
        help="Gemini: Google API (requires key). Ollama: Local (requires Ollama running). Extractive: No LLM needed."
    )
    
    use_reranking = st.checkbox("Use Reranking", value=True)
    
    show_sources = st.checkbox("Show Source Passages", value=True)
    show_retrieval = st.checkbox("Show Retrieval Details", value=False)
    
    if st.button("🗑️ Clear Chat History"):
        st.session_state.chat_history = []
        st.rerun()

# Main chat interface
chat_container = st.container()

with chat_container:
    # Display chat history
    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            
            if msg["role"] == "assistant" and "metadata" in msg:
                meta = msg["metadata"]
                
                # Confidence indicator
                conf = meta.get("confidence", 0)
                conf_color = "green" if conf > 0.7 else "orange" if conf > 0.4 else "red"
                st.markdown(f"<span style='color:{conf_color}'>● Confidence: {conf:.0%}</span>", unsafe_allow_html=True)
                
                # Sources
                if show_sources and meta.get("citations"):
                    with st.expander("📚 Sources"):
                        for i, citation in enumerate(meta["citations"]):
                            st.markdown(f"**{citation}**")
                            if i < len(meta.get("source_chunks", [])):
                                chunk = meta["source_chunks"][i]
                                st.caption(f"Score: {chunk.score:.3f} | Page: {chunk.chunk.page_number or 'N/A'} | Section: {chunk.chunk.section or 'N/A'}")
                                st.text(chunk.chunk.text[:300] + "...")
                
                # Retrieval details
                if show_retrieval and meta.get("retrieval_results"):
                    with st.expander("🔍 Retrieval Details"):
                        st.json({
                            "strategy": meta.get("strategy", "unknown"),
                            "retrieved": len(meta.get("retrieval_results", [])),
                            "reranked": len(meta.get("reranked_results", [])),
                            "top_scores": [r.score for r in meta.get("retrieval_results", [])[:5]],
                        })

# Chat input
if prompt := st.chat_input("Ask a question about your supply-chain documents..."):
    # Add user message
    st.session_state.chat_history.append({"role": "user", "content": prompt})
    
    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                generator = get_answer_generator()
                
                result = generator.generate_answer(
                    question=prompt,
                    backend=backend,
                    use_reranking=use_reranking,
                )
                
                # Display answer
                st.markdown(result.answer)
                
                # Confidence
                conf = result.confidence
                conf_color = "green" if conf > 0.7 else "orange" if conf > 0.4 else "red"
                st.markdown(f"<span style='color:{conf_color}'>● Confidence: {conf:.0%}</span>", unsafe_allow_html=True)
                
                # Sources
                if show_sources and result.citations:
                    with st.expander("📚 Sources"):
                        for i, citation in enumerate(result.citations):
                            st.markdown(f"**{citation}**")
                            if i < len(result.source_chunks):
                                chunk = result.source_chunks[i]
                                st.caption(f"Score: {chunk.score:.3f} | Page: {chunk.chunk.page_number or 'N/A'} | Section: {chunk.chunk.section or 'N/A'}")
                                st.text(chunk.chunk.text[:300] + "...")
                
                # Retrieval details
                if show_retrieval:
                    with st.expander("🔍 Retrieval Details"):
                        st.json({
                            "strategy": strategy,
                            "backend": backend,
                            "retrieved": len(result.retrieval_results),
                            "reranked": len(result.reranked_results),
                            "mode": result.mode,
                            "top_scores": [r.score for r in result.retrieval_results[:5]],
                        })
                
                # Add to history
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": result.answer,
                    "metadata": {
                        "confidence": result.confidence,
                        "citations": result.citations,
                        "source_chunks": result.source_chunks,
                        "retrieval_results": result.retrieval_results,
                        "reranked_results": result.reranked_results,
                        "strategy": strategy,
                        "mode": result.mode,
                    }
                })
                
            except Exception as e:
                st.error(f"Error generating answer: {e}")
                st.session_state.chat_history.append({
                    "role": "assistant",
                    "content": f"Sorry, I encountered an error: {str(e)}",
                    "metadata": {}
                })
    
    st.rerun()

# Example questions
with st.expander("💡 Example Questions"):
    examples = [
        "What is safety stock and how is it calculated?",
        "What is the reorder point formula?",
        "What procedures should be followed when a shipment is delayed?",
        "Explain the difference between FIFO and FEFO inventory management.",
        "What are the documented warehouse receiving procedures?",
        "What does the supplier agreement say about delivery penalties?",
        "What are the transportation requirements for temperature-controlled shipments?",
        "Summarize the inventory management policy.",
    ]
    
    cols = st.columns(2)
    for i, example in enumerate(examples):
        with cols[i % 2]:
            if st.button(example, key=f"example_{i}", use_container_width=True):
                st.session_state.chat_history.append({"role": "user", "content": example})
                st.rerun()