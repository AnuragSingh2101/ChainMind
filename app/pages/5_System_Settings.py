"""
System Settings Page for SupplyChain Copilot.
Configure all system parameters.
"""
import streamlit as st
import yaml
from pathlib import Path

# Page config
st.set_page_config(
    page_title="System Settings - SupplyChain Copilot",
    page_icon="⚙️",
    layout="wide",
)

# Header
st.markdown("# ⚙️ System Settings")
st.markdown("Configure all SupplyChain Copilot parameters.")

# Load current config
CONFIG_PATH = Path("config.yaml")

def load_config():
    if CONFIG_PATH.exists():
        with open(CONFIG_PATH, "r") as f:
            return yaml.safe_load(f)
    return {}

def save_config(config):
    with open(CONFIG_PATH, "w") as f:
        yaml.dump(config, f, default_flow_style=False, sort_keys=False)
    st.success("Configuration saved!")

config = load_config()

# Tabs for different setting categories
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📝 Ingestion", "🔪 Processing", "🧠 Embeddings", "🔍 Retrieval", "🤖 Generation", "🛡️ Security"
])

with tab1:
    st.markdown("### Document Ingestion Settings")
    
    col1, col2 = st.columns(2)
    
    with col1:
        ingestion = config.get("ingestion", {})
        
        max_file_size = st.number_input(
            "Max File Size (MB)",
            min_value=1,
            max_value=500,
            value=ingestion.get("max_file_size_mb", 50),
        )
        
        max_pages = st.number_input(
            "Max Pages per PDF",
            min_value=10,
            max_value=5000,
            value=ingestion.get("max_pages_per_pdf", 1000),
        )
        
        ocr_enabled = st.checkbox(
            "Enable OCR",
            value=ingestion.get("ocr_enabled", False),
            help="Requires tesseract installation",
        )
        
        ocr_lang = st.text_input(
            "OCR Language",
            value=ingestion.get("ocr_language", "eng"),
        )
    
    with col2:
        st.markdown("**Supported Extensions**")
        supported = ingestion.get("supported_extensions", [".pdf", ".docx", ".txt", ".md", ".csv"])
        for ext in supported:
            st.code(ext)
        
        if st.button("💾 Save Ingestion Settings"):
            config["ingestion"] = {
                "supported_extensions": supported,
                "max_file_size_mb": max_file_size,
                "max_pages_per_pdf": max_pages,
                "ocr_enabled": ocr_enabled,
                "ocr_language": ocr_lang,
                "chunk_on_upload": ingestion.get("chunk_on_upload", True),
            }
            save_config(config)

with tab2:
    st.markdown("### Text Processing & Chunking")
    
    processing = config.get("processing", {})
    chunking = processing.get("chunking", {})
    cleaning = processing.get("cleaning", {})
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Chunking")
        strategy = st.selectbox(
            "Strategy",
            ["fixed", "recursive", "sentence"],
            index=["fixed", "recursive", "sentence"].index(chunking.get("strategy", "recursive")),
        )
        
        chunk_size = st.number_input(
            "Chunk Size",
            min_value=100,
            max_value=2000,
            value=chunking.get("chunk_size", 512),
        )
        
        chunk_overlap = st.number_input(
            "Chunk Overlap",
            min_value=0,
            max_value=500,
            value=chunking.get("chunk_overlap", 50),
        )
        
        max_chunk = st.number_input(
            "Max Chunk Length",
            min_value=200,
            max_value=4000,
            value=chunking.get("max_chunk_length", 1024),
        )
        
        min_chunk = st.number_input(
            "Min Chunk Length",
            min_value=10,
            max_value=500,
            value=chunking.get("min_chunk_length", 50),
        )
        
        preserve_sentences = st.checkbox(
            "Preserve Sentences",
            value=chunking.get("preserve_sentences", True),
        )
        
        preserve_paragraphs = st.checkbox(
            "Preserve Paragraphs",
            value=chunking.get("preserve_paragraphs", True),
        )
    
    with col2:
        st.markdown("#### Text Cleaning")
        norm_ws = st.checkbox("Normalize Whitespace", value=cleaning.get("normalize_whitespace", True))
        remove_hf = st.checkbox("Remove Headers/Footers", value=cleaning.get("remove_headers_footers", True))
        hf_threshold = st.slider(
            "Header/Footer Threshold",
            0.0, 1.0, cleaning.get("header_footer_threshold", 0.8),
        )
        remove_pn = st.checkbox("Remove Page Numbers", value=cleaning.get("remove_page_numbers", True))
        fix_enc = st.checkbox("Fix Encoding", value=cleaning.get("fix_encoding", True))
        remove_nl = st.checkbox("Remove Extra Newlines", value=cleaning.get("remove_extra_newlines", True))
    
    if st.button("💾 Save Processing Settings"):
        config["processing"] = {
            "chunking": {
                "strategy": strategy,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "max_chunk_length": max_chunk,
                "min_chunk_length": min_chunk,
                "preserve_sentences": preserve_sentences,
                "preserve_paragraphs": preserve_paragraphs,
            },
            "cleaning": {
                "normalize_whitespace": norm_ws,
                "remove_headers_footers": remove_hf,
                "header_footer_threshold": hf_threshold,
                "remove_page_numbers": remove_pn,
                "fix_encoding": fix_enc,
                "remove_extra_newlines": remove_nl,
            },
        }
        save_config(config)

with tab3:
    st.markdown("### Embedding Settings")
    
    embeddings = config.get("embeddings", {})
    
    col1, col2 = st.columns(2)
    
    with col1:
        model_name = st.selectbox(
            "Model",
            [
                "sentence-transformers/all-MiniLM-L6-v2",
                "sentence-transformers/all-mpnet-base-v2",
                "sentence-transformers/all-MiniLM-L12-v2",
                "sentence-transformers/paraphrase-MiniLM-L6-v2",
            ],
            index=0,
        )
        
        device = st.selectbox(
            "Device",
            ["cpu", "cuda", "mps"],
            index=["cpu", "cuda", "mps"].index(embeddings.get("device", "cpu")),
        )
        
        batch_size = st.number_input(
            "Batch Size",
            min_value=1,
            max_value=128,
            value=embeddings.get("batch_size", 32),
        )
    
    with col2:
        normalize = st.checkbox(
            "Normalize Embeddings",
            value=embeddings.get("normalize_embeddings", True),
        )
        
        max_seq = st.number_input(
            "Max Sequence Length",
            min_value=128,
            max_value=512,
            value=embeddings.get("max_seq_length", 512),
        )
        
        cache_dir = st.text_input(
            "Cache Directory",
            value=embeddings.get("model_cache_dir", "./models/embeddings"),
        )
    
    if st.button("💾 Save Embedding Settings"):
        config["embeddings"] = {
            "model_name": model_name,
            "model_cache_dir": cache_dir,
            "batch_size": batch_size,
            "normalize_embeddings": normalize,
            "device": device,
            "max_seq_length": max_seq,
            "embedding_dimension": embeddings.get("embedding_dimension", 384),
        }
        save_config(config)

with tab4:
    st.markdown("### Retrieval Settings")
    
    retrieval = config.get("retrieval", {})
    semantic = retrieval.get("semantic", {})
    bm25 = retrieval.get("bm25", {})
    hybrid = retrieval.get("hybrid", {})
    reranking = retrieval.get("reranking", {})
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Semantic Search")
        sem_top_k = st.number_input("Top-K", 1, 50, semantic.get("top_k", 10), key="sem_k")
        sem_threshold = st.slider("Score Threshold", 0.0, 1.0, semantic.get("score_threshold", 0.3), key="sem_thr")
        
        st.markdown("#### BM25")
        bm25_top_k = st.number_input("Top-K", 1, 50, bm25.get("top_k", 10), key="bm25_k")
        k1 = st.slider("k1", 0.5, 2.0, bm25.get("k1", 1.2), key="bm25_k1")
        b = st.slider("b", 0.0, 1.0, bm25.get("b", 0.75), key="bm25_b")
    
    with col2:
        st.markdown("#### Hybrid Search")
        hyb_top_k = st.number_input("Top-K", 1, 50, hybrid.get("top_k", 10), key="hyb_k")
        fusion = st.selectbox(
            "Fusion Method",
            ["rrf", "weighted"],
            index=["rrf", "weighted"].index(hybrid.get("fusion_method", "rrf")),
            key="hyb_fusion",
        )
        rrf_k = st.number_input("RRF k", 10, 200, hybrid.get("rrf_k", 60), key="hyb_rrf")
        sem_weight = st.slider("Semantic Weight", 0.0, 1.0, hybrid.get("semantic_weight", 0.6), key="hyb_sw")
        bm25_weight = st.slider("BM25 Weight", 0.0, 1.0, hybrid.get("bm25_weight", 0.4), key="hyb_bw")
        hyb_threshold = st.slider("Score Threshold", 0.0, 1.0, hybrid.get("score_threshold", 0.2), key="hyb_thr")
        
        st.markdown("#### Reranking")
        rerank_enabled = st.checkbox("Enable Reranking", value=reranking.get("enabled", True), key="rerank_en")
        rerank_model = st.text_input(
            "Model",
            value=reranking.get("model_name", "cross-encoder/ms-marco-MiniLM-L-6-v2"),
            key="rerank_model",
        )
        rerank_top_k = st.number_input("Top-K", 1, 20, reranking.get("top_k", 5), key="rerank_k")
        rerank_device = st.selectbox(
            "Device",
            ["cpu", "cuda", "mps"],
            index=["cpu", "cuda", "mps"].index(reranking.get("device", "cpu")),
            key="rerank_dev",
        )
    
    if st.button("💾 Save Retrieval Settings"):
        config["retrieval"] = {
            "semantic": {"top_k": sem_top_k, "score_threshold": sem_threshold},
            "bm25": {"top_k": bm25_top_k, "k1": k1, "b": b},
            "hybrid": {
                "top_k": hyb_top_k,
                "fusion_method": fusion,
                "rrf_k": rrf_k,
                "semantic_weight": sem_weight,
                "bm25_weight": bm25_weight,
                "score_threshold": hyb_threshold,
            },
            "reranking": {
                "enabled": rerank_enabled,
                "model_name": rerank_model,
                "top_k": rerank_top_k,
                "batch_size": reranking.get("batch_size", 16),
                "device": rerank_device,
            },
        }
        save_config(config)

with tab5:
    st.markdown("### Generation Settings")
    
    generation = config.get("generation", {})
    gemini = generation.get("gemini", {})
    ollama = generation.get("ollama", {})
    extractive = generation.get("extractive", {})
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### General")
        backend = st.selectbox(
            "Backend",
            ["gemini", "ollama", "extractive"],
            index=["gemini", "ollama", "extractive"].index(generation.get("backend", "gemini")),
        )
        
        st.markdown("#### Gemini (Google API)")
        gemini_model = st.selectbox(
            "Model",
            ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-1.0-pro"],
            index=["gemini-1.5-flash", "gemini-1.5-pro", "gemini-1.0-pro"].index(gemini.get("model", "gemini-1.5-flash")),
        )
        
        gemini_temp = st.slider("Temperature", 0.0, 1.0, gemini.get("temperature", 0.1), key="gem_temp")
        gemini_top_p = st.slider("Top-P", 0.0, 1.0, gemini.get("top_p", 0.9), key="gem_top_p")
        gemini_max_tokens = st.number_input("Max Output Tokens", 256, 8192, gemini.get("max_output_tokens", 2048), key="gem_max")
        
        st.markdown("#### Extractive Fallback")
        ext_sentences = st.number_input("Max Sentences", 1, 20, extractive.get("max_sentences", 5), key="ext_sent")
        ext_relevance = st.slider("Min Relevance", 0.0, 1.0, extractive.get("min_relevance_score", 0.4), key="ext_rel")
    
    with col2:
        st.markdown("#### Ollama (Local)")
        ollama_url = st.text_input("Base URL", value=ollama.get("base_url", "http://localhost:11434"), key="oll_url")
        ollama_model = st.text_input("Model", value=ollama.get("model", "llama3.2:3b"), key="oll_mod")
        ollama_temp = st.slider("Temperature", 0.0, 1.0, ollama.get("temperature", 0.1), key="oll_temp")
        ollama_top_p = st.slider("Top-P", 0.0, 1.0, ollama.get("top_p", 0.9), key="oll_top_p")
        ollama_ctx = st.number_input("Context Window", 512, 32768, ollama.get("num_ctx", 4096), key="oll_ctx")
        ollama_predict = st.number_input("Max Predict", 128, 4096, ollama.get("num_predict", 1024), key="oll_pred")
        ollama_timeout = st.number_input("Timeout (s)", 10, 300, ollama.get("timeout", 60), key="oll_to")
    
    if st.button("💾 Save Generation Settings"):
        config["generation"] = {
            "backend": backend,
            "ollama": {
                "base_url": ollama_url,
                "model": ollama_model,
                "temperature": ollama_temp,
                "top_p": ollama_top_p,
                "num_ctx": ollama_ctx,
                "num_predict": ollama_predict,
                "timeout": ollama_timeout,
            },
            "gemini": {
                "model": gemini_model,
                "temperature": gemini_temp,
                "top_p": gemini_top_p,
                "max_output_tokens": gemini_max_tokens,
                "safety_settings": gemini.get("safety_settings", []),
            },
            "extractive": {
                "max_sentences": ext_sentences,
                "min_relevance_score": ext_relevance,
            },
            "system_prompt": generation.get("system_prompt", ""),
            "user_prompt_template": generation.get("user_prompt_template", ""),
        }
        save_config(config)

with tab6:
    st.markdown("### Security Settings")
    
    security = config.get("security", {})
    
    col1, col2 = st.columns(2)
    
    with col1:
        max_file_size = st.number_input(
            "Max File Size (MB)",
            min_value=1,
            max_value=500,
            value=security.get("max_file_size_mb", 50),
        )
        
        max_query_len = st.number_input(
            "Max Query Length",
            min_value=100,
            max_value=5000,
            value=security.get("max_query_length", 1000),
        )
        
        rate_limit = st.number_input(
            "Rate Limit (requests)",
            min_value=1,
            max_value=100,
            value=security.get("rate_limit_requests", 30),
        )
        
        rate_window = st.number_input(
            "Rate Limit Window (seconds)",
            min_value=10,
            max_value=3600,
            value=security.get("rate_limit_window_seconds", 60),
        )
    
    with col2:
        sanitize = st.checkbox(
            "Sanitize Filenames",
            value=security.get("sanitize_filenames", True),
        )
        
        block_exec = st.checkbox(
            "Block Executable Uploads",
            value=security.get("block_executable_uploads", True),
        )
        
        st.markdown("**Allowed MIME Types**")
        mime_types = security.get("allowed_mime_types", [
            "application/pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "text/plain",
            "text/markdown",
            "text/csv",
        ])
        for mt in mime_types:
            st.code(mt)
    
    if st.button("💾 Save Security Settings"):
        config["security"] = {
            "max_file_size_mb": max_file_size,
            "allowed_mime_types": mime_types,
            "max_query_length": max_query_len,
            "rate_limit_requests": rate_limit,
            "rate_limit_window_seconds": rate_window,
            "sanitize_filenames": sanitize,
            "block_executable_uploads": block_exec,
        }
        save_config(config)

# Raw config view
with st.expander("📄 View Raw config.yaml"):
    with open(CONFIG_PATH, "r") as f:
        st.code(f.read(), language="yaml")