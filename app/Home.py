"""
SupplyChain Copilot - Main Streamlit Application Entry Point.
"""
import streamlit as st

# Page config
st.set_page_config(
    page_title="SupplyChain Copilot",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .metric-value {
        font-size: 2rem;
        font-weight: 700;
        color: #1f77b4;
    }
    .metric-label {
        font-size: 0.9rem;
        color: #666;
    }
    .stButton>button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if "initialized" not in st.session_state:
    st.session_state.initialized = True
    st.session_state.vector_store = None
    st.session_state.document_manager = None
    st.session_state.answer_generator = None
    st.session_state.retrieval_systems = {}

def get_vector_store():
    """Get or create vector store."""
    if st.session_state.vector_store is None:
        try:
            from src.vectorstore import create_vector_store
            st.session_state.vector_store = create_vector_store()
        except Exception as e:
            st.error(f"Failed to initialize vector store: {e}")
            return None
    return st.session_state.vector_store

def get_document_manager():
    """Get or create document manager."""
    if st.session_state.document_manager is None:
        try:
            from src.ingestion import create_document_manager
            st.session_state.document_manager = create_document_manager()
        except Exception as e:
            st.error(f"Failed to initialize document manager: {e}")
            return None
    return st.session_state.document_manager

def get_answer_generator():
    """Get or create answer generator."""
    if st.session_state.answer_generator is None:
        try:
            from src.generation import create_answer_generator
            st.session_state.answer_generator = create_answer_generator()
        except Exception as e:
            st.error(f"Failed to initialize answer generator: {e}")
            return None
    return st.session_state.answer_generator

# Header
st.markdown('<div class="main-header">📦 SupplyChain Copilot</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">RAG-Based Logistics Knowledge Assistant</div>', unsafe_allow_html=True)

# Initialize components
vector_store = get_vector_store()
doc_manager = get_document_manager()

# Get stats
if vector_store:
    try:
        stats = vector_store.get_stats()
    except Exception as e:
        st.error(f"Error getting stats: {e}")
        stats = None
else:
    stats = None

if doc_manager:
    try:
        doc_stats = doc_manager.get_stats()
    except Exception as e:
        doc_stats = {"total_documents": 0, "indexed_documents": 0, "total_chars": 0}
else:
    doc_stats = {"total_documents": 0, "indexed_documents": 0, "total_chars": 0}

# Overview Metrics
st.markdown("## 📊 System Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{doc_stats.get('total_documents', 0)}</div>
            <div class="metric-label">Total Documents</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col2:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{doc_stats.get('indexed_documents', 0)}</div>
            <div class="metric-label">Indexed Documents</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col3:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{stats.total_chunks if stats else 0}</div>
            <div class="metric-label">Vector Chunks</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col4:
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-value">{stats.embedding_dimension if stats else 384}</div>
            <div class="metric-label">Embedding Dimension</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# Tabs for different views
tab1, tab2, tab3 = st.tabs(["📈 Index Status", "📋 Document List", "⚙️ Configuration"])

with tab1:
    st.markdown("### Vector Store Status")
    
    if stats:
        col_a, col_b = st.columns(2)
        
        with col_a:
            st.metric("Collection", stats.collection_name)
            st.metric("Distance Metric", stats.distance_metric)
            st.metric("Total Chunks", stats.total_chunks)
        
        with col_b:
            st.metric("Total Documents", stats.total_documents)
            st.metric("Embedding Dimension", stats.embedding_dimension)
            st.metric("Persist Directory", stats.persist_directory)
        
        # Health check
        if st.button("🔄 Run Health Check"):
            with st.spinner("Checking vector store health..."):
                healthy = vector_store.health_check()
                if healthy:
                    st.success("✅ Vector store is healthy")
                else:
                    st.error("❌ Vector store health check failed")
    else:
        st.warning("Vector store not initialized")

with tab2:
    st.markdown("### Document Registry")
    
    if doc_manager:
        docs = doc_manager.list_documents()
        
        if docs:
            import pandas as pd
            df = pd.DataFrame(docs)
            df["loaded_at"] = pd.to_datetime(df["loaded_at"]).dt.strftime("%Y-%m-%d %H:%M")
            df["file_size_mb"] = (df["file_size"] / (1024*1024)).round(2)
            
            # Display with selection
            st.dataframe(
                df[["filename", "document_id", "file_size_mb", "total_chars", "total_words", "indexed", "chunk_count", "loaded_at"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No documents in registry. Go to Document Management to upload files.")
    else:
        st.warning("Document manager not initialized")

with tab3:
    st.markdown("### Current Configuration")
    
    try:
        from src.config import get_settings
        settings = get_settings()
        
        config_data = {
            "Chunking": {
                "Strategy": settings.processing.chunking.strategy,
                "Chunk Size": settings.processing.chunking.chunk_size,
                "Chunk Overlap": settings.processing.chunking.chunk_overlap,
            },
            "Embeddings": {
                "Model": settings.embeddings.model_name,
                "Device": settings.embeddings.device,
                "Batch Size": settings.embeddings.batch_size,
            },
            "Retrieval": {
                "Top-K": settings.retrieval.hybrid.top_k,
                "Fusion Method": settings.retrieval.hybrid.fusion_method,
                "RRF K": settings.retrieval.hybrid.rrf_k,
                "Reranking": settings.retrieval.reranking.enabled,
            },
            "Generation": {
                "Backend": settings.generation.backend,
                "Model": settings.generation.gemini.model if settings.generation.backend == "gemini" else settings.generation.ollama.model,
                "Temperature": settings.generation.gemini.temperature,
            },
        }
        
        for section, params in config_data.items():
            with st.expander(f"📁 {section}"):
                for key, value in params.items():
                    st.text(f"{key}: {value}")
                    
    except Exception as e:
        st.error(f"Error loading configuration: {e}")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style="text-align: center; color: #666;">
        SupplyChain Copilot v1.0.0 | RAG-Based Logistics Knowledge Assistant
    </div>
    """,
    unsafe_allow_html=True,
)