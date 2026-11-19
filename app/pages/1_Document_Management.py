"""
Document Management Page for SupplyChain Copilot.
Upload, preview, index, and manage documents.
"""
import streamlit as st
import tempfile
import os
from pathlib import Path

# Page config
st.set_page_config(
    page_title="Document Management - SupplyChain Copilot",
    page_icon="📄",
    layout="wide",
)

# Initialize session state components
def get_document_manager():
    if "document_manager" not in st.session_state:
        from src.ingestion import create_document_manager
        st.session_state.document_manager = create_document_manager()
    return st.session_state.document_manager

def get_vector_store():
    if "vector_store" not in st.session_state:
        from src.vectorstore import create_vector_store
        st.session_state.vector_store = create_vector_store()
    return st.session_state.vector_store

doc_manager = get_document_manager()
vector_store = get_vector_store()

# Header
st.markdown("# 📄 Document Management")
st.markdown("Upload, preview, and index supply-chain documents.")

# Tabs
tab1, tab2, tab3, tab4 = st.tabs(["📤 Upload", "👁️ Preview", "🔍 Inspect Chunks", "🗂️ Manage"])

with tab1:
    st.markdown("### Upload Documents")
    
    uploaded_files = st.file_uploader(
        "Choose files",
        type=["pdf", "docx", "txt", "md", "csv"],
        accept_multiple_files=True,
        help="Supported: PDF, DOCX, TXT, Markdown, CSV (max 50MB each)",
    )
    
    col1, col2 = st.columns(2)
    with col1:
        copy_to_raw = st.checkbox("Copy to raw storage", value=True)
    with col2:
        skip_duplicates = st.checkbox("Skip duplicates", value=True)
    
    if uploaded_files:
        if st.button("📥 Ingest Documents", type="primary"):
            progress_bar = st.progress(0)
            status_text = st.empty()
            
            results = []
            for i, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"Processing {uploaded_file.name}...")
                
                # Save to temp file
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=Path(uploaded_file.name).suffix
                ) as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name
                
                try:
                    record = doc_manager.ingest_file(
                        tmp_path,
                        copy_to_raw=copy_to_raw,
                        skip_duplicates=skip_duplicates,
                    )
                    results.append({
                        "filename": uploaded_file.name,
                        "document_id": record.document_id,
                        "status": "success" if not record.error else "error",
                        "chars": record.total_chars,
                        "words": record.total_words,
                        "error": record.error,
                    })
                except Exception as e:
                    results.append({
                        "filename": uploaded_file.name,
                        "status": "error",
                        "error": str(e),
                    })
                finally:
                    # Clean up temp file
                    try:
                        os.unlink(tmp_path)
                    except:
                        pass
                
                progress_bar.progress((i + 1) / len(uploaded_files))
            
            status_text.text("Done!")
            
            # Show results
            st.markdown("### Ingestion Results")
            for result in results:
                if result["status"] == "success":
                    st.success(f"✅ {result['filename']} - {result['chars']} chars, {result['words']} words")
                else:
                    st.error(f"❌ {result['filename']} - {result.get('error', 'Unknown error')}")

with tab2:
    st.markdown("### Document Preview")
    
    if doc_manager:
        docs = doc_manager.list_documents()
        
        if docs:
            doc_options = {f"{d['filename']} ({d['document_id'][:12]}...)": d['document_id'] for d in docs}
            selected = st.selectbox("Select document to preview", options=list(doc_options.keys()))
            
            if selected:
                doc_id = doc_options[selected]
                loaded_doc = doc_manager.load_document_content(doc_id)
                
                if loaded_doc:
                    # Show metadata
                    with st.expander("📋 Document Metadata"):
                        st.json(loaded_doc.metadata)
                    
                    # Show content
                    if hasattr(loaded_doc, 'pages'):  # PDF
                        page_num = st.slider("Page", 1, len(loaded_doc.pages), 1)
                        page = loaded_doc.pages[page_num - 1]
                        st.text_area(f"Page {page_num}", page.text, height=400)
                        
                        if page.has_images:
                            st.info(f"Page contains {page.image_count} image(s)")
                    
                    elif hasattr(loaded_doc, 'sections'):  # DOCX or Text
                        section_idx = st.selectbox(
                            "Section",
                            range(len(loaded_doc.sections)),
                            format_func=lambda i: f"{loaded_doc.sections[i].heading} (Level {loaded_doc.sections[i].level})"
                        )
                        section = loaded_doc.sections[section_idx]
                        st.text_area(f"Section: {section.heading}", section.text, height=400)
                        
                        if section.tables:
                            st.markdown("#### Tables")
                            for j, table in enumerate(section.tables):
                                st.dataframe(table)
                else:
                    st.error("Failed to load document content")
        else:
            st.info("No documents available. Upload documents first.")

with tab3:
    st.markdown("### Chunk Inspection")
    
    if doc_manager and vector_store:
        docs = doc_manager.list_documents()
        
        if docs:
            doc_options = {f"{d['filename']} ({d['document_id'][:12]}...)": d['document_id'] for d in docs}
            selected = st.selectbox("Select document", options=list(doc_options.keys()), key="chunk_doc_select")
            
            if selected:
                doc_id = doc_options[selected]
                chunks = vector_store.get_document_chunks(doc_id)
                
                if chunks:
                    st.markdown(f"Found **{len(chunks)}** chunks")
                    
                    # Chunk selector
                    chunk_idx = st.slider("Chunk", 0, len(chunks) - 1, 0)
                    chunk = chunks[chunk_idx]
                    
                    # Display chunk info
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Chunk ID", chunk.chunk_id[:20] + "...")
                    with col2:
                        st.metric("Chars", chunk.char_count)
                    with col3:
                        st.metric("Tokens", chunk.token_count)
                    
                    if chunk.page_number:
                        st.metric("Page", chunk.page_number)
                    if chunk.section:
                        st.metric("Section", chunk.section)
                    
                    # Show chunk text
                    st.text_area("Chunk Text", chunk.text, height=300)
                    
                    # Show all chunks summary
                    with st.expander("📊 All Chunks Summary"):
                        import pandas as pd
                        df = pd.DataFrame([{
                            "Index": c.chunk_index,
                            "Chars": c.char_count,
                            "Words": c.word_count,
                            "Page": c.page_number or "-",
                            "Section": c.section or "-",
                            "Hash": c.content_hash[:8],
                        } for c in chunks])
                        st.dataframe(df, use_container_width=True, hide_index=True)
                else:
                    st.info("No chunks found for this document. Index it first.")
        else:
            st.info("No documents available.")

with tab4:
    st.markdown("### Document Operations")
    
    if doc_manager:
        docs = doc_manager.list_documents()
        
        if docs:
            for doc in docs:
                with st.expander(f"📄 {doc['filename']} ({'✅ Indexed' if doc['indexed'] else '⏳ Pending'})"):
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.text(f"ID: {doc['document_id'][:12]}...")
                        st.text(f"Size: {doc['file_size'] / 1024:.1f} KB")
                        st.text(f"Chunks: {doc['chunk_count']}")
                    
                    with col2:
                        if not doc['indexed']:
                            if st.button("🔍 Index", key=f"index_{doc['document_id']}"):
                                with st.spinner("Indexing..."):
                                    try:
                                        # Load and chunk
                                        loaded = doc_manager.load_document_content(doc['document_id'])
                                        if loaded:
                                            from src.processing import create_chunker
                                            chunker = create_chunker()
                                            chunks = chunker.chunk_loaded_document(loaded)
                                            
                                            # Embed
                                            from src.embeddings import get_embedder
                                            embedder = get_embedder()
                                            texts = [c.text for c in chunks]
                                            result = embedder.encode(texts)
                                            
                                            # Store
                                            vector_store.add_chunks(chunks, result.embeddings)
                                            doc_manager.update_index_status(doc['document_id'], True, len(chunks))
                                            st.success(f"Indexed {len(chunks)} chunks!")
                                            st.rerun()
                                    except Exception as e:
                                        st.error(f"Indexing failed: {e}")
                        else:
                            if st.button("🔄 Re-index", key=f"reindex_{doc['document_id']}"):
                                with st.spinner("Re-indexing..."):
                                    try:
                                        vector_store.delete_document(doc['document_id'])
                                        loaded = doc_manager.load_document_content(doc['document_id'])
                                        if loaded:
                                            from src.processing import create_chunker
                                            chunker = create_chunker()
                                            chunks = chunker.chunk_loaded_document(loaded)
                                            
                                            from src.embeddings import get_embedder
                                            embedder = get_embedder()
                                            texts = [c.text for c in chunks]
                                            result = embedder.encode(texts)
                                            
                                            vector_store.add_chunks(chunks, result.embeddings)
                                            doc_manager.update_index_status(doc['document_id'], True, len(chunks))
                                            st.success(f"Re-indexed {len(chunks)} chunks!")
                                            st.rerun()
                                    except Exception as e:
                                        st.error(f"Re-indexing failed: {e}")
                    
                    with col3:
                        if st.button("🗑️ Delete", key=f"delete_{doc['document_id']}", type="secondary"):
                            if st.checkbox(f"Confirm delete {doc['filename']}", key=f"confirm_{doc['document_id']}"):
                                vector_store.delete_document(doc['document_id'])
                                doc_manager.remove_document(doc['document_id'], delete_file=True)
                                st.success("Document deleted")
                                st.rerun()
        else:
            st.info("No documents to manage.")