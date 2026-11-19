"""
Document Manager - Orchestrates document loading, validation, and registry.
"""
import hashlib
import json
import logging
import mimetypes
import shutil
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Dict, Any, Union, Set

from ..config import get_settings
from ..utils.logging_config import LoggerMixin
from .pdf_loader import PDFLoader, LoadedDocument
from .docx_loader import DOCXLoader, LoadedDOCXDocument
from .txt_loader import TextLoader, LoadedTextDocument


# Type alias for any loaded document
LoadedDoc = Union[LoadedDocument, LoadedDOCXDocument, LoadedTextDocument]


@dataclass
class DocumentRecord:
    """Registry record for a processed document."""
    document_id: str
    filename: str
    file_path: str
    file_size: int
    mime_type: str
    content_hash: str
    loaded_at: str
    total_chars: int
    total_words: int
    total_pages: int = 0
    total_sections: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)
    indexed: bool = False
    chunk_count: int = 0
    error: Optional[str] = None


class DocumentManager(LoggerMixin):
    """
    Manages document ingestion pipeline.
    
    Features:
    - Automatic loader selection by file type
    - File validation (type, size, MIME)
    - Duplicate detection via content hashing
    - Document registry (JSON persistence)
    - Raw file storage management
    - Batch processing
    - Error handling and reporting
    """
    
    SUPPORTED_EXTENSIONS = {
        ".pdf": "application/pdf",
        ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        ".doc": "application/msword",
        ".txt": "text/plain",
        ".md": "text/markdown",
        ".markdown": "text/markdown",
        ".csv": "text/csv",
    }
    
    def __init__(
        self, 
        raw_data_dir: Optional[Union[str, Path]] = None,
        registry_path: Optional[Union[str, Path]] = None,
    ):
        """
        Initialize document manager.
        
        Args:
            raw_data_dir: Directory to store raw uploaded files
            registry_path: Path to document registry JSON file
        """
        settings = get_settings()
        
        self.raw_data_dir = Path(raw_data_dir) if raw_data_dir else Path(settings.ingestion.supported_extensions[0]).parent / "data" / "raw"
        self.raw_data_dir = Path("data/raw")
        self.registry_path = Path(registry_path) if registry_path else Path("data/processed/document_registry.json")
        
        # Ensure directories exist
        self.raw_data_dir.mkdir(parents=True, exist_ok=True)
        self.registry_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Initialize loaders
        self.pdf_loader = PDFLoader()
        self.docx_loader = DOCXLoader()
        self.txt_loader = TextLoader()
        
        # Load existing registry
        self.registry: Dict[str, DocumentRecord] = {}
        self._load_registry()
        
        # Track content hashes for deduplication
        self._content_hashes: Set[str] = set(r.content_hash for r in self.registry.values())
        
        self.logger.info(
            f"DocumentManager initialized - "
            f"raw_dir={self.raw_data_dir}, registry={self.registry_path}, "
            f"loaded {len(self.registry)} documents"
        )
    
    def _load_registry(self) -> None:
        """Load document registry from JSON file."""
        if self.registry_path.exists():
            try:
                with open(self.registry_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                for doc_id, record_data in data.items():
                    self.registry[doc_id] = DocumentRecord(**record_data)
                self.logger.info(f"Loaded registry with {len(self.registry)} documents")
            except Exception as e:
                self.logger.error(f"Failed to load registry: {e}")
                self.registry = {}
        else:
            self.registry = {}
    
    def _save_registry(self) -> None:
        """Save document registry to JSON file."""
        try:
            data = {doc_id: asdict(record) for doc_id, record in self.registry.items()}
            with open(self.registry_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            self.logger.debug(f"Saved registry with {len(self.registry)} documents")
        except Exception as e:
            self.logger.error(f"Failed to save registry: {e}")
    
    def validate_file(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Validate a file before processing.
        
        Returns:
            Dict with validation results: valid, mime_type, size, errors
        """
        file_path = Path(file_path)
        result = {
            "valid": True,
            "file_path": str(file_path),
            "filename": file_path.name,
            "size": 0,
            "mime_type": None,
            "extension": file_path.suffix.lower(),
            "errors": [],
            "warnings": [],
        }
        
        # Check existence
        if not file_path.exists():
            result["valid"] = False
            result["errors"].append("File does not exist")
            return result
        
        # Check size
        file_size = file_path.stat().st_size
        result["size"] = file_size
        
        settings = get_settings()
        max_size = settings.ingestion.max_file_size_mb * 1024 * 1024
        if file_size > max_size:
            result["valid"] = False
            result["errors"].append(
                f"File too large: {file_size / (1024*1024):.1f} MB > {settings.ingestion.max_file_size_mb} MB"
            )
        
        # Check extension
        ext = file_path.suffix.lower()
        if ext not in self.SUPPORTED_EXTENSIONS:
            result["valid"] = False
            result["errors"].append(f"Unsupported file type: {ext}")
        else:
            result["mime_type"] = self.SUPPORTED_EXTENSIONS[ext]
        
        # Verify MIME type if possible
        mime_type, _ = mimetypes.guess_type(str(file_path))
        if mime_type and mime_type != result["mime_type"]:
            result["warnings"].append(
                f"MIME type mismatch: extension suggests {result['mime_type']}, "
                f"but detected {mime_type}"
            )
        
        return result
    
    def _compute_content_hash(self, file_path: Path) -> str:
        """Compute SHA256 hash of file content."""
        hasher = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                hasher.update(chunk)
        return hasher.hexdigest()[:16]
    
    def is_duplicate(self, file_path: Union[str, Path]) -> Optional[DocumentRecord]:
        """
        Check if file is a duplicate of an already indexed document.
        
        Returns:
            Existing DocumentRecord if duplicate, None otherwise
        """
        file_path = Path(file_path)
        content_hash = self._compute_content_hash(file_path)
        
        if content_hash in self._content_hashes:
            for record in self.registry.values():
                if record.content_hash == content_hash:
                    self.logger.info(f"Duplicate detected: {file_path.name} == {record.filename}")
                    return record
        return None
    
    def load_document(self, file_path: Union[str, Path]) -> LoadedDoc:
        """
        Load a single document using appropriate loader.
        
        Args:
            file_path: Path to document file
            
        Returns:
            Loaded document object
            
        Raises:
            ValueError: If file type not supported
            RuntimeError: If loading fails
        """
        file_path = Path(file_path)
        ext = file_path.suffix.lower()
        
        if ext == ".pdf":
            return self.pdf_loader.load(file_path)
        elif ext in [".docx", ".doc"]:
            return self.docx_loader.load(file_path)
        elif ext in [".txt", ".md", ".markdown", ".csv"]:
            return self.txt_loader.load(file_path)
        else:
            raise ValueError(f"Unsupported file type: {ext}")
    
    def ingest_file(
        self, 
        file_path: Union[str, Path], 
        copy_to_raw: bool = True,
        skip_duplicates: bool = True,
    ) -> DocumentRecord:
        """
        Ingest a single file: validate, load, register.
        
        Args:
            file_path: Path to file to ingest
            copy_to_raw: Whether to copy file to raw data directory
            skip_duplicates: Whether to skip if duplicate exists
            
        Returns:
            DocumentRecord (existing if duplicate skipped)
        """
        file_path = Path(file_path)
        self.logger.info(f"Ingesting file: {file_path}")
        
        # Validate
        validation = self.validate_file(file_path)
        if not validation["valid"]:
            error_msg = "; ".join(validation["errors"])
            self.logger.error(f"Validation failed for {file_path}: {error_msg}")
            return DocumentRecord(
                document_id="",
                filename=file_path.name,
                file_path=str(file_path),
                file_size=validation["size"],
                mime_type=validation["mime_type"] or "",
                content_hash="",
                loaded_at=datetime.now().isoformat(),
                total_chars=0,
                total_words=0,
                error=error_msg,
            )
        
        # Check for duplicates
        if skip_duplicates:
            existing = self.is_duplicate(file_path)
            if existing:
                self.logger.info(f"Skipping duplicate: {file_path.name}")
                return existing
        
        # Copy to raw data directory if requested
        stored_path = file_path
        if copy_to_raw:
            stored_path = self.raw_data_dir / file_path.name
            # Handle name collisions
            counter = 1
            original_stem = stored_path.stem
            while stored_path.exists():
                stored_path = self.raw_data_dir / f"{original_stem}_{counter}{stored_path.suffix}"
                counter += 1
            shutil.copy2(file_path, stored_path)
            self.logger.debug(f"Copied to raw storage: {stored_path}")
        
        # Load document
        try:
            loaded_doc = self.load_document(stored_path)
        except Exception as e:
            self.logger.error(f"Failed to load {file_path}: {e}")
            return DocumentRecord(
                document_id="",
                filename=file_path.name,
                file_path=str(stored_path),
                file_size=validation["size"],
                mime_type=validation["mime_type"] or "",
                content_hash="",
                loaded_at=datetime.now().isoformat(),
                total_chars=0,
                total_words=0,
                error=str(e),
            )
        
        # Create registry record
        record = DocumentRecord(
            document_id=loaded_doc.document_id,
            filename=loaded_doc.filename,
            file_path=str(stored_path),
            file_size=loaded_doc.file_size,
            mime_type=loaded_doc.mime_type,
            content_hash=loaded_doc.content_hash,
            loaded_at=datetime.now().isoformat(),
            total_chars=loaded_doc.total_chars,
            total_words=loaded_doc.total_words,
            total_pages=getattr(loaded_doc, "total_pages", 0),
            total_sections=getattr(loaded_doc, "total_sections", 0),
            metadata=loaded_doc.metadata,
            indexed=False,
            chunk_count=0,
        )
        
        # Add to registry
        self.registry[record.document_id] = record
        self._content_hashes.add(record.content_hash)
        self._save_registry()
        
        self.logger.info(
            f"Ingested: {record.filename} (ID: {record.document_id}, "
            f"chars: {record.total_chars}, words: {record.total_words})"
        )
        
        return record
    
    def ingest_directory(
        self, 
        dir_path: Union[str, Path], 
        recursive: bool = True,
        copy_to_raw: bool = True,
        skip_duplicates: bool = True,
    ) -> List[DocumentRecord]:
        """
        Ingest all supported files from a directory.
        
        Args:
            dir_path: Directory path
            recursive: Whether to search subdirectories
            copy_to_raw: Whether to copy files to raw storage
            skip_duplicates: Whether to skip duplicates
            
        Returns:
            List of DocumentRecord objects
        """
        dir_path = Path(dir_path)
        if not dir_path.exists() or not dir_path.is_dir():
            raise ValueError(f"Directory not found: {dir_path}")
        
        pattern = "**/*" if recursive else "*"
        files = [
            f for f in dir_path.glob(pattern)
            if f.is_file() and f.suffix.lower() in self.SUPPORTED_EXTENSIONS
        ]
        
        self.logger.info(f"Found {len(files)} files to ingest in {dir_path}")
        
        records = []
        for file_path in files:
            record = self.ingest_file(file_path, copy_to_raw, skip_duplicates)
            records.append(record)
        
        return records
    
    def get_document(self, document_id: str) -> Optional[DocumentRecord]:
        """Get document record by ID."""
        return self.registry.get(document_id)
    
    def get_document_by_hash(self, content_hash: str) -> Optional[DocumentRecord]:
        """Get document record by content hash."""
        for record in self.registry.values():
            if record.content_hash == content_hash:
                return record
        return None
    
    def list_documents(
        self, 
        indexed_only: bool = False,
        limit: Optional[int] = None,
    ) -> List[DocumentRecord]:
        """List all documents in registry."""
        docs = list(self.registry.values())
        
        if indexed_only:
            docs = [d for d in docs if d.indexed]
        
        # Sort by loaded_at descending
        docs.sort(key=lambda d: d.loaded_at, reverse=True)
        
        if limit:
            docs = docs[:limit]
        
        return docs
    
    def remove_document(self, document_id: str, delete_file: bool = False) -> bool:
        """
        Remove document from registry.
        
        Args:
            document_id: Document ID to remove
            delete_file: Whether to delete the raw file
            
        Returns:
            True if removed, False if not found
        """
        if document_id not in self.registry:
            return False
        
        record = self.registry[document_id]
        
        if delete_file and Path(record.file_path).exists():
            try:
                Path(record.file_path).unlink()
                self.logger.info(f"Deleted raw file: {record.file_path}")
            except Exception as e:
                self.logger.error(f"Failed to delete file {record.file_path}: {e}")
        
        self._content_hashes.discard(record.content_hash)
        del self.registry[document_id]
        self._save_registry()
        
        self.logger.info(f"Removed document: {record.filename} ({document_id})")
        return True
    
    def update_index_status(self, document_id: str, indexed: bool, chunk_count: int = 0) -> bool:
        """Update document indexing status."""
        if document_id not in self.registry:
            return False
        
        self.registry[document_id].indexed = indexed
        self.registry[document_id].chunk_count = chunk_count
        self._save_registry()
        return True
    
    def get_stats(self) -> Dict[str, Any]:
        """Get registry statistics."""
        total = len(self.registry)
        indexed = sum(1 for d in self.registry.values() if d.indexed)
        total_chars = sum(d.total_chars for d in self.registry.values())
        total_words = sum(d.total_words for d in self.registry.values())
        total_size = sum(d.file_size for d in self.registry.values())
        
        by_type: Dict[str, int] = {}
        for doc in self.registry.values():
            ext = Path(doc.filename).suffix.lower()
            by_type[ext] = by_type.get(ext, 0) + 1
        
        return {
            "total_documents": total,
            "indexed_documents": indexed,
            "pending_documents": total - indexed,
            "total_chars": total_chars,
            "total_words": total_words,
            "total_size_mb": round(total_size / (1024*1024), 2),
            "by_type": by_type,
        }
    
    def export_registry(self, output_path: Union[str, Path]) -> None:
        """Export registry to JSON file."""
        output_path = Path(output_path)
        data = {doc_id: asdict(record) for doc_id, record in self.registry.items()}
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        self.logger.info(f"Exported registry to {output_path}")
    
    def load_document_content(self, document_id: str) -> Optional[LoadedDoc]:
        """Load full document content by ID (re-parse from file)."""
        record = self.registry.get(document_id)
        if not record:
            return None
        
        try:
            return self.load_document(record.file_path)
        except Exception as e:
            self.logger.error(f"Failed to reload document {document_id}: {e}")
            return None


# Convenience function
def create_document_manager(
    raw_data_dir: Optional[Union[str, Path]] = None,
    registry_path: Optional[Union[str, Path]] = None,
) -> DocumentManager:
    """Create a DocumentManager instance."""
    return DocumentManager(raw_data_dir=raw_data_dir, registry_path=registry_path)