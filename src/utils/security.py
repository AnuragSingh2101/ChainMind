"""
Security and Reliability Module for SupplyChain Copilot.
Provides input validation, sanitization, rate limiting, and security utilities.
"""
import hashlib
import logging
import mimetypes
import os
import re
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple, BinaryIO

from ..config import get_settings
from ..utils.logging_config import LoggerMixin


@dataclass
class ValidationResult:
    """Result of file validation."""
    is_valid: bool
    filename: str
    mime_type: Optional[str]
    file_size: int
    errors: List[str]
    warnings: List[str]


@dataclass
class RateLimitInfo:
    """Rate limit information."""
    allowed: bool
    remaining: int
    reset_time: float
    limit: int
    window: int


class SecurityManager(LoggerMixin):
    """
    Manages security policies for the application.
    
    Features:
    - File validation (type, size, MIME)
    - Filename sanitization
    - Rate limiting
    - Path traversal prevention
    - Content security checks
    """
    
    def __init__(self):
        """Initialize security manager with configuration."""
        settings = get_settings()
        sec_cfg = settings.security
        
        self.max_file_size_mb = sec_cfg.max_file_size_mb
        self.max_file_size_bytes = self.max_file_size_mb * 1024 * 1024
        self.allowed_mime_types = set(sec_cfg.allowed_mime_types)
        self.max_query_length = sec_cfg.max_query_length
        self.rate_limit_requests = sec_cfg.rate_limit_requests
        self.rate_limit_window = sec_cfg.rate_limit_window_seconds
        self.sanitize_filenames = sec_cfg.sanitize_filenames
        self.block_executable_uploads = sec_cfg.block_executable_uploads
        
        # Rate limiting storage (in-memory, per session)
        self._request_log: Dict[str, List[float]] = defaultdict(list)
        
        # Dangerous file extensions
        self.dangerous_extensions = {
            '.exe', '.bat', '.cmd', '.com', '.scr', '.pif', '.vbs', '.js', '.jar',
            '.sh', '.py', '.pl', '.php', '.asp', '.aspx', '.jsp', '.cgi',
            '.dll', '.so', '.dylib', '.app', '.msi', '.ps1', '.psm1',
        }
        
        # Path traversal patterns
        self.path_traversal_patterns = [
            r'\.\./',
            r'\.\.\\',
            r'%2e%2e%2f',
            r'%2e%2e%5c',
            r'..%2f',
            r'..%5c',
        ]
        
        self.logger.info(
            f"SecurityManager initialized: max_size={self.max_file_size_mb}MB, "
            f"rate_limit={self.rate_limit_requests}/{self.rate_limit_window}s"
        )
    
    def validate_file(
        self,
        file_path: Path,
        filename: Optional[str] = None,
        content: Optional[bytes] = None,
    ) -> ValidationResult:
        """
        Validate an uploaded file.
        
        Args:
            file_path: Path to the file
            filename: Original filename (optional)
            content: File content bytes (optional, for MIME detection)
            
        Returns:
            ValidationResult with validation outcome
        """
        filename = filename or file_path.name
        errors = []
        warnings = []
        
        # Check file exists
        if not file_path.exists():
            errors.append("File does not exist")
            return ValidationResult(
                is_valid=False,
                filename=filename,
                mime_type=None,
                file_size=0,
                errors=errors,
                warnings=warnings,
            )
        
        # Check file size
        file_size = file_path.stat().st_size
        if file_size > self.max_file_size_bytes:
            errors.append(
                f"File size {file_size / (1024*1024):.1f}MB exceeds "
                f"limit of {self.max_file_size_mb}MB"
            )
        
        # Check empty file
        if file_size == 0:
            warnings.append("File is empty")
        
        # Validate filename
        filename_result = self._validate_filename(filename)
        errors.extend(filename_result[0])
        warnings.extend(filename_result[1])
        
        # Detect MIME type
        mime_type = self._detect_mime_type(file_path, content)
        
        # Validate MIME type
        if mime_type not in self.allowed_mime_types:
            errors.append(f"MIME type '{mime_type}' not allowed")
        
        # Check for executable content
        if self.block_executable_uploads:
            if self._is_executable(file_path, content):
                errors.append("File appears to be executable")
        
        # Check for path traversal in filename
        if self._has_path_traversal(filename):
            errors.append("Filename contains path traversal patterns")
        
        is_valid = len(errors) == 0
        
        return ValidationResult(
            is_valid=is_valid,
            filename=filename,
            mime_type=mime_type,
            file_size=file_size,
            errors=errors,
            warnings=warnings,
        )
    
    def _validate_filename(self, filename: str) -> Tuple[List[str], List[str]]:
        """Validate and sanitize filename."""
        errors = []
        warnings = []
        
        # Check length
        if len(filename) > 255:
            errors.append("Filename too long (max 255 characters)")
        
        # Check for dangerous characters
        dangerous_chars = ['<', '>', ':', '"', '|', '?', '*', '\0']
        for char in dangerous_chars:
            if char in filename:
                errors.append(f"Filename contains invalid character: {repr(char)}")
        
        # Check extension
        ext = Path(filename).suffix.lower()
        if ext in self.dangerous_extensions:
            errors.append(f"Dangerous file extension: {ext}")
        
        # Check for hidden files (Unix)
        if filename.startswith('.'):
            warnings.append("Filename starts with dot (hidden file)")
        
        return errors, warnings
    
    def _detect_mime_type(self, file_path: Path, content: Optional[bytes] = None) -> str:
        """Detect MIME type from file extension and content."""
        # First try by extension
        mime_type, _ = mimetypes.guess_type(str(file_path))
        
        if mime_type:
            return mime_type
        
        # Fallback: try to detect from content
        if content:
            return self._detect_mime_from_content(content)
        
        # Default
        return 'application/octet-stream'
    
    def _detect_mime_from_content(self, content: bytes) -> str:
        """Detect MIME type from file content (magic bytes)."""
        if len(content) < 4:
            return 'application/octet-stream'
        
        # PDF
        if content[:4] == b'%PDF':
            return 'application/pdf'
        
        # DOCX (ZIP-based)
        if content[:4] == b'PK\x03\x04':
            return 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
        
        # Text files
        try:
            content.decode('utf-8')
            return 'text/plain'
        except UnicodeDecodeError:
            pass
        
        return 'application/octet-stream'
    
    def _is_executable(self, file_path: Path, content: Optional[bytes] = None) -> bool:
        """Check if file is executable."""
        # Check extension
        if file_path.suffix.lower() in self.dangerous_extensions:
            return True
        
        # Check magic bytes for executables
        if content and len(content) >= 4:
            # PE (Windows executable)
            if content[:2] == b'MZ':
                return True
            # ELF (Linux executable)
            if content[:4] == b'\x7fELF':
                return True
            # Mach-O (macOS executable)
            if content[:4] in (b'\xfe\xed\xfa\xce', b'\xce\xfa\xed\xfe',
                               b'\xfe\xed\xfa\xcf', b'\xcf\xfa\xed\xfe'):
                return True
        
        return False
    
    def _has_path_traversal(self, filename: str) -> bool:
        """Check for path traversal patterns."""
        for pattern in self.path_traversal_patterns:
            if re.search(pattern, filename, re.IGNORECASE):
                return True
        return False
    
    def sanitize_filename(self, filename: str) -> str:
        """
        Sanitize filename for safe storage.
        
        Args:
            filename: Original filename
            
        Returns:
            Sanitized filename
        """
        if not self.sanitize_filenames:
            return filename
        
        # Remove path components
        filename = Path(filename).name
        
        # Remove dangerous characters
        filename = re.sub(r'[<>:"|?*\x00-\x1f]', '_', filename)
        
        # Remove path traversal
        filename = re.sub(r'\.\./', '', filename)
        filename = re.sub(r'\.\.\\', '', filename)
        
        # Limit length
        if len(filename) > 255:
            name, ext = os.path.splitext(filename)
            filename = name[:255-len(ext)] + ext
        
        # Ensure not empty
        if not filename or filename == '.':
            filename = 'unnamed_file'
        
        return filename
    
    def validate_query(self, query: str) -> Tuple[bool, List[str]]:
        """
        Validate a user query.
        
        Args:
            query: User query string
            
        Returns:
            Tuple of (is_valid, errors)
        """
        errors = []
        
        if not query or not query.strip():
            errors.append("Query cannot be empty")
            return False, errors
        
        if len(query) > self.max_query_length:
            errors.append(
                f"Query length {len(query)} exceeds maximum of {self.max_query_length}"
            )
        
        # Check for potential injection patterns
        injection_patterns = [
            r'ignore\s+previous\s+instructions',
            r'system\s+prompt',
            r'you\s+are\s+an?\s+ai',
            r'pretend\s+to\s+be',
            r'roleplay\s+as',
            r'<\s*script\s*>',
            r'javascript\s*:',
            r'on\w+\s*=',
        ]
        
        query_lower = query.lower()
        for pattern in injection_patterns:
            if re.search(pattern, query_lower):
                errors.append(f"Potential injection detected: {pattern}")
        
        return len(errors) == 0, errors
    
    def check_rate_limit(self, identifier: str) -> RateLimitInfo:
        """
        Check rate limit for an identifier (IP, user ID, etc.).
        
        Args:
            identifier: Unique identifier for rate limiting
            
        Returns:
            RateLimitInfo with limit status
        """
        now = time.time()
        window_start = now - self.rate_limit_window
        
        # Clean old entries
        self._request_log[identifier] = [
            t for t in self._request_log[identifier] if t > window_start
        ]
        
        current_count = len(self._request_log[identifier])
        remaining = max(0, self.rate_limit_requests - current_count)
        allowed = current_count < self.rate_limit_requests
        
        if allowed:
            self._request_log[identifier].append(now)
        
        # Calculate reset time
        if self._request_log[identifier]:
            oldest = min(self._request_log[identifier])
            reset_time = oldest + self.rate_limit_window
        else:
            reset_time = now + self.rate_limit_window
        
        return RateLimitInfo(
            allowed=allowed,
            remaining=remaining,
            reset_time=reset_time,
            limit=self.rate_limit_requests,
            window=self.rate_limit_window,
        )
    
    def generate_content_hash(self, content: bytes) -> str:
        """Generate SHA256 hash of content."""
        return hashlib.sha256(content).hexdigest()
    
    def is_safe_path(self, path: Path, base_dir: Path) -> bool:
        """Check if path is within base directory (no traversal)."""
        try:
            path.resolve().relative_to(base_dir.resolve())
            return True
        except ValueError:
            return False


class InputSanitizer(LoggerMixin):
    """Sanitizes user inputs to prevent injection attacks."""
    
    # Patterns to detect and remove
    DANGEROUS_PATTERNS = [
        # Script tags
        (re.compile(r'<\s*script\s*>.*?<\s*/\s*script\s*>', re.IGNORECASE | re.DOTALL), ''),
        # Event handlers
        (re.compile(r'on\w+\s*=\s*["\'][^"\']*["\']', re.IGNORECASE), ''),
        # JavaScript URLs
        (re.compile(r'javascript\s*:', re.IGNORECASE), ''),
        # Data URLs
        (re.compile(r'data\s*:', re.IGNORECASE), ''),
        # VBScript
        (re.compile(r'vbscript\s*:', re.IGNORECASE), ''),
        # Expression
        (re.compile(r'expression\s*\(', re.IGNORECASE), ''),
        # Import
        (re.compile(r'@import', re.IGNORECASE), ''),
        # Behavior
        (re.compile(r'behavior\s*:', re.IGNORECASE), ''),
    ]
    
    def sanitize_text(self, text: str) -> str:
        """Sanitize text input."""
        if not text:
            return ""
        
        sanitized = text
        
        for pattern, replacement in self.DANGEROUS_PATTERNS:
            sanitized = pattern.sub(replacement, sanitized)
        
        # Remove null bytes
        sanitized = sanitized.replace('\x00', '')
        
        # Limit length
        if len(sanitized) > 10000:
            sanitized = sanitized[:10000] + "... [truncated]"
        
        return sanitized
    
    def sanitize_filename(self, filename: str) -> str:
        """Sanitize filename (stricter than SecurityManager)."""
        # Remove path
        filename = Path(filename).name
        
        # Only allow alphanumeric, dots, dashes, underscores
        filename = re.sub(r'[^a-zA-Z0-9._-]', '_', filename)
        
        # Prevent hidden files
        if filename.startswith('.'):
            filename = '_' + filename[1:]
        
        # Limit length
        if len(filename) > 255:
            name, ext = os.path.splitext(filename)
            filename = name[:255-len(ext)] + ext
        
        return filename or 'unnamed_file'
    
    def sanitize_query(self, query: str) -> str:
        """Sanitize search query."""
        # Remove potential injection patterns
        query = self.sanitize_text(query)
        
        # Remove excessive whitespace
        query = re.sub(r'\s+', ' ', query).strip()
        
        # Limit length
        if len(query) > 1000:
            query = query[:1000]
        
        return query


class ReliabilityManager(LoggerMixin):
    """Manages reliability features like retries, circuit breakers, health checks."""
    
    def __init__(self):
        """Initialize reliability manager."""
        self.circuit_breakers: Dict[str, Dict] = {}
        self.logger.info("ReliabilityManager initialized")
    
    def circuit_breaker(
        self,
        name: str,
        failure_threshold: int = 5,
        recovery_timeout: float = 60.0,
    ):
        """
        Circuit breaker decorator.
        
        Args:
            name: Circuit breaker name
            failure_threshold: Number of failures before opening
            recovery_timeout: Seconds before attempting recovery
        """
        def decorator(func):
            def wrapper(*args, **kwargs):
                # Initialize circuit breaker state
                if name not in self.circuit_breakers:
                    self.circuit_breakers[name] = {
                        'failures': 0,
                        'last_failure': 0,
                        'state': 'closed',  # closed, open, half-open
                    }
                
                cb = self.circuit_breakers[name]
                
                # Check if circuit is open
                if cb['state'] == 'open':
                    if time.time() - cb['last_failure'] > recovery_timeout:
                        cb['state'] = 'half-open'
                        self.logger.info(f"Circuit breaker {name} entering half-open state")
                    else:
                        raise Exception(f"Circuit breaker {name} is open")
                
                try:
                    result = func(*args, **kwargs)
                    
                    # Success - reset failures
                    if cb['state'] == 'half-open':
                        cb['state'] = 'closed'
                        cb['failures'] = 0
                        self.logger.info(f"Circuit breaker {name} closed")
                    else:
                        cb['failures'] = 0
                    
                    return result
                    
                except Exception as e:
                    cb['failures'] += 1
                    cb['last_failure'] = time.time()
                    
                    if cb['failures'] >= failure_threshold:
                        cb['state'] = 'open'
                        self.logger.warning(f"Circuit breaker {name} opened after {cb['failures']} failures")
                    
                    raise
                    
            return wrapper
        return decorator
    
    def retry_with_backoff(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        exponential_base: float = 2.0,
    ):
        """
        Retry decorator with exponential backoff.
        
        Args:
            max_retries: Maximum number of retries
            base_delay: Initial delay in seconds
            max_delay: Maximum delay in seconds
            exponential_base: Base for exponential backoff
        """
        def decorator(func):
            def wrapper(*args, **kwargs):
                last_exception = None
                
                for attempt in range(max_retries + 1):
                    try:
                        return func(*args, **kwargs)
                    except Exception as e:
                        last_exception = e
                        
                        if attempt < max_retries:
                            delay = min(
                                base_delay * (exponential_base ** attempt),
                                max_delay,
                            )
                            self.logger.warning(
                                f"Retry {attempt + 1}/{max_retries} for {func.__name__} "
                                f"after {delay:.1f}s: {e}"
                            )
                            time.sleep(delay)
                        else:
                            self.logger.error(
                                f"All retries exhausted for {func.__name__}: {e}"
                            )
                
                raise last_exception
                
            return wrapper
        return decorator
    
    def health_check(self, components: Dict[str, callable]) -> Dict[str, bool]:
        """
        Run health checks on multiple components.
        
        Args:
            components: Dict of component_name -> health_check_function
            
        Returns:
            Dict of component_name -> health_status
        """
        results = {}
        
        for name, check_fn in components.items():
            try:
                result = check_fn()
                results[name] = bool(result)
            except Exception as e:
                self.logger.error(f"Health check failed for {name}: {e}")
                results[name] = False
        
        return results


# Global instances
_security_manager: Optional[SecurityManager] = None
_input_sanitizer: Optional[InputSanitizer] = None
_reliability_manager: Optional[ReliabilityManager] = None


def get_security_manager() -> SecurityManager:
    """Get global security manager instance."""
    global _security_manager
    if _security_manager is None:
        _security_manager = SecurityManager()
    return _security_manager


def get_input_sanitizer() -> InputSanitizer:
    """Get global input sanitizer instance."""
    global _input_sanitizer
    if _input_sanitizer is None:
        _input_sanitizer = InputSanitizer()
    return _input_sanitizer


def get_reliability_manager() -> ReliabilityManager:
    """Get global reliability manager instance."""
    global _reliability_manager
    if _reliability_manager is None:
        _reliability_manager = ReliabilityManager()
    return _reliability_manager


def validate_file_upload(
    file_path: Path,
    filename: Optional[str] = None,
    content: Optional[bytes] = None,
) -> ValidationResult:
    """Convenience function to validate file upload."""
    return get_security_manager().validate_file(file_path, filename, content)


def sanitize_input(text: str) -> str:
    """Convenience function to sanitize text input."""
    return get_input_sanitizer().sanitize_text(text)


def sanitize_query(query: str) -> str:
    """Convenience function to sanitize search query."""
    return get_input_sanitizer().sanitize_query(query)


def validate_query(query: str) -> Tuple[bool, List[str]]:
    """Convenience function to validate query."""
    return get_security_manager().validate_query(query)


def check_rate_limit(identifier: str) -> RateLimitInfo:
    """Convenience function to check rate limit."""
    return get_security_manager().check_rate_limit(identifier)