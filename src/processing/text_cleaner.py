"""
Text Cleaning Module for SupplyChain Copilot.
Normalizes and cleans extracted document text.
"""
import re
import logging
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from collections import Counter

from ..config import get_settings
from ..utils.logging_config import LoggerMixin


@dataclass
class CleaningResult:
    """Result of text cleaning operation."""
    original_text: str
    cleaned_text: str
    removed_chars: int
    operations_applied: List[str]
    stats: Dict[str, Any]


class TextCleaner(LoggerMixin):
    """
    Cleans and normalizes extracted document text.
    
    Features:
    - Whitespace normalization
    - Header/footer detection and removal
    - Page number removal
    - Encoding artifact fixes
    - Extra newline removal
    - Unicode normalization
    """
    
    def __init__(self):
        """Initialize text cleaner with configuration."""
        settings = get_settings()
        self.config = settings.processing.cleaning
        self.logger.info("TextCleaner initialized")
    
    def clean(self, text: str, page_texts: Optional[List[str]] = None) -> CleaningResult:
        """
        Clean a single text or document.
        
        Args:
            text: Text to clean
            page_texts: Optional list of page texts for header/footer detection
            
        Returns:
            CleaningResult with cleaned text and statistics
        """
        if not text or not text.strip():
            return CleaningResult(
                original_text=text,
                cleaned_text="",
                removed_chars=0,
                operations_applied=[],
                stats={"original_length": 0, "cleaned_length": 0}
            )
        
        original = text
        operations = []
        current_text = text
        
        # 1. Fix encoding artifacts
        if self.config.fix_encoding:
            current_text = self._fix_encoding(current_text)
            operations.append("fix_encoding")
        
        # 2. Normalize unicode
        current_text = self._normalize_unicode(current_text)
        operations.append("normalize_unicode")
        
        # 3. Remove headers/footers if page texts provided
        if page_texts and self.config.remove_headers_footers:
            current_text = self._remove_headers_footers(current_text, page_texts)
            operations.append("remove_headers_footers")
        
        # 4. Remove page numbers
        if self.config.remove_page_numbers:
            current_text = self._remove_page_numbers(current_text)
            operations.append("remove_page_numbers")
        
        # 5. Normalize whitespace
        if self.config.normalize_whitespace:
            current_text = self._normalize_whitespace(current_text)
            operations.append("normalize_whitespace")
        
        # 6. Remove extra newlines
        if self.config.remove_extra_newlines:
            current_text = self._remove_extra_newlines(current_text)
            operations.append("remove_extra_newlines")
        
        removed = len(original) - len(current_text)
        
        result = CleaningResult(
            original_text=original,
            cleaned_text=current_text,
            removed_chars=removed,
            operations_applied=operations,
            stats={
                "original_length": len(original),
                "cleaned_length": len(current_text),
                "reduction_percent": round(removed / len(original) * 100, 2) if original else 0,
            }
        )
        
        self.logger.debug(f"Cleaned text: {len(original)} -> {len(current_text)} chars "
                         f"({result.stats['reduction_percent']}% reduction)")
        
        return result
    
    def clean_pages(self, page_texts: List[str]) -> List[CleaningResult]:
        """
        Clean multiple pages with cross-page header/footer detection.
        
        Args:
            page_texts: List of page texts
            
        Returns:
            List of CleaningResult for each page
        """
        results = []
        for i, page_text in enumerate(page_texts):
            result = self.clean(page_text, page_texts)
            results.append(result)
        return results
    
    def _fix_encoding(self, text: str) -> str:
        """Fix common encoding artifacts."""
        # Replace common mojibake patterns
        replacements = {
            # Smart quotes
            '\u2018': "'", '\u2019': "'",  # ' '
            '\u201c': '"', '\u201d': '"',  # " "
            # Dashes
            '\u2013': '-', '\u2014': '-',  # – —
            # Ellipsis
            '\u2026': '...',
            # Bullets
            '\u2022': '-', '\u25cf': '-',  # • ●
            # Arrows
            '\u2192': '->', '\u2190': '<-',
            # Copyright/trademark
            '\u00a9': '(c)', '\u00ae': '(r)', '\u2122': '(tm)',
            # Fractions
            '\u00bc': '1/4', '\u00bd': '1/2', '\u00be': '3/4',
            # Degree
            '\u00b0': ' deg ',
            # Plus/minus
            '\u00b1': '+/-',
            # Section/Pilcrow
            '\u00a7': 'Sec. ', '\u00b6': 'Para. ',
            # Non-breaking space
            '\u00a0': ' ',
            # Zero-width space
            '\u200b': '',
            # Soft hyphen
            '\u00ad': '',
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        # Remove control characters except newlines and tabs
        text = ''.join(ch for ch in text if ch == '\n' or ch == '\t' or ch >= ' ')
        
        return text
    
    def _normalize_unicode(self, text: str) -> str:
        """Normalize unicode to NFC form."""
        import unicodedata
        return unicodedata.normalize('NFC', text)
    
    def _normalize_whitespace(self, text: str) -> str:
        """Normalize whitespace characters."""
        # Replace tabs with spaces
        text = text.replace('\t', ' ')
        # Replace multiple spaces with single space (but preserve newlines)
        lines = text.split('\n')
        normalized_lines = []
        for line in lines:
            # Collapse multiple spaces
            line = re.sub(r' {2,}', ' ', line)
            normalized_lines.append(line)
        text = '\n'.join(normalized_lines)
        # Trim trailing spaces from each line
        text = '\n'.join(line.rstrip() for line in text.split('\n'))
        return text
    
    def _remove_extra_newlines(self, text: str) -> str:
        """Remove excessive consecutive newlines (keep max 2)."""
        # Replace 3+ newlines with 2
        text = re.sub(r'\n{3,}', '\n\n', text)
        # Trim leading/trailing newlines
        text = text.strip('\n')
        return text
    
    def _remove_page_numbers(self, text: str) -> str:
        """Remove standalone page numbers."""
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            stripped = line.strip()
            # Skip lines that are just page numbers (possibly with dots/dashes)
            if re.match(r'^[\.\-\s]*\d+[\.\-\s]*$', stripped):
                # Check if it's a reasonable page number (1-9999)
                num_match = re.search(r'\d+', stripped)
                if num_match:
                    num = int(num_match.group())
                    if 1 <= num <= 9999:
                        continue  # Skip this line
            cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)
    
    def _remove_headers_footers(self, text: str, page_texts: List[str]) -> str:
        """
        Detect and remove recurring headers/footers across pages.
        
        Uses frequency analysis to find lines that appear on many pages
        in similar positions (top/bottom).
        """
        if len(page_texts) < 3:
            # Need at least 3 pages for reliable detection
            return text
        
        # Extract candidate lines from top and bottom of each page
        top_lines = []
        bottom_lines = []
        
        for page_text in page_texts:
            lines = [l.strip() for l in page_text.split('\n') if l.strip()]
            if lines:
                # Top 3 lines
                top_lines.extend(lines[:3])
                # Bottom 3 lines
                bottom_lines.extend(lines[-3:])
        
        # Find frequent lines (appear on > threshold of pages)
        threshold = self.config.header_footer_threshold
        min_pages = max(2, int(len(page_texts) * threshold))
        
        top_counter = Counter(top_lines)
        bottom_counter = Counter(bottom_lines)
        
        # Lines that appear frequently at top/bottom
        header_candidates = {line for line, count in top_counter.items() if count >= min_pages}
        footer_candidates = {line for line, count in bottom_counter.items() if count >= min_pages}
        
        # Remove these lines from the text
        lines = text.split('\n')
        cleaned_lines = []
        
        for line in lines:
            stripped = line.strip()
            if stripped in header_candidates or stripped in footer_candidates:
                # Additional check: is it really a header/footer (short, no period at end)?
                if len(stripped) < 100 and not stripped.endswith('.'):
                    continue
            cleaned_lines.append(line)
        
        return '\n'.join(cleaned_lines)


def clean_text(text: str, page_texts: Optional[List[str]] = None) -> CleaningResult:
    """Convenience function to clean text."""
    cleaner = TextCleaner()
    return cleaner.clean(text, page_texts)


def clean_pages(page_texts: List[str]) -> List[CleaningResult]:
    """Convenience function to clean multiple pages."""
    cleaner = TextCleaner()
    return cleaner.clean_pages(page_texts)