"""
Regex Extraction Model - Model 2
"""

import re
from typing import Dict, List, Optional
from ..core.data_models import InvoiceField


class RegexExtractor:
    """Regex-based field extraction"""
    
    def __init__(self):
        self.patterns = self._initialize_patterns()
    
    def _initialize_patterns(self) -> Dict[str, List[str]]:
        """Initialize regex patterns for different fields"""
        return {
            'invoice_number': [
                r'(?:invoice|bill|receipt)[\s\-_]*#?[\s\-_:]*([A-Z0-9\-/]+[A-Z0-9])',
                r'(?:INV|BILL|REC|INVOICE)[\s\-_]*([A-Z0-9\-/]+[A-Z0-9])',
                r'No[.\s:]+([A-Z0-9\-/]+[A-Z0-9])',
                r'Number[:\s]+([A-Z0-9\-/]+[A-Z0-9])',
                r'Invoice\s*#\s*([A-Z0-9\-/]+)',
                r'(INV-\d{4,})',
                r'(\b\d{4,}\/\d{2,}\b)'
            ],
            'date': [
                r'Date[:\s]+(\d{1,2}[-/]\d{1,2}[-/]\d{2,4})',
                r'Date[:\s]+(\d{2,4}[-/]\d{1,2}[-/]\d{1,2})',
                r'Date[:\s]+([A-Za-z]+\s+\d{1,2},?\s+\d{4})',
                r'Invoice Date[:\s]+([^,\n]+)',
                r'(\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4})',
                r'(\d{4}-\d{2}-\d{2})',
                r'\b(0[1-9]|1[0-2])/(0[1-9]|[12][0-9]|3[01])/\d{4}\b'
            ],
            'total_amount': [
                r'Total[:\s]+(?:Rs\.?|₹|INR|USD|€|£|\\$)?\s*([\d,]+\.?\d{0,2})',
                r'Grand Total[:\s]+(?:Rs\.?|₹|INR|USD|€|£|\\$)?\s*([\d,]+\.?\d{0,2})',
                r'Amount Due[:\s]+(?:Rs\.?|₹|INR|USD|€|£|\\$)?\s*([\d,]+\.?\d{0,2})',
                r'Balance Due[:\s]+(?:Rs\.?|₹|INR|USD|€|£|\\$)?\s*([\d,]+\.?\d{0,2})',
                r'TOTAL[:\s]+(?:Rs\.?|₹|INR|USD|€|£|\\$)?\s*([\d,]+\.?\d{0,2})'
            ],
            'gst_number': [
                r'(\b\d{2}[A-Z]{5}\d{4}[A-Z]{1}\d{1}[Z]{1}[A-Z\d]{1}\b)',
                r'GST[:\s]+([A-Z0-9]{15})',
                r'GSTIN[:\s]+([A-Z0-9]{15})',
                r'GST No[.\s:]+([A-Z0-9]{15})'
            ],
            'currency': [
                r'(Rs\.?|₹|INR)',
                r'(USD|\$)',
                r'(€|EUR)',
                r'(£|GBP)'
            ],
            'vendor_name': [
                r'From[:\s]+([A-Za-z0-9\s&.,\-]+)',
                r'Seller[:\s]+([A-Za-z0-9\s&.,\-]+)',
                r'Vendor[:\s]+([A-Za-z0-9\s&.,\-]+)',
                r'Supplier[:\s]+([A-Za-z0-9\s&.,\-]+)',
                r'Company[:\s]+([A-Za-z0-9\s&.,\-]+)',
                r'^(?:M\/s\.?|M/s\.?)?\s*([A-Za-z0-9\s&.,\-]{3,})'
            ],
            'address': [
                r'Address[:\s]+([A-Za-z0-9\s,.\-\n]+?(?=\n[A-Z]|$))',
                r'Location[:\s]+([A-Za-z0-9\s,.\-]+)',
                r'([\d]+\s+[A-Za-z\s,]+(?:Street|St|Road|Rd|Avenue|Ave|Lane|Ln))'
            ],
            'tax_amount': [
                r'Tax[:\s]+(?:Rs\.?|₹|INR|USD|€|£|\\$)?\s*([\d,]+\.?\d{0,2})',
                r'GST[:\s]+(?:Rs\.?|₹|INR|USD|€|£|\\$)?\s*([\d,]+\.?\d{0,2})',
                r'Sales Tax[:\s]+(?:Rs\.?|₹|INR|USD|€|£|\\$)?\s*([\d,]+\.?\d{0,2})'
            ],
            'subtotal': [
                r'Subtotal[:\s]+(?:Rs\.?|₹|INR|USD|€|£|\\$)?\s*([\d,]+\.?\d{0,2})',
                r'Sub-total[:\s]+(?:Rs\.?|₹|INR|USD|€|£|\\$)?\s*([\d,]+\.?\d{0,2})',
                r'Total Before Tax[:\s]+(?:Rs\.?|₹|INR|USD|€|£|\\$)?\s*([\d,]+\.?\d{0,2})'
            ]
        }
    
    def extract(self, text: str) -> Dict[str, InvoiceField]:
        """Extract fields using regex patterns"""
        entities = {}
        
        for field, patterns in self.patterns.items():
            best_match = None
            best_confidence = 0.0
            
            for pattern in patterns:
                matches = re.finditer(pattern, text, re.IGNORECASE | re.MULTILINE)
                for match in matches:
                    try:
                        # Check if there's at least one capture group
                        if match.groups():
                            # Get the first capture group
                            captured_value = match.group(1)
                            if captured_value:
                                value = captured_value.strip()
                                confidence = self._calculate_regex_confidence(field, value)
                                
                                if confidence > best_confidence:
                                    best_match = value
                                    best_confidence = confidence
                    except (IndexError, AttributeError):
                        # Skip patterns without proper capture groups
                        continue
            
            if best_match and best_confidence > 0.3:
                entities[field] = InvoiceField(
                    name=field,
                    value=best_match,
                    confidence=best_confidence,
                    source='regex',
                    raw_text=best_match
                )
        
        return entities
    
    def _calculate_regex_confidence(self, field: str, value: str) -> float:
        """Calculate confidence for regex matches"""
        base_confidence = 0.7
        
        if field == 'invoice_number':
            if re.match(r'^[A-Z0-9\-/]+$', value):
                base_confidence += 0.2
            if len(value) >= 5:
                base_confidence += 0.1
        
        elif field == 'date':
            date_patterns = [
                r'\d{4}-\d{2}-\d{2}',
                r'\d{2}/\d{2}/\d{4}',
                r'\d{2}-\d{2}-\d{4}'
            ]
            if any(re.match(p, value) for p in date_patterns):
                base_confidence += 0.2
        
        elif field == 'total_amount':
            clean_value = re.sub(r'[^\d.-]', '', value.replace(',', ''))
            try:
                amount = float(clean_value)
                if amount > 0:
                    base_confidence += 0.2
            except:
                base_confidence -= 0.3
        
        elif field == 'gst_number':
            if re.match(r'^\d{2}[A-Z]{5}\d{4}[A-Z]{1}\d{1}[Z]{1}[A-Z\d]{1}$', value):
                base_confidence += 0.3
        
        elif field == 'currency':
            # Currency patterns are straightforward
            base_confidence += 0.1
        
        return min(max(base_confidence, 0.1), 0.95)