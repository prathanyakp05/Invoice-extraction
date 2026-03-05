"""
Data Models for Invoice Extraction
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, List, Any, Union
from datetime import datetime
import re
from statistics import mean


@dataclass
class InvoiceField:
    """Data class for individual invoice fields with confidence"""
    name: str
    value: str
    confidence: float
    source: str  # 'ocr', 'regex', 'layout', 'manual'
    coordinates: Optional[List[float]] = None
    raw_text: Optional[str] = None
    validation_status: str = "unverified"
    
    def to_dict(self):
        return {
            'name': self.name,
            'value': self.value,
            'confidence': round(self.confidence, 3),
            'source': self.source,
            'validation_status': self.validation_status
        }


@dataclass
class InvoiceItem:
    """Data class for invoice line items"""
    description: str
    quantity: float
    unit_price: float
    total_price: float
    confidence: float = 0.0
    line_number: Optional[int] = None
    
    def to_dict(self):
        return {
            'description': self.description,
            'quantity': self.quantity,
            'unit_price': self.unit_price,
            'total_price': self.total_price,
            'confidence': self.confidence
        }


@dataclass
class InvoiceData:
    """Complete invoice data structure"""
    # Core fields
    invoice_number: InvoiceField
    vendor_name: InvoiceField
    date: InvoiceField
    total_amount: InvoiceField
    
    # Optional fields
    tax_amount: Optional[InvoiceField] = None
    subtotal: Optional[InvoiceField] = None
    currency: Optional[InvoiceField] = None
    items: List[InvoiceItem] = field(default_factory=list)
    address: Optional[InvoiceField] = None
    gst_number: Optional[InvoiceField] = None
    payment_terms: Optional[InvoiceField] = None
    po_number: Optional[InvoiceField] = None
    
    # Metadata
    invoice_type: str = "unknown"
    overall_confidence: float = 0.0
    processing_time: float = 0.0
    ocr_quality: float = 0.0
    extraction_method: str = "auto"
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}
    
    def to_dict(self) -> Dict:
        """Convert to dictionary for database storage"""
        result = {
            'invoice_number': self.invoice_number.value,
            'vendor_name': self.vendor_name.value,
            'date': self.date.value,
            'total_amount': self._parse_amount(self.total_amount.value),
            'invoice_type': self.invoice_type,
            'overall_confidence': round(self.overall_confidence, 3),
            'processing_time': round(self.processing_time, 3),
            'ocr_quality': round(self.ocr_quality, 3),
            'extraction_method': self.extraction_method,
            'metadata': self.metadata,
            'confidence_scores': {
                'invoice_number': round(self.invoice_number.confidence, 3),
                'vendor_name': round(self.vendor_name.confidence, 3),
                'date': round(self.date.confidence, 3),
                'total_amount': round(self.total_amount.confidence, 3),
            },
            'items': [item.to_dict() for item in self.items]
        }
        
        # Add optional fields
        optional_fields = ['tax_amount', 'subtotal', 'currency', 'address', 
                          'gst_number', 'payment_terms', 'po_number']
        
        for field_name in optional_fields:
            field_obj = getattr(self, field_name)
            if field_obj and field_obj.value and field_obj.value.strip():
                result[field_name] = field_obj.value
                result['confidence_scores'][field_name] = round(field_obj.confidence, 3)
        
        # Calculate derived totals
        if self.items:
            result['calculated_subtotal'] = sum(item.total_price for item in self.items)
            result['item_count'] = len(self.items)
        
        return result
    
    def _parse_amount(self, amount_str: str) -> float:
        """Parse amount string to float"""
        try:
            if not amount_str:
                return 0.0
            cleaned = re.sub(r'[^\d.-]', '', amount_str.replace(',', ''))
            return float(cleaned) if cleaned else 0.0
        except:
            return 0.0
    
    def validate(self) -> Dict[str, Any]:
        """Validate invoice data consistency"""
        issues = []
        warnings = []
        
        # Check amount consistency
        try:
            total = self._parse_amount(self.total_amount.value)
            if self.items:
                calculated = sum(item.total_price for item in self.items)
                if abs(total - calculated) > 0.01 and total > 0:
                    warnings.append(f"Total amount ({total}) doesn't match items sum ({calculated})")
        except:
            pass
        
        # Check date format
        date_str = self.date.value
        if date_str:
            date_patterns = [
                r'\d{4}-\d{2}-\d{2}',
                r'\d{2}/\d{2}/\d{4}',
                r'\d{2}-\d{2}-\d{4}'
            ]
            if not any(re.match(pattern, date_str) for pattern in date_patterns):
                warnings.append(f"Date format may be incorrect: {date_str}")
        
        # Check confidence levels
        low_conf_fields = []
        for field_name in ['invoice_number', 'vendor_name', 'date', 'total_amount']:
            field_obj = getattr(self, field_name)
            if field_obj.confidence < 0.5:
                low_conf_fields.append(f"{field_name}: {field_obj.confidence:.1%}")
        
        if low_conf_fields:
            warnings.append(f"Low confidence fields: {', '.join(low_conf_fields)}")
        
        return {
            'is_valid': len(issues) == 0,
            'issues': issues,
            'warnings': warnings,
            'field_count': len([f for f in [self.invoice_number, self.vendor_name, 
                                           self.date, self.total_amount] if f.value]),
            'avg_confidence': mean([self.invoice_number.confidence, 
                                   self.vendor_name.confidence,
                                   self.date.confidence,
                                   self.total_amount.confidence])
        }