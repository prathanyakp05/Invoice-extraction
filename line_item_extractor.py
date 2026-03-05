"""
Line Item Extraction Model - Model 4
"""

import re
from typing import List, Optional
from ..core.data_models import InvoiceItem


class LineItemExtractor:
    """Extract line items from invoice text"""
    
    def __init__(self):
        self.patterns = self._initialize_patterns()
        self.header_keywords = ['invoice', 'bill', 'total', 'subtotal', 'tax', 'date', 'amount']
    
    def _initialize_patterns(self) -> List[str]:
        """Initialize regex patterns for line items"""
        return [
            # Pattern: Quantity Description UnitPrice TotalPrice
            r'(\d+\.?\d*)\s+([A-Za-z0-9\s\.\-]+?)\s+(\d+\.?\d{2})\s+(\d+\.?\d{2})',
            
            # Pattern: Description Quantity @ UnitPrice TotalPrice
            r'([A-Za-z0-9\s\.\-]+?)\s+(\d+\.?\d*)\s+@\s+(\d+\.?\d{2})\s+(\d+\.?\d{2})',
            
            # Pattern: Description TotalPrice (simple)
            r'([A-Za-z0-9\s\.\-]{3,})\s+₹?\s*(\d+\.?\d{2})',
            
            # Pattern: ItemNumber. Description Quantity Price Total
            r'\d+\.\s+([A-Za-z0-9\s\.\-]+?)\s+(\d+)\s+(\d+\.?\d{2})\s+(\d+\.?\d{2})',
            
            # Pattern: Tabular format
            r'([A-Za-z0-9\s\.\-]{3,})\s+(\d+)\s+(\d+\.?\d{2})\s+(\d+\.?\d{2})'
        ]
    
    def extract(self, text: str) -> List[InvoiceItem]:
        """Extract line items from invoice text"""
        items = []
        lines = text.split('\n')
        
        line_num = 0
        for line in lines:
            line_num += 1
            line_clean = line.strip()
            
            if not self._is_valid_line_item(line_clean):
                continue
            
            item = self._extract_from_line(line_clean, line_num)
            if item and item.confidence >= 0.3 and len(item.description) >= 2:
                items.append(item)
        
        return items
    
    def _is_valid_line_item(self, line: str) -> bool:
        """Check if line could be a valid item"""
        if not line or len(line) < 5:
            return False
        
        # Skip header lines
        line_lower = line.lower()
        if any(keyword in line_lower for keyword in self.header_keywords):
            return False
        
        # Check for numeric patterns
        if not any(char.isdigit() for char in line):
            return False
        
        return True
    
    def _extract_from_line(self, line: str, line_num: int) -> Optional[InvoiceItem]:
        """Extract item from a single line"""
        for pattern in self.patterns:
            matches = re.findall(pattern, line, re.IGNORECASE)
            if matches:
                for match in matches:
                    try:
                        if len(match) >= 4:
                            # Pattern 1: quantity, description, unit_price, total_price
                            quantity = float(match[0])
                            description = match[1].strip()
                            unit_price = float(match[2])
                            total_price = float(match[3])
                            confidence = 0.9
                        elif len(match) >= 2:
                            # Pattern 3: description, total_price
                            description = match[0].strip()
                            total_price = float(match[1])
                            quantity = 1.0
                            unit_price = total_price
                            confidence = 0.6
                        else:
                            continue
                        
                        # Validate extracted values
                        if total_price <= 0 or quantity <= 0:
                            continue
                        
                        # Check if unit_price calculation is reasonable
                        if len(match) < 4:
                            unit_price = total_price / quantity
                        
                        return InvoiceItem(
                            description=description,
                            quantity=quantity,
                            unit_price=unit_price,
                            total_price=total_price,
                            confidence=confidence,
                            line_number=line_num
                        )
                        
                    except (ValueError, ZeroDivisionError):
                        continue
        
        return None
    
    def validate_item(self, item: InvoiceItem) -> bool:
        """Validate extracted item"""
        if not item.description or len(item.description) < 2:
            return False
        
        if item.quantity <= 0 or item.unit_price <= 0 or item.total_price <= 0:
            return False
        
        # Check if total_price matches quantity * unit_price
        expected_total = item.quantity * item.unit_price
        if abs(item.total_price - expected_total) > 0.01:
            return False
        
        return True