"""
Confidence Scoring Model - Model 3
"""

import re
from typing import Dict


class ConfidenceScorer:
    """Confidence scoring for extracted fields"""
    
    def __init__(self):
        # Base confidences by source
        self.base_confidences = {
            'regex': 0.75,
            'manual': 0.95,
            'ocr': 0.60,
            'layout': 0.70,
            'default': 0.50
        }
        
        # Field-specific validation rules
        self.validation_rules = {
            'invoice_number': {
                'min_length': 3,
                'pattern': r'^[A-Z0-9\-/]+$',
                'pattern_boost': 1.2
            },
            'date': {
                'patterns': [
                    r'\d{4}-\d{2}-\d{2}',
                    r'\d{2}/\d{2}/\d{4}',
                    r'\d{2}-\d{2}-\d{4}',
                    r'\d{1,2}\s+(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\s+\d{4}'
                ],
                'pattern_boost': 1.2
            },
            'total_amount': {
                'min_value': 0.01,
                'pattern': r'^\d+([.,]\d{1,2})?$',
                'pattern_boost': 1.1
            },
            'vendor_name': {
                'min_length': 2,
                'max_length': 100,
                'length_boost': 1.1
            },
            'gst_number': {
                'pattern': r'^\d{2}[A-Z]{5}\d{4}[A-Z]{1}\d{1}[Z]{1}[A-Z\d]{1}$',
                'pattern_boost': 1.3
            },
            'currency': {
                'valid_values': ['Rs.', '₹', 'INR', 'USD', '$', '€', 'EUR', '£', 'GBP'],
                'exact_match_boost': 1.1
            }
        }
    
    def calculate(self, field: str, value: str, source: str) -> float:
        """Calculate confidence score for a field"""
        # Get base confidence
        confidence = self.base_confidences.get(source, 0.65)
        
        # Validate value
        if not value or not str(value).strip():
            return confidence * 0.5
        
        value_str = str(value).strip()
        
        # Apply field-specific validation
        if field in self.validation_rules:
            confidence = self._apply_validation_rules(field, value_str, confidence)
        
        # Apply general validation
        confidence = self._apply_general_validation(value_str, confidence)
        
        # Ensure confidence is within bounds
        return min(max(confidence, 0.1), 0.98)
    
    def _apply_validation_rules(self, field: str, value: str, confidence: float) -> float:
        """Apply field-specific validation rules"""
        rules = self.validation_rules[field]
        
        if 'min_length' in rules and len(value) < rules['min_length']:
            confidence *= 0.8
        
        if 'max_length' in rules and len(value) > rules['max_length']:
            confidence *= 0.9
        
        if 'pattern' in rules:
            if re.match(rules['pattern'], value):
                confidence *= rules.get('pattern_boost', 1.0)
            else:
                confidence *= 0.8
        
        if 'patterns' in rules:
            matches_pattern = False
            for pattern in rules['patterns']:
                if re.match(pattern, value):
                    matches_pattern = True
                    break
            
            if matches_pattern:
                confidence *= rules.get('pattern_boost', 1.0)
            else:
                confidence *= 0.8
        
        if 'valid_values' in rules and value in rules['valid_values']:
            confidence *= rules.get('exact_match_boost', 1.0)
        
        if 'min_value' in rules:
            try:
                clean_value = re.sub(r'[^\d.-]', '', value.replace(',', ''))
                numeric_value = float(clean_value)
                if numeric_value > rules['min_value']:
                    confidence *= rules.get('min_value_boost', 1.0)
                else:
                    confidence *= 0.7
            except:
                confidence *= 0.7
        
        return confidence
    
    def _apply_general_validation(self, value: str, confidence: float) -> float:
        """Apply general validation rules"""
        # Length-based confidence
        length = len(value)
        if length > 100:  # Too long
            confidence *= 0.8
        elif length > 50:  # Reasonably long
            confidence *= 1.05
        elif length > 10:  # Good length
            confidence *= 1.1
        
        # Check for suspicious patterns
        suspicious_patterns = [
            r'^[0-9]+$',  # All numbers
            r'^[a-zA-Z]+$',  # All letters
            r'^\W+$',  # All special characters
        ]
        
        for pattern in suspicious_patterns:
            if re.match(pattern, value):
                confidence *= 0.7
                break
        
        # Check for mixed content (good sign)
        has_letters = bool(re.search(r'[a-zA-Z]', value))
        has_digits = bool(re.search(r'\d', value))
        
        if has_letters and has_digits:
            confidence *= 1.05
        
        return confidence
    
    def calculate_overall_confidence(self, fields: Dict[str, float], 
                                   weights: Dict[str, float] = None) -> float:
        """Calculate overall confidence from multiple fields"""
        if not fields:
            return 0.0
        
        default_weights = {
            'invoice_number': 0.25,
            'vendor_name': 0.20,
            'date': 0.20,
            'total_amount': 0.25,
            'tax_amount': 0.05,
            'subtotal': 0.05
        }
        
        if weights is None:
            weights = default_weights
        
        weighted_sum = 0.0
        total_weight = 0.0
        
        for field, confidence in fields.items():
            weight = weights.get(field, 0.1)
            weighted_sum += confidence * weight
            total_weight += weight
        
        return weighted_sum / total_weight if total_weight > 0 else 0.0