"""
Base Invoice Extractor - Main orchestration class
"""

import os
import re
from datetime import datetime
from typing import Dict, List, Tuple, Optional, Any
from statistics import mean

from .data_models import InvoiceData, InvoiceField, InvoiceItem
from ..extraction.ocr_extractor import OCRExtractor
from ..extraction.regex_extractor import RegexExtractor
from ..extraction.line_item_extractor import LineItemExtractor
from ..analysis.classifier import InvoiceClassifier
from ..analysis.confidence_scorer import ConfidenceScorer
from ..utils.duplicate_detector import DuplicateDetector


class InvoiceExtractorModels:
    """
    Main class containing all models for invoice extraction
    5-Model System: OCR + Regex + Classification + Confidence + Duplicate Detection
    """
    
    def __init__(self, tesseract_path: str = None):
        # Initialize all model components
        self.ocr_extractor = OCRExtractor(tesseract_path)
        self.regex_extractor = RegexExtractor()
        self.line_item_extractor = LineItemExtractor()
        self.classifier = InvoiceClassifier()
        self.confidence_scorer = ConfidenceScorer()
        self.duplicate_detector = DuplicateDetector()
        
        print("🔄 Initializing Invoice Extraction Models...")
        print("✅ OCR Model: " + ("Available" if self.ocr_extractor.is_available else "Not Available"))
        print("✅ Regex Model: Initialized")
        print("✅ Line Item Model: Initialized")
        print("✅ Classification Model: " + ("Available" if self.classifier.is_available else "Not Available"))
        print("✅ Confidence Model: Initialized")
        print("✅ Duplicate Detection: Initialized")
        print("✅ All models initialized successfully!")
    
    def extract_invoice(self, file_path: str, user_id: str = "", 
                       manual_fields: Dict = None) -> InvoiceData:
        """Main extraction pipeline - 5-Model System"""
        start_time = datetime.now()
        
        print("=" * 60)
        print("🚀 STARTING INVOICE EXTRACTION")
        print("=" * 60)
        
        # Determine file type
        is_pdf = file_path.lower().endswith('.pdf')
        
        # ==================== MODEL 1: OCR EXTRACTION ====================
        print("1️⃣ Running OCR Extraction...")
        full_text, ocr_confidence = self.ocr_extractor.extract_text(file_path, is_pdf)
        
        if not full_text or len(full_text.strip()) < 20:
            raise ValueError(f"No meaningful text extracted from {file_path}")
        
        print(f"   Extracted {len(full_text)} characters (Confidence: {ocr_confidence:.1%})")
        
        # ==================== MODEL 2: REGEX EXTRACTION ====================
        print("\n2️⃣ Running Regex Extraction...")
        regex_entities = self.regex_extractor.extract(full_text)
        print(f"   Found {len(regex_entities)} entities")
        
        # Apply manual corrections
        if manual_fields:
            for field_name, field_value in manual_fields.items():
                if field_value:
                    regex_entities[field_name] = InvoiceField(
                        name=field_name,
                        value=str(field_value),
                        confidence=0.95,
                        source='manual',
                        validation_status='verified'
                    )
        
        # ==================== MODEL 3: CONFIDENCE SCORING ====================
        print("\n3️⃣ Calculating Confidence Scores...")
        for field_name, field_data in regex_entities.items():
            if isinstance(field_data, InvoiceField):
                final_confidence = self.confidence_scorer.calculate(
                    field_name, field_data.value, field_data.source
                )
                field_data.confidence = final_confidence
        
        # ==================== MODEL 4: LINE ITEM EXTRACTION ====================
        print("\n4️⃣ Extracting Line Items...")
        line_items = self.line_item_extractor.extract(full_text)
        print(f"   Found {len(line_items)} line items")
        
        # ==================== MODEL 5: CLASSIFICATION ====================
        print("\n5️⃣ Classifying Invoice Type...")
        vendor_name = regex_entities.get('vendor_name', InvoiceField('', '', 0.0, '')).value
        invoice_type, type_confidence = self.classifier.classify(full_text, vendor_name)
        print(f"   Invoice Type: {invoice_type} (Confidence: {type_confidence:.1%})")
        
        # ==================== CREATE FINAL DATA STRUCTURE ====================
        print("\n6️⃣ Creating Final Data Structure...")
        
        # Get required fields with defaults
        invoice_number = regex_entities.get('invoice_number', 
            InvoiceField('invoice_number', f'INV-{datetime.now().strftime("%Y%m%d")}', 0.3, 'default'))
        
        vendor_name_field = regex_entities.get('vendor_name', 
            InvoiceField('vendor_name', 'Unknown Vendor', 0.3, 'default'))
        
        date_field = regex_entities.get('date', 
            InvoiceField('date', datetime.now().strftime('%Y-%m-%d'), 0.3, 'default'))
        
        total_amount_field = regex_entities.get('total_amount', 
            InvoiceField('total_amount', '0.00', 0.3, 'default'))
        
        # Calculate overall confidence
        field_confidences = [
            invoice_number.confidence,
            vendor_name_field.confidence,
            date_field.confidence,
            total_amount_field.confidence
        ]
        
        avg_field_confidence = mean(field_confidences) if field_confidences else 0.5
        overall_confidence = (avg_field_confidence * 0.7 + ocr_confidence * 0.3)
        
        # Create metadata
        metadata = {
            'ocr_confidence': round(ocr_confidence, 3),
            'text_length': len(full_text),
            'extraction_time': round((datetime.now() - start_time).total_seconds(), 2),
            'models_used': ['ocr', 'regex', 'classification', 'confidence', 'duplicate_detection'],
            'user_id': user_id,
            'source_file': os.path.basename(file_path),
            'file_type': 'pdf' if is_pdf else 'image',
            'classification_confidence': round(type_confidence, 3)
        }
        
        # Create final invoice data
        invoice_data = InvoiceData(
            invoice_number=invoice_number,
            vendor_name=vendor_name_field,
            date=date_field,
            total_amount=total_amount_field,
            invoice_type=invoice_type,
            overall_confidence=round(overall_confidence, 3),
            processing_time=round((datetime.now() - start_time).total_seconds(), 2),
            ocr_quality=round(ocr_confidence, 3),
            items=line_items,
            metadata=metadata
        )
        
        # Add optional fields
        optional_fields = ['tax_amount', 'subtotal', 'currency', 'address', 
                          'gst_number', 'payment_terms', 'po_number']
        for field in optional_fields:
            if field in regex_entities:
                setattr(invoice_data, field, regex_entities[field])
        
        # Validate
        validation = invoice_data.validate()
        
        print("\n" + "=" * 60)
        print("✅ EXTRACTION COMPLETE!")
        print(f"📊 Overall Confidence: {overall_confidence:.1%}")
        print(f"⏱️ Processing Time: {invoice_data.processing_time:.1f}s")
        print(f"📄 Invoice Type: {invoice_type}")
        print(f"📦 Items Extracted: {len(line_items)}")
        print(f"🔍 Validation: {'✓ Valid' if validation['is_valid'] else '⚠ Needs Review'}")
        print("=" * 60)
        
        return invoice_data
    
    # ==================== DUPLICATE DETECTION ====================
    
    def check_duplicate_invoice(self, invoice_data: InvoiceData, 
                               existing_invoices: List[Dict]) -> Tuple[bool, float, str]:
        """Check for duplicate invoices"""
        return self.duplicate_detector.check_duplicate(invoice_data, existing_invoices)
    
    # ==================== MODEL MANAGEMENT ====================
    
    def save_models(self, path: str = "models/"):
        """Save trained models"""
        self.classifier.save(path)
        print("✅ Models saved successfully")
    
    def load_models(self, path: str = "models/"):
        """Load trained models"""
        self.classifier.load(path)
        print("✅ Models loaded successfully")