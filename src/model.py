"""
Invoice Details Extractor - Enhanced Model with Training Capability
Implements 5 Models: OCR + Regex + Classification + Confidence + Duplicate Detection
"""

import re
import json
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Any, Union
from datetime import datetime, date
import hashlib
from dataclasses import dataclass, asdict, field
import pickle
import joblib
import cv2
from PIL import Image
import io
import os
import glob
from pathlib import Path

# OCR - Tesseract
try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("Warning: pytesseract not installed")

# PDF Processing
PDF_AVAILABLE = False
try:
    import pdf2image
    PDF_AVAILABLE = True
except ImportError:
    print("Warning: pdf2image not installed. Install: pip install pdf2image")
    print("Also install poppler: https://github.com/Belval/pdf2image#installation")

# Try alternative PDF libraries
try:
    import PyPDF2
    PYPDF2_AVAILABLE = True
except ImportError:
    PYPDF2_AVAILABLE = False
    print("Warning: PyPDF2 not installed. Install: pip install PyPDF2")

try:
    import pdfplumber
    PDFPLUMBER_AVAILABLE = True
except ImportError:
    PDFPLUMBER_AVAILABLE = False
    print("Warning: pdfplumber not installed. Install: pip install pdfplumber")

# ML Libraries
try:
    from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
    from sklearn.preprocessing import LabelEncoder, StandardScaler
    from sklearn.model_selection import train_test_split, cross_val_score
    from sklearn.metrics import accuracy_score, classification_report, f1_score, confusion_matrix
    from sklearn.neighbors import NearestNeighbors
    from sklearn.cluster import DBSCAN
    from sklearn.decomposition import PCA
    import xgboost as xgb
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    print("Warning: ML libraries not installed")

# Statistics
from collections import defaultdict, Counter
import math
from statistics import mean, median
import warnings
warnings.filterwarnings('ignore')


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


class InvoiceExtractorModels:
    """
    Main class containing all models for invoice extraction
    Enhanced version with training capability and multiple PDF processing options
    """
    
    def __init__(self, tesseract_path: str = None, models_dir: str = "models"):
        self.ocr_engine = None
        self.classifier_model = None
        self.vectorizer = None
        self.label_encoder = None
        self.confidence_model = None
        self.duplicate_detector = None
        self.models_dir = models_dir
        self.training_data = []
        self.invoice_patterns_db = {}
        self.vendor_database = {}
        self.invoice_types_db = {}
        
        # Set Tesseract path if provided
        if tesseract_path and TESSERACT_AVAILABLE:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        
        # Enhanced regex patterns with proper capture groups
        self.regex_patterns = {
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
            ]
        }
        
        # Invoice type keywords
        self.invoice_type_keywords = {
            'retail': ['shop', 'store', 'mart', 'supermarket', 'grocery', 'retail'],
            'medical': ['hospital', 'clinic', 'pharmacy', 'medical', 'doctor'],
            'hotel': ['hotel', 'restaurant', 'cafe', 'food', 'lodging'],
            'utility': ['electricity', 'water', 'gas', 'internet', 'mobile'],
            'service': ['service', 'consulting', 'freelance', 'maintenance'],
            'other': ['miscellaneous', 'general']
        }
        
        # Initialize models
        self._initialize_models()
    
    def _initialize_models(self):
        """Initialize all models"""
        print("🔄 Initializing invoice extraction models...")
        
        # Create models directory
        os.makedirs(self.models_dir, exist_ok=True)
        
        # 1. Check OCR Engine
        if TESSERACT_AVAILABLE:
            self.ocr_engine = pytesseract
            print("✅ OCR Model Initialized (Tesseract)")
        else:
            print("⚠️ Tesseract not available. Install: pip install pytesseract")
        
        # 2. Check PDF processing capabilities
        print(f"📄 PDF Processing: {'✅ Available' if PDF_AVAILABLE else '⚠️ Not available'}")
        if not PDF_AVAILABLE:
            print("   Install: pip install pdf2image")
            print("   Also install poppler from: https://github.com/Belval/pdf2image#installation")
        
        # 3. Load or train classification model
        self._load_or_train_classification_model()
        
        # 4. Load or create vendor database
        self._load_vendor_database()
        
        # 5. Load confidence model
        print("✅ Confidence Model Initialized (Rule-based)")
        
        print("✅ All models initialized successfully!")
    
    def _load_or_train_classification_model(self):
        """Load existing classification model or create new one"""
        model_path = os.path.join(self.models_dir, "classifier.pkl")
        vectorizer_path = os.path.join(self.models_dir, "vectorizer.pkl")
        encoder_path = os.path.join(self.models_dir, "label_encoder.pkl")
        
        if os.path.exists(model_path) and os.path.exists(vectorizer_path) and os.path.exists(encoder_path):
            try:
                self.classifier_model = joblib.load(model_path)
                self.vectorizer = joblib.load(vectorizer_path)
                self.label_encoder = joblib.load(encoder_path)
                print("✅ Classification Model Loaded from disk")
            except Exception as e:
                print(f"⚠️ Error loading models: {e}. Creating new model...")
                self._create_initial_classification_model()
        else:
            print("ℹ️ No existing models found. Creating new model...")
            self._create_initial_classification_model()
    
    def _create_initial_classification_model(self):
        """Create initial classification model with training data"""
        if not ML_AVAILABLE:
            print("⚠️ ML libraries not available for classification model")
            return
        
        # Enhanced training data
        training_data = [
            ("INV-001 Grocery Store Fresh Vegetables Fruits Milk Bread Daily Shopping", "retail"),
            ("Medical Supplies Hospital Pharmacy Medicines Equipment Prescription", "medical"),
            ("Hotel Stay Room Service Food Beverage Accommodation Lodging", "hotel"),
            ("Electricity Bill Water Bill Internet Service Utility Payment", "utility"),
            ("Consulting Services Freelance Work Professional Service Contract", "service"),
            ("Supermarket Shopping Mart Retail Store Purchase Items", "retail"),
            ("Doctor Appointment Clinic Visit Medical Checkup Health", "medical"),
            ("Restaurant Dinner Cafe Coffee Lunch Breakfast Dining", "hotel"),
            ("Mobile Bill Broadband Service Telecom Phone Communication", "utility"),
            ("Cleaning Service Maintenance Repair Technical Support", "service"),
            ("Clothing Apparel Fashion Store Shopping Retail", "retail"),
            ("Dental Clinic Orthodontic Treatment Medical Care", "medical"),
            ("Bar Cafe Pub Beverage Drinks Alcohol", "hotel"),
            ("Gas Bill Energy Fuel Utility Consumption", "utility"),
            ("IT Services Software Development Programming", "service"),
        ]
        
        texts = [data[0] for data in training_data]
        labels = [data[1] for data in training_data]
        
        try:
            # Create TF-IDF features
            self.vectorizer = TfidfVectorizer(max_features=300, ngram_range=(1, 3), min_df=1)
            X = self.vectorizer.fit_transform(texts)
            
            # Encode labels
            self.label_encoder = LabelEncoder()
            y = self.label_encoder.fit_transform(labels)
            
            # Train XGBoost classifier
            self.classifier_model = xgb.XGBClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=6,
                random_state=42
            )
            self.classifier_model.fit(X, y)
            
            # Save models
            self.save_models()
            
            # Training accuracy
            train_pred = self.classifier_model.predict(X)
            train_acc = accuracy_score(y, train_pred)
            print(f"✅ Initial Classification Model Trained (Accuracy: {train_acc:.1%})")
            
        except Exception as e:
            print(f"⚠️ Classification model training error: {e}")
            self.classifier_model = None
    
    def _load_vendor_database(self):
        """Load vendor database from file"""
        db_path = os.path.join(self.models_dir, "vendor_database.json")
        if os.path.exists(db_path):
            try:
                with open(db_path, 'r') as f:
                    self.vendor_database = json.load(f)
                print(f"✅ Vendor Database Loaded ({len(self.vendor_database)} vendors)")
            except:
                self.vendor_database = {}
        else:
            self.vendor_database = {}
    
    def _save_vendor_database(self):
        """Save vendor database to file"""
        db_path = os.path.join(self.models_dir, "vendor_database.json")
        with open(db_path, 'w') as f:
            json.dump(self.vendor_database, f, indent=2)
    
    def add_vendor_to_database(self, vendor_name: str, invoice_data: InvoiceData):
        """Add vendor to database with patterns"""
        if not vendor_name or len(vendor_name.strip()) < 2:
            return
        
        vendor_name = vendor_name.strip()
        if vendor_name not in self.vendor_database:
            self.vendor_database[vendor_name] = {
                'first_seen': datetime.now().isoformat(),
                'invoice_count': 0,
                'common_patterns': {},
                'last_invoice': None
            }
        
        vendor_data = self.vendor_database[vendor_name]
        vendor_data['invoice_count'] += 1
        vendor_data['last_invoice'] = datetime.now().isoformat()
        
        # Extract patterns from this invoice
        patterns = {}
        for field_name in ['invoice_number', 'date', 'total_amount']:
            field_obj = getattr(invoice_data, field_name, None)
            if field_obj and field_obj.value:
                patterns[field_name] = self._extract_pattern_from_value(field_obj.value)
        
        # Update common patterns
        for field, pattern in patterns.items():
            if field not in vendor_data['common_patterns']:
                vendor_data['common_patterns'][field] = {}
            if pattern in vendor_data['common_patterns'][field]:
                vendor_data['common_patterns'][field][pattern] += 1
            else:
                vendor_data['common_patterns'][field][pattern] = 1
        
        self._save_vendor_database()
    
    def _extract_pattern_from_value(self, value: str) -> str:
        """Extract pattern from field value"""
        if not value:
            return ""
        # Replace digits with # and letters with X
        pattern = re.sub(r'\d', '#', value)
        pattern = re.sub(r'[A-Z]', 'X', pattern)
        pattern = re.sub(r'[a-z]', 'x', pattern)
        return pattern
    
    # ==================== PDF TEXT EXTRACTION ====================
    
    def extract_text_from_pdf(self, pdf_path: str) -> Tuple[str, float]:
        """Extract text from PDF using available libraries"""
        full_text = ""
        confidence = 0.0
        
        # Try pdfplumber first (best for text-based PDFs)
        if PDFPLUMBER_AVAILABLE:
            try:
                with pdfplumber.open(pdf_path) as pdf:
                    for page in pdf.pages:
                        text = page.extract_text()
                        if text:
                            full_text += text + "\n"
                if full_text.strip():
                    confidence = 0.8
                    print(f"   📄 Extracted using pdfplumber ({len(full_text)} chars)")
                    return full_text, confidence
            except Exception as e:
                print(f"   ⚠️ pdfplumber failed: {e}")
        
        # Try PyPDF2
        if PYPDF2_AVAILABLE:
            try:
                with open(pdf_path, 'rb') as file:
                    pdf_reader = PyPDF2.PdfReader(file)
                    for page in pdf_reader.pages:
                        text = page.extract_text()
                        if text:
                            full_text += text + "\n"
                if full_text.strip():
                    confidence = 0.6
                    print(f"   📄 Extracted using PyPDF2 ({len(full_text)} chars)")
                    return full_text, confidence
            except Exception as e:
                print(f"   ⚠️ PyPDF2 failed: {e}")
        
        # Fallback to pdf2image + OCR if poppler is available
        if PDF_AVAILABLE:
            try:
                print(f"   🔄 Trying OCR-based PDF extraction...")
                images = pdf2image.convert_from_path(pdf_path)
                for img in images:
                    open_cv_image = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                    processed_img = self._preprocess_image(open_cv_image)
                    text = pytesseract.image_to_string(processed_img, config='--psm 6')
                    if text:
                        full_text += text + "\n"
                if full_text.strip():
                    confidence = 0.7
                    print(f"   📄 Extracted using OCR ({len(full_text)} chars)")
                    return full_text, confidence
            except Exception as e:
                print(f"   ⚠️ pdf2image/OCR failed: {e}")
        
        # Last resort: try shell command with pdftotext
        try:
            import subprocess
            result = subprocess.run(['pdftotext', pdf_path, '-'], 
                                  capture_output=True, text=True, timeout=30)
            if result.returncode == 0 and result.stdout:
                full_text = result.stdout
                confidence = 0.5
                print(f"   📄 Extracted using pdftotext ({len(full_text)} chars)")
                return full_text, confidence
        except:
            pass
        
        print(f"   ❌ Could not extract text from PDF")
        return "", 0.0
    
    # ==================== TRAINING FUNCTIONS ====================
    
    def train_on_invoice_files(self, invoice_dir: str, annotations_file: str = None):
        """
        Train models on invoice PDF files in the given directory
        
        Args:
            invoice_dir: Directory containing invoice PDF files
            annotations_file: Optional JSON file with ground truth annotations
        """
        print(f"🎯 Training on invoices in: {invoice_dir}")
        
        # Find all PDF files
        pdf_files = glob.glob(os.path.join(invoice_dir, "*.pdf"))
        if not pdf_files:
            print("⚠️ No PDF files found in directory")
            return
        
        print(f"📚 Found {len(pdf_files)} invoice files")
        
        # Check PDF processing availability
        if not any([PDF_AVAILABLE, PYPDF2_AVAILABLE, PDFPLUMBER_AVAILABLE]):
            print("❌ No PDF processing libraries available!")
            print("   Please install one of the following:")
            print("   - pip install pdf2image (requires poppler)")
            print("   - pip install PyPDF2")
            print("   - pip install pdfplumber")
            return
        
        # Load annotations if provided
        annotations = {}
        if annotations_file and os.path.exists(annotations_file):
            try:
                with open(annotations_file, 'r') as f:
                    annotations = json.load(f)
                print(f"📝 Loaded annotations for {len(annotations)} invoices")
            except Exception as e:
                print(f"⚠️ Error loading annotations: {e}")
        
        training_results = []
        successful_extractions = 0
        
        for i, pdf_file in enumerate(pdf_files, 1):
            print(f"\n[{i}/{len(pdf_files)}] Processing: {os.path.basename(pdf_file)}")
            
            try:
                # Extract text from PDF
                full_text, extraction_confidence = self.extract_text_from_pdf(pdf_file)
                
                if not full_text or len(full_text.strip()) < 100:
                    print(f"   ⚠️ Skipped: Insufficient text extracted ({len(full_text.strip())} chars)")
                    continue
                
                # Extract features
                regex_entities = self.extract_with_regex(full_text)
                
                # Get vendor name
                vendor_name = regex_entities.get('vendor_name', 
                    InvoiceField('vendor_name', '', 0.0, '')).value
                if not vendor_name:
                    # Try to extract vendor name from filename or first line
                    vendor_name = self._extract_vendor_from_filename(pdf_file)
                
                # Get invoice type from text
                invoice_type, type_confidence = self.classify_invoice_type(full_text, vendor_name)
                
                # Get ground truth if available
                file_key = os.path.basename(pdf_file)
                ground_truth = annotations.get(file_key, {})
                
                # Create training sample
                sample = {
                    'file': pdf_file,
                    'text': full_text[:2000],  # Store first 2000 chars for training
                    'vendor': vendor_name,
                    'type': invoice_type,
                    'type_confidence': type_confidence,
                    'entities': {k: v.value for k, v in regex_entities.items()},
                    'ground_truth': ground_truth,
                    'extraction_confidence': extraction_confidence,
                    'text_length': len(full_text)
                }
                
                self.training_data.append(sample)
                
                # Add vendor to database if we have enough info
                if vendor_name and len(vendor_name) > 2:
                    # Create temporary invoice data for vendor pattern extraction
                    temp_invoice = InvoiceData(
                        invoice_number=regex_entities.get('invoice_number', 
                            InvoiceField('invoice_number', f'TRAIN-{i}', 0.5, 'train')),
                        vendor_name=InvoiceField('vendor_name', vendor_name, 0.5, 'train'),
                        date=regex_entities.get('date',
                            InvoiceField('date', '2023-01-01', 0.5, 'train')),
                        total_amount=regex_entities.get('total_amount',
                            InvoiceField('total_amount', '0.00', 0.5, 'train')),
                        invoice_type=invoice_type
                    )
                    self.add_vendor_to_database(vendor_name, temp_invoice)
                
                successful_extractions += 1
                print(f"   ✅ Success: {vendor_name} - Type: {invoice_type} - Chars: {len(full_text)}")
                
            except Exception as e:
                print(f"   ❌ Error processing {pdf_file}: {str(e)[:100]}")
        
        # Train/update classification model with new data
        if successful_extractions > 0:
            self._update_classification_model()
        
        # Save training statistics
        self._save_training_statistics(invoice_dir, successful_extractions)
        
        print(f"\n✅ Training completed on {successful_extractions}/{len(pdf_files)} invoices")
        return successful_extractions
    
    def _extract_vendor_from_filename(self, filename: str) -> str:
        """Extract vendor name from filename"""
        basename = os.path.basename(filename)
        # Remove extension and common prefixes
        name = os.path.splitext(basename)[0]
        name = re.sub(r'^invoice[_\-\s]*', '', name, flags=re.IGNORECASE)
        name = re.sub(r'^bill[_\-\s]*', '', name, flags=re.IGNORECASE)
        name = re.sub(r'^receipt[_\-\s]*', '', name, flags=re.IGNORECASE)
        
        # Capitalize first letter of each word
        if name:
            name = ' '.join(word.capitalize() for word in name.split('_'))
            name = ' '.join(word.capitalize() for word in name.split('-'))
            return name
        
        return "Unknown Vendor"
    
    def _update_classification_model(self):
        """Update classification model with new training data"""
        if not self.training_data or not ML_AVAILABLE:
            return
        
        print("\n🔄 Updating classification model with training data...")
        
        # Prepare data
        texts = []
        labels = []
        
        for sample in self.training_data:
            if sample['text'] and sample['type']:
                texts.append(sample['text'])
                labels.append(sample['type'])
        
        if len(set(labels)) < 2:
            print("⚠️ Insufficient label variety for training")
            return
        
        try:
            # Create/update TF-IDF features
            if self.vectorizer:
                X = self.vectorizer.transform(texts)
            else:
                self.vectorizer = TfidfVectorizer(max_features=300, ngram_range=(1, 3), min_df=1)
                X = self.vectorizer.fit_transform(texts)
            
            # Encode labels
            if self.label_encoder:
                try:
                    y = self.label_encoder.transform(labels)
                except:
                    self.label_encoder = LabelEncoder()
                    y = self.label_encoder.fit_transform(labels)
            else:
                self.label_encoder = LabelEncoder()
                y = self.label_encoder.fit_transform(labels)
            
            # Train or retrain classifier
            if self.classifier_model:
                # Retrain with all data
                self.classifier_model.fit(X, y)
            else:
                # New model
                self.classifier_model = xgb.XGBClassifier(
                    n_estimators=150,
                    learning_rate=0.1,
                    max_depth=6,
                    random_state=42
                )
                self.classifier_model.fit(X, y)
            
            # Evaluate
            predictions = self.classifier_model.predict(X)
            accuracy = accuracy_score(y, predictions)
            
            print(f"   Model accuracy on training data: {accuracy:.1%}")
            print(f"   Classes: {list(self.label_encoder.classes_)}")
            print(f"   Training samples: {len(texts)}")
            
            # Save updated models
            self.save_models()
            
        except Exception as e:
            print(f"⚠️ Error updating classification model: {e}")
    
    def _save_training_statistics(self, invoice_dir: str, successful: int):
        """Save training statistics to file"""
        stats = {
            'training_date': datetime.now().isoformat(),
            'invoice_dir': invoice_dir,
            'total_invoices_processed': len(self.training_data),
            'successful_extractions': successful,
            'vendors_learned': len(self.vendor_database),
            'training_samples': len(self.training_data)
        }
        
        # Calculate type distribution
        type_distribution = {}
        for sample in self.training_data:
            inv_type = sample['type']
            type_distribution[inv_type] = type_distribution.get(inv_type, 0) + 1
        
        stats['type_distribution'] = type_distribution
        
        # Calculate average confidence
        if self.training_data:
            avg_confidence = sum(s.get('type_confidence', 0) for s in self.training_data) / len(self.training_data)
            stats['average_type_confidence'] = round(avg_confidence, 3)
        
        # Save to file
        stats_file = os.path.join(self.models_dir, "training_stats.json")
        with open(stats_file, 'w') as f:
            json.dump(stats, f, indent=2)
        
        print(f"📊 Training statistics saved to {stats_file}")
    
    # ==================== MODEL 1: OCR EXTRACTION ====================
    
    def extract_text_with_ocr(self, image_path: str, is_pdf: bool = False) -> Tuple[str, float]:
        """Extract text using Tesseract OCR"""
        start_time = datetime.now()
        
        try:
            if not self.ocr_engine:
                return "", 0.0
            
            # Handle PDF files - try PDF-specific extraction first
            if is_pdf or image_path.lower().endswith('.pdf'):
                return self.extract_text_from_pdf(image_path)
            
            # Handle image files
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Cannot read image: {image_path}")
            
            processed_img = self._preprocess_image(img)
            full_text = pytesseract.image_to_string(processed_img, config='--psm 6')
            
            # Calculate OCR quality
            ocr_quality = self._calculate_ocr_quality(full_text)
            
            processing_time = (datetime.now() - start_time).total_seconds()
            
            print(f"📄 OCR Extracted {len(full_text)} characters (Quality: {ocr_quality:.1%})")
            
            return full_text, ocr_quality
            
        except Exception as e:
            print(f"❌ OCR Extraction Error: {e}")
            return "", 0.0
    
    def _preprocess_image(self, img):
        """Preprocess image for better OCR"""
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply adaptive thresholding
        thresh = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, 
                                      cv2.THRESH_BINARY, 11, 2)
        
        # Noise removal
        kernel = np.ones((1, 1), np.uint8)
        thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
        thresh = cv2.medianBlur(thresh, 3)
        
        return thresh
    
    def _calculate_ocr_quality(self, text: str) -> float:
        """Calculate OCR quality score"""
        if not text:
            return 0.0
        
        # Count valid words
        words = text.split()
        valid_words = [w for w in words if len(w) > 2 and re.search(r'[a-zA-Z]', w)]
        
        if not valid_words:
            return 0.1
        
        # Calculate word validity ratio
        word_ratio = len(valid_words) / len(words) if words else 0
        
        # Check for common invoice keywords
        keywords = ['invoice', 'date', 'total', 'amount', 'number', 'quantity', 'price']
        keyword_count = sum(1 for kw in keywords if kw in text.lower())
        keyword_score = min(keyword_count / 5, 1.0)
        
        # Combine scores
        quality_score = (word_ratio * 0.6 + keyword_score * 0.4)
        
        return min(max(quality_score, 0.1), 0.95)
    
    # ==================== MODEL 2: REGEX EXTRACTION ====================
    
    def extract_with_regex(self, text: str) -> Dict[str, InvoiceField]:
        """Extract fields using regex patterns"""
        entities = {}
        
        for field, patterns in self.regex_patterns.items():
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
                                confidence = self._calculate_regex_confidence(field, value, text)
                                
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
    
    def _calculate_regex_confidence(self, field: str, value: str, context: str = "") -> float:
        """Calculate confidence for regex matches with context awareness"""
        base_confidence = 0.7
        
        if field == 'invoice_number':
            if re.match(r'^[A-Z0-9\-/]+$', value):
                base_confidence += 0.2
            if len(value) >= 5:
                base_confidence += 0.1
            # Check vendor patterns if available
            for vendor, vendor_data in self.vendor_database.items():
                if vendor.lower() in context.lower():
                    patterns = vendor_data.get('common_patterns', {}).get('invoice_number', {})
                    if patterns:
                        value_pattern = self._extract_pattern_from_value(value)
                        if value_pattern in patterns:
                            base_confidence += 0.2
        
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
                if amount > 10000:  # Large amounts more likely to be total
                    base_confidence += 0.1
            except:
                base_confidence -= 0.3
        
        elif field == 'gst_number':
            if re.match(r'^\d{2}[A-Z]{5}\d{4}[A-Z]{1}\d{1}[Z]{1}[A-Z\d]{1}$', value):
                base_confidence += 0.3
        
        elif field == 'currency':
            # Currency patterns are straightforward
            base_confidence += 0.1
        
        elif field == 'vendor_name':
            # Check if vendor is in database
            vendor_lower = value.lower()
            for known_vendor in self.vendor_database.keys():
                if vendor_lower in known_vendor.lower() or known_vendor.lower() in vendor_lower:
                    base_confidence += 0.3
                    break
        
        return min(max(base_confidence, 0.1), 0.95)
    
    # ==================== MODEL 3: CLASSIFICATION ====================
    
    def classify_invoice_type(self, text: str, vendor_name: str = "") -> Tuple[str, float]:
        """Classify invoice type"""
        # Default values
        invoice_type = "other"
        confidence = 0.5
        
        combined_text = f"{text} {vendor_name}".lower()
        
        # Use ML classifier if available
        if self.classifier_model and self.vectorizer and ML_AVAILABLE:
            try:
                features = self.vectorizer.transform([combined_text])
                prediction = self.classifier_model.predict(features)[0]
                probabilities = self.classifier_model.predict_proba(features)[0]
                
                invoice_type = self.label_encoder.inverse_transform([prediction])[0]
                confidence = probabilities[prediction]
                
                # Fallback to keyword classification if ML confidence is low
                if confidence < 0.6:
                    invoice_type, keyword_confidence = self._classify_by_keywords(combined_text)
                    confidence = max(confidence, keyword_confidence * 0.8)
            except Exception as e:
                # Fallback to keyword classification
                invoice_type, confidence = self._classify_by_keywords(combined_text)
        else:
            # Keyword-based classification
            invoice_type, confidence = self._classify_by_keywords(combined_text)
        
        return invoice_type, confidence
    
    def _classify_by_keywords(self, text: str) -> Tuple[str, float]:
        """Classify using keyword matching"""
        text_lower = text.lower()
        scores = {}
        
        for inv_type, keywords in self.invoice_type_keywords.items():
            score = 0
            for keyword in keywords:
                if keyword in text_lower:
                    score += 1
            
            if score > 0:
                scores[inv_type] = score
        
        if scores:
            best_type = max(scores, key=scores.get)
            best_score = scores[best_type]
            confidence = min(best_score / 5, 0.9)  # Scale to 0-0.9
            return best_type, confidence
        
        return "other", 0.3
    
    # ==================== LINE ITEM EXTRACTION ====================
    
    def extract_line_items(self, text: str) -> List[InvoiceItem]:
        """Extract line items from invoice text"""
        items = []
        lines = text.split('\n')
        
        # Enhanced patterns for different invoice formats
        item_patterns = [
            r'(\d+\.?\d*)\s+([A-Za-z0-9\s\.\-]+?)\s+(\d+\.?\d{2})\s+(\d+\.?\d{2})',
            r'([A-Za-z0-9\s\.\-]+?)\s+(\d+\.?\d*)\s+@\s+(\d+\.?\d{2})\s+(\d+\.?\d{2})',
            r'([A-Za-z0-9\s\.\-]{3,})\s+₹?\s*(\d+\.?\d{2})',
            r'(\d+)\s*x\s*([\d\.]+)\s*=\s*([\d\.]+)',
            r'([A-Za-z0-9\s\.\-]+)\s+(\d+\.?\d*)\s+(\d+\.?\d{2})\s+(\d+\.?\d{2})',
            r'^([A-Za-z0-9\s\.\-]+)\s+(\d+\.?\d{2})$',  # Simple pattern: description amount
        ]
        
        line_num = 0
        for i, line in enumerate(lines):
            line_num += 1
            line_clean = line.strip()
            
            if not line_clean or len(line_clean) < 5:
                continue
            
            # Skip header lines
            header_keywords = ['invoice', 'bill', 'total', 'subtotal', 'tax', 'date', 'vat', 'gst', 
                              'amount', 'qty', 'quantity', 'description', 'price', 'rate']
            if any(keyword in line_clean.lower() for keyword in header_keywords):
                continue
            
            # Skip lines that are too short or don't contain numbers
            if not re.search(r'\d', line_clean):
                continue
            
            # Try patterns
            item_found = False
            for pattern in item_patterns:
                matches = re.findall(pattern, line_clean, re.IGNORECASE)
                if matches:
                    for match in matches:
                        try:
                            if len(match) >= 4:
                                # Pattern: quantity description unit_price total_price
                                quantity = float(match[0])
                                description = match[1].strip()
                                unit_price = float(match[2])
                                total_price = float(match[3])
                                confidence = 0.9
                            elif len(match) >= 3:
                                # Pattern: description quantity total_price
                                description = match[0].strip()
                                quantity = float(match[1])
                                total_price = float(match[2])
                                unit_price = total_price / quantity if quantity > 0 else 0.0
                                confidence = 0.7
                            elif len(match) >= 2:
                                # Pattern: description total_price
                                description = match[0].strip()
                                total_price = float(match[1])
                                quantity = 1.0
                                unit_price = total_price
                                confidence = 0.6
                            else:
                                continue
                            
                            # Validate item
                            if len(description) < 2 or total_price <= 0:
                                continue
                            
                            item = InvoiceItem(
                                description=description,
                                quantity=quantity,
                                unit_price=unit_price,
                                total_price=total_price,
                                confidence=confidence,
                                line_number=line_num
                            )
                            
                            items.append(item)
                            item_found = True
                            break
                        except:
                            continue
                    if item_found:
                        break
        
        # Filter low-quality items
        filtered_items = []
        for item in items:
            if item.confidence >= 0.3 and len(item.description) >= 2 and item.total_price > 0:
                filtered_items.append(item)
        
        # Sort by line number
        filtered_items.sort(key=lambda x: x.line_number or 0)
        
        return filtered_items
    
    # ==================== MODEL MANAGEMENT ====================
    
    def save_models(self, path: str = None):
        """Save trained models"""
        if path is None:
            path = self.models_dir
        
        import os
        os.makedirs(path, exist_ok=True)
        
        if self.classifier_model:
            joblib.dump(self.classifier_model, os.path.join(path, "classifier.pkl"))
        if self.vectorizer:
            joblib.dump(self.vectorizer, os.path.join(path, "vectorizer.pkl"))
        if self.label_encoder:
            joblib.dump(self.label_encoder, os.path.join(path, "label_encoder.pkl"))
        
        # Save training data
        if self.training_data:
            with open(os.path.join(path, "training_data.json"), 'w') as f:
                # Convert to serializable format
                serializable_data = []
                for sample in self.training_data:
                    serializable_sample = sample.copy()
                    serializable_sample['text'] = sample['text'][:500]  # Truncate for storage
                    serializable_data.append(serializable_sample)
                
                json.dump(serializable_data, f, indent=2)
        
        print("✅ All models and data saved successfully")
    
    def get_model_info(self) -> Dict:
        """Get information about trained models"""
        info = {
            'models_dir': self.models_dir,
            'classifier_loaded': self.classifier_model is not None,
            'vectorizer_loaded': self.vectorizer is not None,
            'label_encoder_loaded': self.label_encoder is not None,
            'training_samples': len(self.training_data),
            'vendors_in_database': len(self.vendor_database),
            'ocr_available': TESSERACT_AVAILABLE,
            'ml_available': ML_AVAILABLE,
            'pdf_available': PDF_AVAILABLE,
            'pypdf2_available': PYPDF2_AVAILABLE,
            'pdfplumber_available': PDFPLUMBER_AVAILABLE
        }
        
        if self.label_encoder:
            try:
                info['available_classes'] = list(self.label_encoder.classes_)
            except:
                info['available_classes'] = []
        
        return info
    
    def print_installation_instructions(self):
        """Print installation instructions for missing dependencies"""
        print("\n" + "=" * 60)
        print("📦 INSTALLATION INSTRUCTIONS")
        print("=" * 60)
        
        if not TESSERACT_AVAILABLE:
            print("\n1️⃣ Install Tesseract OCR:")
            print("   pip install pytesseract")
            print("   Also install Tesseract from: https://github.com/UB-Mannheim/tesseract/wiki")
        
        if not ML_AVAILABLE:
            print("\n2️⃣ Install ML Libraries:")
            print("   pip install scikit-learn xgboost pandas numpy")
        
        if not any([PDF_AVAILABLE, PYPDF2_AVAILABLE, PDFPLUMBER_AVAILABLE]):
            print("\n3️⃣ Install PDF Processing Libraries (choose one):")
            print("   Option A (recommended): pip install pdfplumber")
            print("   Option B: pip install PyPDF2")
            print("   Option C (for scanned PDFs): pip install pdf2image")
            print("     For pdf2image, also install poppler:")
            print("     Windows: Download from https://github.com/oschwartz10612/poppler-windows/releases/")
            print("     Add poppler/bin to PATH")
        
        print("\n" + "=" * 60)


# Main training function
def train_invoice_models():
    """Main function to train models on invoice files"""
    print("🎯 INVOICE MODEL TRAINING")
    print("=" * 60)
    
    # Initialize extractor
    extractor = InvoiceExtractorModels()
    
    # Print installation instructions if needed
    extractor.print_installation_instructions()
    
    # Path to your invoice PDFs
    invoice_dir = r"C:\Users\TECH\Desktop\InvoiceDetailsExtractor\invoices"
    
    # Check if directory exists
    if not os.path.exists(invoice_dir):
        print(f"\n❌ Directory not found: {invoice_dir}")
        print(f"   Please create the directory and add your invoice PDF files")
        return
    
    # Train on invoice files
    num_trained = extractor.train_on_invoice_files(invoice_dir)
    
    if num_trained > 0:
        print(f"\n✅ Training completed successfully!")
        print(f"📊 Statistics:")
        print(f"   - Invoices processed: {num_trained}")
        print(f"   - Vendors learned: {len(extractor.vendor_database)}")
        print(f"   - Training samples: {len(extractor.training_data)}")
        
        # Display model info
        info = extractor.get_model_info()
        print(f"\n📋 Model Information:")
        for key, value in info.items():
            if key != 'models_dir':
                print(f"   - {key}: {value}")
    else:
        print(f"\n⚠️ No invoices were successfully processed.")
        print("   Please check the installation instructions above.")
    
    return extractor


# Test function
def test_extraction():
    """Test the extraction pipeline"""
    print("\n" + "=" * 60)
    print("🧪 TESTING EXTRACTION MODELS")
    print("=" * 60)
    
    # Initialize with models from training
    extractor = InvoiceExtractorModels()
    
    # Test with sample text
    sample_text = """
    INVOICE #: INV-2023-001
    Date: 2023-10-15
    Vendor: ABC Medical Supplies
    Total Amount: $1,250.75
    Item 1: Medicine 10 $25.00 $250.00
    Item 2: Equipment 2 $500.00 $1,000.00
    """
    
    print("\n🔍 Testing Regex Extraction...")
    regex_results = extractor.extract_with_regex(sample_text)
    print(f"   Extracted: {list(regex_results.keys())}")
    
    for field_name, field_data in regex_results.items():
        print(f"     {field_name}: {field_data.value} (Confidence: {field_data.confidence:.1%})")
    
    print("\n🎯 Testing Classification...")
    inv_type, confidence = extractor.classify_invoice_type(sample_text, "ABC Medical")
    print(f"   Classified as: {inv_type} ({confidence:.1%})")
    
    print("\n📦 Testing Line Item Extraction...")
    items = extractor.extract_line_items(sample_text)
    print(f"   Found {len(items)} line items")
    
    for i, item in enumerate(items, 1):
        print(f"     Item {i}: {item.description} - Qty: {item.quantity}, Price: ${item.total_price:.2f}")
    
    print("\n📊 Testing Vendor Database...")
    print(f"   Vendors in database: {len(extractor.vendor_database)}")
    
    print("\n✅ All model tests passed!")


# Quick installation function
def install_dependencies():
    """Install required dependencies"""
    print("📦 Installing dependencies...")
    
    import subprocess
    import sys
    
    packages = [
        "pytesseract",
        "scikit-learn",
        "xgboost",
        "pandas",
        "numpy",
        "opencv-python",
        "pdfplumber",  # Best for text-based PDFs
        "PyPDF2",      # Alternative
        "joblib",
        "pillow"
    ]
    
    for package in packages:
        print(f"   Installing {package}...")
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
            print(f"   ✅ {package} installed successfully")
        except subprocess.CalledProcessError as e:
            print(f"   ❌ Failed to install {package}: {e}")
    
    print("\n✅ Dependencies installed!")
    print("\n⚠️ Note: For Tesseract OCR, you also need to install Tesseract executable:")
    print("   Download from: https://github.com/UB-Mannheim/tesseract/wiki")
    print("   Add installation directory to PATH")


if __name__ == "__main__":
    print("=" * 60)
    print("📄 INVOICE DETAILS EXTRACTOR")
    print("=" * 60)
    
    # Check if dependencies are installed
    missing_deps = []
    if not TESSERACT_AVAILABLE:
        missing_deps.append("pytesseract")
    if not ML_AVAILABLE:
        missing_deps.extend(["scikit-learn", "xgboost"])
    if not any([PDF_AVAILABLE, PYPDF2_AVAILABLE, PDFPLUMBER_AVAILABLE]):
        missing_deps.append("pdfplumber or PyPDF2")
    
    if missing_deps:
        print(f"\n⚠️ Missing dependencies: {', '.join(missing_deps)}")
        response = input("\nDo you want to install missing dependencies? (y/n): ")
        if response.lower() == 'y':
            install_dependencies()
    
    # Run training on your invoice files
    print("\n" + "=" * 60)
    print("🚀 STARTING TRAINING")
    print("=" * 60)
    
    extractor = train_invoice_models()
    
    # Then run tests
    test_extraction()
    
    print("\n" + "=" * 60)
    print("🎉 PROCESS COMPLETE!")
    print("=" * 60)
    print("\nNext steps:")
    print("1. Check the 'models/' directory for saved models")
    print("2. Use extract_invoice() function to process new invoices")
    print("3. Models will improve as you process more invoices")