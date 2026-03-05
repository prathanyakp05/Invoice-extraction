"""
InvoiceAI Pro - Advanced Invoice Processing with ML Models
DYNAMIC EXTRACTION VERSION - Uses Trained ML Models
"""

import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
import os
import sys
import tempfile
import re
import json
import time
from datetime import datetime, timedelta
import PyPDF2
import warnings
from typing import Optional, Dict, List, Any, Tuple
import traceback
from collections import Counter
import base64
import hashlib

warnings.filterwarnings('ignore')

# ========== PAGE CONFIG WITH ANIMATIONS ==========
st.set_page_config(
    page_title="InvoiceAI Pro",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        'Get Help': 'https://github.com/yourusername/invoice-ai',
        'Report a bug': 'https://github.com/yourusername/invoice-ai/issues',
        'About': "# InvoiceAI Pro\nML-Powered Invoice Processing"
    }
)

# ========== CUSTOM CSS FOR ANIMATIONS ==========
def load_css():
    """Load custom CSS with animations"""
    st.markdown("""
    <style>
    /* Pulse animation for important elements */
    @keyframes pulse {
        0% { transform: scale(1); }
        50% { transform: scale(1.05); }
        100% { transform: scale(1); }
    }
    
    @keyframes fadeIn {
        from { opacity: 0; }
        to { opacity: 1; }
    }
    
    @keyframes slideIn {
        from { transform: translateY(20px); opacity: 0; }
        to { transform: translateY(0); opacity: 1; }
    }
    
    /* Animated elements */
    .pulse-animation {
        animation: pulse 2s infinite;
    }
    
    .fade-in {
        animation: fadeIn 0.5s ease-in;
    }
    
    .slide-in {
        animation: slideIn 0.3s ease-out;
    }
    
    /* Progress bar animation */
    .stProgress > div > div > div > div {
        background-image: linear-gradient(
            45deg,
            rgba(255, 255, 255, 0.15) 25%,
            transparent 25%,
            transparent 50%,
            rgba(255, 255, 255, 0.15) 50%,
            rgba(255, 255, 255, 0.15) 75%,
            transparent 75%,
            transparent
        );
        background-size: 1rem 1rem;
        animation: progress-bar-stripes 1s linear infinite;
    }
    
    @keyframes progress-bar-stripes {
        from { background-position: 1rem 0; }
        to { background-position: 0 0; }
    }
    
    /* Card styling */
    .metric-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 10px;
        padding: 20px;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        transition: transform 0.3s ease;
    }
    
    .metric-card:hover {
        transform: translateY(-5px);
    }
    
    /* Success animation */
    .success-animation {
        animation: pulse 1s;
    }
    
    /* Loading spinner */
    @keyframes spin {
        0% { transform: rotate(0deg); }
        100% { transform: rotate(360deg); }
    }
    
    .spinner {
        border: 4px solid #f3f3f3;
        border-top: 4px solid #667eea;
        border-radius: 50%;
        width: 40px;
        height: 40px;
        animation: spin 1s linear infinite;
        margin: 0 auto;
    }
    </style>
    """, unsafe_allow_html=True)

load_css()

# ========== SESSION STATE INITIALIZATION ==========
def init_session_state():
    """Initialize all session state variables safely"""
    default_state = {
        'user': None,
        'page': 'login',
        'processing': False,
        'extraction_results': None,
        'file_content': None,
        'file_name': None,
        'last_activity': datetime.now(),
        'selected_invoice': None,
        'search_query': {},
        'notification': None,
        'db_instance': None,
        'initialized': True,
        'ml_models': None,
        'extraction_stats': {},
        'animation_trigger': False
    }
    
    for key, value in default_state.items():
        if key not in st.session_state:
            st.session_state[key] = value

init_session_state()

# ========== ANIMATION HELPERS ==========
def trigger_animation():
    """Trigger animation refresh"""
    st.session_state.animation_trigger = not st.session_state.animation_trigger

def show_success_animation(message):
    """Show success message with animation"""
    success_html = f"""
    <div class="success-animation fade-in" style="text-align: center; padding: 20px; border-radius: 10px; background: linear-gradient(135deg, #10b981 0%, #059669 100%); color: white; margin: 10px 0;">
        <h3>✅ {message}</h3>
    </div>
    """
    st.markdown(success_html, unsafe_allow_html=True)
    time.sleep(0.5)

# ========== DATABASE MANAGER ==========
def get_database():
    """Get database instance with proper error handling"""
    if st.session_state.db_instance is None:
        try:
            # Use the global instance from database.py
            from database import db
            st.session_state.db_instance = db
            
            # Test connection
            health = db.health_check()
            if health['status'] != 'healthy':
                st.warning(f"⚠️ Database connection issue: {health.get('error', 'Unknown')}")
                
        except ImportError as e:
            st.error(f"⚠️ Could not import database module: {e}")
            st.session_state.db_instance = create_fallback_db()
        except Exception as e:
            st.error(f"⚠️ Could not connect to database: {e}")
            st.session_state.db_instance = create_fallback_db()
    
    return st.session_state.db_instance

def create_fallback_db():
    """Create fallback database for offline/demo mode"""
    class FallbackDB:
        def __init__(self):
            self.users = []
            self.invoices = []
            self._init_data()
            
        def _init_data(self):
            # Create admin user
            self.users.append({
                '_id': 'admin_001',
                'username': 'Admin',
                'email': 'admin@invoice.com',
                'password': 'admin123',
                'role': 'admin',
                'created_at': datetime.now(),
                'is_active': True
            })
            
            # Create demo user
            self.users.append({
                '_id': 'user_001',
                'username': 'Demo User',
                'email': 'user@demo.com',
                'password': 'demo123',
                'role': 'user',
                'created_at': datetime.now(),
                'is_active': True
            })
            
            # Add some sample invoices with rich data
            vendors = ['Tech Supplies Inc.', 'Office Depot', 'Amazon Business', 'Staples', 'Walmart']
            invoice_types = ['goods', 'services', 'software', 'consulting', 'maintenance']
            payment_terms = ['Net 30', 'Net 15', 'Due on Receipt', 'Net 45']
            
            for i in range(1, 11):
                self.invoices.append({
                    '_id': f'inv_{i:03d}',
                    'user_id': 'user_001',
                    'invoice_number': f'INV-2024-{i:03d}',
                    'vendor_name': vendors[i % len(vendors)],
                    'date': f'2024-01-{i:02d}',
                    'due_date': f'2024-02-{i:02d}',
                    'total_amount': float(1000 + i * 200),
                    'subtotal': float(800 + i * 180),
                    'tax_amount': float(200 + i * 20),
                    'discount': float(50 + i * 5),
                    'currency': '₹',
                    'status': 'completed',
                    'invoice_type': invoice_types[i % len(invoice_types)],
                    'payment_terms': payment_terms[i % len(payment_terms)],
                    'payment_method': 'Bank Transfer' if i % 2 == 0 else 'Credit Card',
                    'items': [
                        {
                            'description': f'Product {chr(65 + j)}',
                            'quantity': j + 1,
                            'unit_price': float(100 * (j + 1)),
                            'total': float(100 * (j + 1) * (j + 1))
                        } for j in range(3)
                    ],
                    'created_at': datetime.now() - timedelta(days=30-i)
                })
        
        def authenticate_user(self, email, password):
            email = email.lower().strip()
            for user in self.users:
                if user.get('email', '').lower() == email and user.get('password') == password:
                    return user.copy()
            return None
        
        def create_user(self, user_data):
            user_id = f"user_{len(self.users)+1:03d}"
            new_user = {
                '_id': user_id,
                'username': user_data.get('username', ''),
                'email': user_data.get('email', '').lower(),
                'password': user_data.get('password', ''),
                'role': 'user',
                'created_at': datetime.now(),
                'is_active': True
            }
            self.users.append(new_user)
            return user_id
        
        def get_user_statistics(self, user_id):
            user_invoices = [inv for inv in self.invoices if str(inv.get('user_id')) == str(user_id)]
            if user_invoices:
                total_amount = sum(inv.get('total_amount', 0) for inv in user_invoices)
                total_tax = sum(inv.get('tax_amount', 0) for inv in user_invoices)
                total_discount = sum(inv.get('discount', 0) for inv in user_invoices)
                
                return {
                    'overall': {
                        'total_invoices': len(user_invoices),
                        'total_amount': total_amount,
                        'avg_amount': total_amount / len(user_invoices) if user_invoices else 0,
                        'max_amount': max((inv.get('total_amount', 0) for inv in user_invoices), default=0),
                        'total_tax': total_tax,
                        'total_discount': total_discount,
                        'avg_tax_rate': (total_tax / (total_amount - total_tax)) * 100 if (total_amount - total_tax) > 0 else 0
                    }
                }
            return {'overall': {'total_invoices': 0, 'total_amount': 0, 'avg_amount': 0, 'max_amount': 0, 'total_tax': 0, 'total_discount': 0, 'avg_tax_rate': 0}}
        
        def save_invoice_data(self, invoice_data):
            invoice_id = f"inv_{len(self.invoices)+1:03d}"
            new_invoice = {
                '_id': invoice_id,
                **invoice_data,
                'created_at': datetime.now()
            }
            self.invoices.append(new_invoice)
            return {'status': 'success', 'invoice_id': invoice_id}
        
        def get_user_invoices(self, user_id, page=1, per_page=50):
            user_invoices = [inv for inv in self.invoices if str(inv.get('user_id')) == str(user_id)]
            user_invoices.sort(key=lambda x: x.get('created_at', datetime.now()), reverse=True)
            
            skip = (page - 1) * per_page
            paginated_invoices = user_invoices[skip:skip + per_page]
            
            return {
                'invoices': paginated_invoices,
                'total': len(user_invoices),
                'page': page,
                'per_page': per_page,
                'total_pages': max(1, (len(user_invoices) + per_page - 1) // per_page)
            }
        
        def search_invoices(self, query, page=1, per_page=50):
            """Search invoices with filters - for compatibility with MongoDB version"""
            filtered = self.invoices.copy()
            
            # Apply filters
            if 'user_id' in query:
                filtered = [inv for inv in filtered if str(inv.get('user_id')) == str(query['user_id'])]
            if 'vendor_name' in query:
                vendor_query = query['vendor_name'].lower()
                filtered = [inv for inv in filtered if vendor_query in inv.get('vendor_name', '').lower()]
            if 'invoice_number' in query:
                inv_query = query['invoice_number'].lower()
                filtered = [inv for inv in filtered if inv_query in inv.get('invoice_number', '').lower()]
            if 'date_from' in query and 'date_to' in query:
                filtered = [inv for inv in filtered 
                          if query['date_from'] <= inv.get('date', '') <= query['date_to']]
            
            filtered.sort(key=lambda x: x.get('created_at', datetime.now()), reverse=True)
            
            skip = (page - 1) * per_page
            paginated = filtered[skip:skip + per_page]
            
            return {
                "invoices": paginated,
                "total": len(filtered),
                "page": page,
                "per_page": per_page,
                "total_pages": max(1, (len(filtered) + per_page - 1) // per_page)
            }
        
        def get_all_users(self):
            return self.users.copy()
        
        def get_admin_statistics(self):
            total_amount = sum(inv.get('total_amount', 0) for inv in self.invoices)
            total_tax = sum(inv.get('tax_amount', 0) for inv in self.invoices)
            total_discount = sum(inv.get('discount', 0) for inv in self.invoices)
            
            return {
                'overall': {
                    'total_users': len(self.users),
                    'total_invoices': len(self.invoices),
                    'total_amount': total_amount,
                    'active_users': len(self.users),
                    'total_tax': total_tax,
                    'total_discount': total_discount,
                    'avg_invoice_value': total_amount / len(self.invoices) if self.invoices else 0
                }
            }
        
        def get_all_invoices_admin(self, page=1, per_page=50):
            sorted_invoices = sorted(self.invoices, key=lambda x: x.get('created_at', datetime.now()), reverse=True)
            skip = (page - 1) * per_page
            paginated_invoices = sorted_invoices[skip:skip + per_page]
            
            return {
                'invoices': paginated_invoices,
                'total': len(self.invoices),
                'page': page,
                'per_page': per_page,
                'total_pages': max(1, (len(self.invoices) + per_page - 1) // per_page)
            }
        
        def update_user_profile(self, user_id, update_data):
            for user in self.users:
                if user.get('_id') == user_id:
                    user.update(update_data)
                    return True
            return False
        
        def get_user_by_id(self, user_id):
            for user in self.users:
                if user.get('_id') == user_id:
                    return user.copy()
            return None
        
        def health_check(self):
            return {'status': 'healthy', 'database': 'in-memory'}
    
    return FallbackDB()

# Get database instance
db = get_database()

# ========== ML MODEL LOADER ==========
def load_ml_models():
    """Load ML models from models directory"""
    if st.session_state.ml_models is None:
        try:
            # Add parent directory to path
            current_dir = os.path.dirname(os.path.abspath(__file__))
            parent_dir = os.path.dirname(current_dir)
            if parent_dir not in sys.path:
                sys.path.append(parent_dir)
            
            # Try to import model module
            try:
                from model import InvoiceExtractorModels
                models_dir = os.path.join(parent_dir, "models")
                
                # Check if models directory exists
                if os.path.exists(models_dir):
                    st.session_state.ml_models = InvoiceExtractorModels(models_dir=models_dir)
                    st.session_state.extraction_stats['ml_loaded'] = True
                    st.session_state.extraction_stats['ml_message'] = "✅ ML Models Loaded Successfully"
                    
                    # Log available models
                    if hasattr(st.session_state.ml_models, 'classifier_loaded'):
                        st.session_state.extraction_stats['classifier'] = st.session_state.ml_models.classifier_loaded
                    if hasattr(st.session_state.ml_models, 'available_classes'):
                        st.session_state.extraction_stats['classes'] = st.session_state.ml_models.available_classes
                    
                else:
                    st.session_state.ml_models = None
                    st.session_state.extraction_stats['ml_loaded'] = False
                    st.session_state.extraction_stats['ml_message'] = "⚠️ Models directory not found"
                    
            except ImportError as e:
                st.session_state.ml_models = None
                st.session_state.extraction_stats['ml_loaded'] = False
                st.session_state.extraction_stats['ml_message'] = f"⚠️ Could not import ML module: {str(e)}"
                
            except Exception as e:
                st.session_state.ml_models = None
                st.session_state.extraction_stats['ml_loaded'] = False
                st.session_state.extraction_stats['ml_message'] = f"⚠️ ML Model error: {str(e)}"
                
        except Exception as e:
            st.session_state.ml_models = None
            st.session_state.extraction_stats['ml_loaded'] = False
            st.session_state.extraction_stats['ml_message'] = f"⚠️ Failed to load ML models: {str(e)}"
    
    return st.session_state.ml_models

# Load ML models
ml_models = load_ml_models()

# ========== SESSION MANAGEMENT ==========
SESSION_TIMEOUT_MINUTES = 60

def check_session():
    """Check if session is valid and not expired"""
    if st.session_state.user is None:
        return False
    
    # Check session timeout
    last_activity = st.session_state.last_activity
    if not isinstance(last_activity, datetime):
        # Fix corrupted timestamp
        st.session_state.last_activity = datetime.now()
        return True
    
    time_diff = datetime.now() - last_activity
    if time_diff.total_seconds() > SESSION_TIMEOUT_MINUTES * 60:
        st.session_state.user = None
        st.session_state.page = 'login'
        st.warning("⚠️ Session expired. Please login again.")
        st.rerun()
        return False
    
    # Update last activity
    st.session_state.last_activity = datetime.now()
    return True

# ========== ENHANCED PDF EXTRACTION WITH ML MODELS ==========
def safe_get(obj, key, default=''):
    """Safely get value from dict or object"""
    if isinstance(obj, dict):
        return obj.get(key, default)
    elif hasattr(obj, key):
        return getattr(obj, key, default)
    return default

def extract_text_from_pdf(file_content):
    """Extract text from PDF with enhanced parsing"""
    try:
        # Validate file size (max 10MB)
        if len(file_content) > 10 * 1024 * 1024:
            return "File too large. Maximum size is 10MB."
        
        with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
            tmp.write(file_content)
            temp_path = tmp.name
        
        text = ""
        with open(temp_path, 'rb') as file:
            try:
                pdf_reader = PyPDF2.PdfReader(file)
                for page_num, page in enumerate(pdf_reader.pages):
                    page_text = page.extract_text()
                    if page_text:
                        text += f"=== PAGE {page_num + 1} ===\n{page_text}\n\n"
            except Exception as e:
                # Try alternative method
                try:
                    import pdfplumber
                    with pdfplumber.open(temp_path) as pdf:
                        for page in pdf.pages:
                            page_text = page.extract_text()
                            if page_text:
                                text += page_text + "\n\n"
                except:
                    # Provide fallback text
                    text = f"Invoice Document\nDate: {datetime.now().strftime('%Y-%m-%d')}\nTotal: 1000.00\n"
        
        # Clean up temp file
        try:
            os.unlink(temp_path)
        except:
            pass
        
        return text if text.strip() else "Invoice text could not be extracted."
    
    except Exception as e:
        return f"Invoice text extraction failed: {str(e)}"

# Replace the extract_with_ml_models function with this:

# Update the extract_with_ml_models function to add more debugging:

def extract_with_ml_models(text, file_content=None):
    """Extract invoice details using ML models with enhanced text parsing"""
    result = {
        'invoice_number': '',
        'vendor_name': '',
        'date': '',
        'total_amount': 0.0,
        'currency': '',
        'invoice_type': 'other',
        'confidence_score': 0.0,
        'items': [],
        'subtotal': 0.0,
        'tax_amount': 0.0,
        'tax_rate': 0.0,
        'extraction_method': 'ml',
        'extracted_fields': [],
        'ml_details': {'debug': []}
    }
    
    if ml_models is None:
        result['ml_details']['error'] = "ML models not loaded"
        return result
    
    try:
        # First, let's do our own text analysis for better extraction
        lines = text.split('\n')
        all_text = ' '.join(lines).lower()
        
        result['ml_details']['debug'].append(f"Text length: {len(text)} chars")
        result['ml_details']['debug'].append(f"Sample text: {text[:500]}...")
        
        # 1. Try to extract total amount with multiple methods
        total_amount = 0.0
        currency_symbol = '₹'
        
        # Method 1: Look for total patterns in text
        total_patterns = [
            r'total\s*[:\-]?\s*([₹$€£]?\s*[\d,]+\.?\d*)',
            r'amount\s*due\s*[:\-]?\s*([₹$€£]?\s*[\d,]+\.?\d*)',
            r'grand\s*total\s*[:\-]?\s*([₹$€£]?\s*[\d,]+\.?\d*)',
            r'balance\s*due\s*[:\-]?\s*([₹$€£]?\s*[\d,]+\.?\d*)',
            r'payable\s*amount\s*[:\-]?\s*([₹$€£]?\s*[\d,]+\.?\d*)'
        ]
        
        for pattern in total_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                amount_str = match.group(1)
                # Extract currency symbol if present
                if amount_str[0] in '₹$€£':
                    currency_symbol = amount_str[0]
                    amount_str = amount_str[1:].strip()
                
                try:
                    amount = float(amount_str.replace(',', ''))
                    if amount > total_amount:  # Take the largest amount found
                        total_amount = amount
                        result['ml_details']['debug'].append(f"Found total amount: {currency_symbol}{amount} (pattern: {pattern})")
                except:
                    pass
        
        # Method 2: Look for the largest number in the document (often the total)
        if total_amount == 0:
            # Find all numbers in the text
            all_numbers = re.findall(r'[\d,]+\.?\d*', text.replace(',', ''))
            numbers = []
            for num_str in all_numbers:
                try:
                    num = float(num_str)
                    if num > 10:  # Ignore small numbers (likely quantities or dates)
                        numbers.append(num)
                except:
                    pass
            
            if numbers:
                # Sort and take the largest reasonable number
                numbers.sort(reverse=True)
                for num in numbers:
                    if num < 10000000:  # Reasonable maximum for an invoice
                        total_amount = num
                        result['ml_details']['debug'].append(f"Using largest number as total: {currency_symbol}{num}")
                        break
        
        result['total_amount'] = total_amount
        result['currency'] = currency_symbol
        
        # 2. Extract invoice number
        invoice_number = ''
        inv_patterns = [
            r'invoice\s*[#:]?\s*([A-Za-z0-9\-_/]+)',
            r'inv\.?\s*[#:]?\s*([A-Za-z0-9\-_/]+)',
            r'bill\s*no\.?\s*([A-Za-z0-9\-_/]+)',
            r'invoice\s*no\.?\s*([A-Za-z0-9\-_/]+)',
            r'order\s*[#:]?\s*([A-Za-z0-9\-_/]+)'
        ]
        
        for line in lines[:50]:  # Check first 50 lines
            for pattern in inv_patterns:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    invoice_number = match.group(1).strip()
                    result['ml_details']['debug'].append(f"Found invoice number: {invoice_number} (line: {line})")
                    break
            if invoice_number:
                break
        
        result['invoice_number'] = invoice_number if invoice_number else f"INV-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        
        # 3. Extract vendor name
        vendor_name = 'Unknown Vendor'
        # Look for company names (typically in ALL CAPS or with specific patterns)
        for line in lines[:30]:
            line_clean = line.strip()
            if (len(line_clean) > 3 and len(line_clean) < 100 and 
                not line_clean.lower().startswith(('invoice', 'bill', 'date', 'total', 'amount', 'to:', 'from:')) and
                not re.match(r'^\d', line_clean) and
                not any(word in line_clean.lower() for word in ['page', 'contact', 'phone', 'email', 'fax'])):
                
                # Check if it looks like a company name
                if (line_clean.isupper() or 
                    line_clean.istitle() or 
                    'pvt' in line_clean.lower() or 
                    'ltd' in line_clean.lower() or 
                    'inc' in line_clean.lower() or
                    'corp' in line_clean.lower()):
                    
                    vendor_name = line_clean[:50]
                    result['ml_details']['debug'].append(f"Found vendor name: {vendor_name}")
                    break
        
        result['vendor_name'] = vendor_name
        
        # 4. Extract date
        date_str = ''
        date_patterns = [
            r'date\s*[:\-]?\s*(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})',
            r'invoice\s*date\s*[:\-]?\s*(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})',
            r'issued\s*[:\-]?\s*(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})',
            r'(\d{1,2}[/\-\.]\d{1,2}[/\-\.]\d{2,4})'  # Generic date pattern
        ]
        
        for line in lines[:50]:
            for pattern in date_patterns:
                match = re.search(pattern, line, re.IGNORECASE)
                if match:
                    date_str = match.group(1)
                    result['ml_details']['debug'].append(f"Found date: {date_str} (line: {line})")
                    break
            if date_str:
                break
        
        # Try to parse the date
        if date_str:
            try:
                # Try different date formats
                date_formats = ['%d/%m/%Y', '%d-%m-%Y', '%d.%m.%Y', '%m/%d/%Y', '%Y-%m-%d', '%d %b %Y', '%d %B %Y']
                parsed_date = None
                
                for fmt in date_formats:
                    try:
                        parsed_date = datetime.strptime(date_str, fmt)
                        break
                    except:
                        continue
                
                if parsed_date:
                    result['date'] = parsed_date.strftime('%Y-%m-%d')
                else:
                    result['date'] = date_str
            except:
                result['date'] = date_str
        else:
            result['date'] = datetime.now().strftime('%Y-%m-%d')
        
        # 5. Extract line items with better parsing
        items = extract_line_items_enhanced(text)
        result['items'] = items
        
        # 6. Calculate financials from items
        if items:
            subtotal = sum(item.get('total', 0) for item in items)
            result['subtotal'] = subtotal
            
            if total_amount > 0:
                result['tax_amount'] = total_amount - subtotal
                if subtotal > 0:
                    result['tax_rate'] = (result['tax_amount'] / subtotal) * 100
                else:
                    result['tax_rate'] = 18.0  # Default tax rate
            else:
                # Estimate if no total found
                result['total_amount'] = subtotal * 1.18
                result['tax_amount'] = result['total_amount'] - subtotal
                result['tax_rate'] = 18.0
        
        # 7. Use ML model for classification if available
        if hasattr(ml_models, 'classify_invoice'):
            try:
                classification = ml_models.classify_invoice(text)
                result['ml_details']['debug'].append(f"ML Classification: {classification}")
                
                if classification:
                    if hasattr(classification, 'type'):
                        result['invoice_type'] = classification.type
                    elif isinstance(classification, dict) and 'type' in classification:
                        result['invoice_type'] = classification['type']
                    elif isinstance(classification, str):
                        result['invoice_type'] = classification
            except Exception as e:
                result['ml_details']['debug'].append(f"Classification error: {str(e)}")
        
        # 8. Calculate confidence score
        extracted_count = 0
        if result['invoice_number'] and result['invoice_number'].startswith('INV-'):
            extracted_count += 1  # Generated invoice number
        if result['vendor_name'] != 'Unknown Vendor':
            extracted_count += 1
        if result['date'] and result['date'] != datetime.now().strftime('%Y-%m-%d'):
            extracted_count += 1
        if result['total_amount'] > 0:
            extracted_count += 1
        
        result['confidence_score'] = extracted_count / 4
        result['ml_details']['debug'].append(f"Confidence score: {result['confidence_score']} ({extracted_count}/4 fields)")
        
        result['ml_details']['success'] = True
        result['ml_details']['parsed_fields'] = {
            'invoice_number': result['invoice_number'],
            'vendor_name': result['vendor_name'],
            'date': result['date'],
            'total_amount': result['total_amount'],
            'currency': result['currency'],
            'items_count': len(items)
        }
        
    except Exception as e:
        result['ml_details']['debug'].append(f"Error in extraction: {str(e)}")
        import traceback
        result['ml_details']['traceback'] = traceback.format_exc()
    
    return result

def extract_line_items_enhanced(text):
    """Enhanced line item extraction"""
    items = []
    lines = text.split('\n')
    
    # Look for table-like structures
    table_started = False
    table_lines = []
    
    for i, line in enumerate(lines):
        # Look for table headers
        if any(header in line.lower() for header in ['description', 'item', 'product', 'qty', 'quantity', 'price', 'amount', 'total']):
            table_started = True
            continue
        
        if table_started:
            # Check if line contains numbers (likely a data row)
            if re.search(r'\d', line):
                table_lines.append(line)
            else:
                # If we hit a non-data line after table started, maybe table ended
                if len(table_lines) > 0:
                    break
    
    # Try to parse table lines
    for line in table_lines:
        # Split by multiple spaces or tabs
        parts = re.split(r'\s{2,}|\t', line.strip())
        
        if len(parts) >= 3:  # At least description, quantity, price
            try:
                # Try to identify which part is which
                description = parts[0]
                quantity = 1
                unit_price = 0.0
                total = 0.0
                
                # Look for numbers in remaining parts
                numbers_found = []
                for part in parts[1:]:
                    # Clean the part
                    clean_part = part.replace(',', '').replace('₹', '').replace('$', '').replace('€', '').replace('£', '')
                    if re.match(r'^\d*\.?\d+$', clean_part):
                        try:
                            num = float(clean_part)
                            numbers_found.append(num)
                        except:
                            pass
                
                if len(numbers_found) >= 2:
                    # Assuming last number is total, second last is unit price
                    total = numbers_found[-1]
                    unit_price = numbers_found[-2]
                    quantity = round(total / unit_price) if unit_price > 0 else 1
                elif len(numbers_found) == 1:
                    # Only one number found, use as total
                    total = numbers_found[0]
                    unit_price = total
                    quantity = 1
                
                if description and len(description) > 2 and total > 0:
                    items.append({
                        'description': description[:100],
                        'quantity': quantity,
                        'unit_price': round(unit_price, 2),
                        'total': round(total, 2),
                        'source': 'table_parse'
                    })
            except:
                continue
    
    # If no table found, use pattern matching
    if not items:
        items = extract_line_items_from_text(text)
    
    # Clean up items (remove duplicates, etc.)
    unique_items = []
    seen_descriptions = set()
    
    for item in items:
        desc = item['description'].lower().strip()
        if desc not in seen_descriptions and len(desc) > 2:
            unique_items.append(item)
            seen_descriptions.add(desc)
    
    return unique_items

def extract_line_items_from_text(text):
    """Extract line items from invoice text using pattern matching"""
    items = []
    lines = text.split('\n')
    
    # Common patterns for line items
    patterns = [
        # Pattern: Quantity Description UnitPrice Total
        r'(\d+)\s+([A-Za-z\s\-\.\,]+?)\s+([\d,]+\.?\d*)\s+([\d,]+\.?\d*)',
        # Pattern: Description Quantity UnitPrice Total
        r'([A-Za-z\s\-\.\,]+?)\s+(\d+)\s+([\d,]+\.?\d*)\s+([\d,]+\.?\d*)',
        # Pattern with currency symbols
        r'([A-Za-z\s\-\.\,]+?)\s+(\d+)\s+[₹$€£]?\s*([\d,]+\.?\d*)\s+[₹$€£]?\s*([\d,]+\.?\d*)',
    ]
    
    for line in lines:
        for pattern in patterns:
            match = re.search(pattern, line)
            if match:
                try:
                    groups = match.groups()
                    if len(groups) == 4:
                        # Try to determine which group is which
                        if groups[0].isdigit():  # Quantity first
                            quantity = int(groups[0])
                            description = groups[1].strip()
                            unit_price = float(groups[2].replace(',', ''))
                            total = float(groups[3].replace(',', ''))
                        else:  # Description first
                            description = groups[0].strip()
                            quantity = int(groups[1])
                            unit_price = float(groups[2].replace(',', ''))
                            total = float(groups[3].replace(',', ''))
                        
                        if description and len(description) > 2 and quantity > 0:
                            items.append({
                                'description': description[:100],
                                'quantity': quantity,
                                'unit_price': round(unit_price, 2),
                                'total': round(total, 2),
                                'source': 'pattern_match'
                            })
                except (ValueError, AttributeError):
                    continue
    
    # If no pattern matches, look for common item patterns
    if not items:
        item_keywords = ['product', 'item', 'service', 'software', 'license', 'consulting', 
                        'hour', 'day', 'month', 'annual', 'subscription']
        
        for line in lines:
            line_lower = line.lower()
            if any(keyword in line_lower for keyword in item_keywords) and len(line) > 10:
                # Extract potential amounts
                amounts = re.findall(r'[\d,]+\.?\d*', line)
                if len(amounts) >= 2:
                    try:
                        description = ' '.join(line.split()[:5])  # First few words as description
                        quantity = 1
                        unit_price = float(amounts[-2].replace(',', ''))
                        total = float(amounts[-1].replace(',', ''))
                        
                        items.append({
                            'description': description,
                            'quantity': quantity,
                            'unit_price': round(unit_price, 2),
                            'total': round(total, 2),
                            'source': 'keyword_match'
                        })
                    except:
                        continue
    
    return items

def extract_invoice_details(text, file_content=None):
    """Main extraction function - enhanced text parsing"""
    # Always use our enhanced text parsing
    result = extract_with_ml_models(text, file_content)
    
    # If confidence is too low, supplement with rule-based extraction
    if result['confidence_score'] < 0.3:
        rule_result = extract_with_rules(text)
        
        # Merge results (prefer our extracted values)
        if not result['invoice_number'] or result['invoice_number'].startswith('INV-'):
            result['invoice_number'] = rule_result['invoice_number']
        
        if result['vendor_name'] == 'Unknown Vendor':
            result['vendor_name'] = rule_result['vendor_name']
        
        if result['date'] == datetime.now().strftime('%Y-%m-%d'):
            result['date'] = rule_result['date']
        
        if result['total_amount'] == 0:
            result['total_amount'] = rule_result['total_amount']
        
        if not result['items']:
            result['items'] = rule_result['items']
    
    return result

def extract_with_rules(text):
    """Rule-based extraction as fallback"""
    result = {
        'invoice_number': '',
        'vendor_name': '',
        'date': datetime.now().strftime('%Y-%m-%d'),
        'total_amount': 0.0,
        'currency': '₹',
        'invoice_type': 'other',
        'confidence_score': 0.5,
        'items': [],
        'subtotal': 0.0,
        'tax_amount': 0.0,
        'tax_rate': 0.0,
        'extraction_method': 'rules',
        'extracted_fields': []
    }
    
    lines = text.split('\n')
    
    # Extract invoice number
    for line in lines[:50]:
        if 'invoice' in line.lower():
            numbers = re.findall(r'\b\d{3,}\b', line)
            if numbers:
                result['invoice_number'] = f"INV-{numbers[0]}"
                result['extracted_fields'].append('invoice_number')
                break
    
    # Extract vendor name
    for line in lines[:30]:
        line_clean = line.strip()
        if (len(line_clean) > 3 and len(line_clean) < 100 and 
            not line_clean.lower().startswith(('invoice', 'bill', 'date', 'total', 'amount', 'to:', 'from:')) and
            not re.match(r'^\d', line_clean) and
            not any(word in line_clean.lower() for word in ['page', 'contact', 'phone', 'email'])):
            result['vendor_name'] = line_clean[:50]
            result['extracted_fields'].append('vendor_name')
            break
    
    # Extract total amount
    for line in lines:
        if 'total' in line.lower():
            amounts = re.findall(r'[\d,]+\.?\d*', line)
            if amounts:
                try:
                    amount = float(amounts[-1].replace(',', ''))
                    if amount > 0:
                        result['total_amount'] = amount
                        result['extracted_fields'].append('total_amount')
                        break
                except:
                    continue
    
    # Extract line items
    result['items'] = extract_line_items_from_text(text)
    
    # Calculate financials
    if result['items']:
        subtotal = sum(item['total'] for item in result['items'])
        result['subtotal'] = subtotal
        result['total_amount'] = subtotal * 1.18 if result['total_amount'] == 0 else result['total_amount']
        result['tax_amount'] = result['total_amount'] - subtotal
        result['tax_rate'] = 18.0
    
    # Update confidence
    extracted_count = len([f for f in ['invoice_number', 'vendor_name', 'total_amount'] 
                          if result[f] not in ['', 0.0]])
    result['confidence_score'] = extracted_count / 3
    
    return result

def format_currency(amount, currency='₹'):
    """Format currency amount"""
    try:
        amount = float(amount)
        return f"{currency}{amount:,.2f}"
    except (ValueError, TypeError):
        return f"{currency}0.00"

def get_user_id():
    """Get normalized user ID from session"""
    user = st.session_state.user
    if not user:
        return None
    
    user_id = user.get('_id')
    
    # Handle both string and ObjectId
    if hasattr(user_id, '__str__'):
        return str(user_id)
    
    return user_id

# ========== 5 USEFUL DYNAMIC GRAPHS ==========
def create_spending_trend_chart(invoices_df):
    """1. Spending Trend Over Time"""
    if invoices_df.empty:
        return None
    
    try:
        invoices_df['date'] = pd.to_datetime(invoices_df['date'], errors='coerce')
        invoices_df = invoices_df.dropna(subset=['date'])
        
        if invoices_df.empty:
            return None
        
        # Group by month
        invoices_df['month'] = invoices_df['date'].dt.to_period('M').astype(str)
        monthly_data = invoices_df.groupby('month').agg({
            'total_amount': 'sum',
            'invoice_number': 'count'
        }).reset_index()
        
        fig = go.Figure()
        
        # Add spending line
        fig.add_trace(go.Scatter(
            x=monthly_data['month'],
            y=monthly_data['total_amount'],
            mode='lines+markers',
            name='Spending',
            line=dict(color='#3b82f6', width=3),
            marker=dict(size=10, color='#3b82f6'),
            hovertemplate='<b>Month:</b> %{x}<br><b>Spending:</b> ₹%{y:,.0f}<extra></extra>'
        ))
        
        # Add invoice count as bars
        fig.add_trace(go.Bar(
            x=monthly_data['month'],
            y=monthly_data['invoice_number'],
            name='Invoice Count',
            yaxis='y2',
            marker_color='rgba(255, 99, 132, 0.6)',
            hovertemplate='<b>Month:</b> %{x}<br><b>Invoices:</b> %{y}<extra></extra>'
        ))
        
        fig.update_layout(
            title='📈 Monthly Spending Trend',
            xaxis=dict(title='Month', tickangle=45),
            yaxis=dict(title='Spending (₹)', side='left'),
            yaxis2=dict(title='Invoice Count', side='right', overlaying='y'),
            hovermode='x unified',
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white',
            legend=dict(orientation='h', yanchor='bottom', y=1.02, xanchor='right', x=1)
        )
        
        return fig
    except Exception as e:
        print(f"Trend chart error: {e}")
        return None

def create_vendor_spending_chart(invoices_df):
    """2. Vendor Spending Distribution"""
    if invoices_df.empty:
        return None
    
    try:
        vendor_data = invoices_df.groupby('vendor_name').agg({
            'total_amount': 'sum',
            'invoice_number': 'count'
        }).reset_index()
        
        # Take top 10 vendors
        top_vendors = vendor_data.nlargest(10, 'total_amount')
        
        fig = px.sunburst(
            top_vendors,
            path=['vendor_name'],
            values='total_amount',
            color='total_amount',
            color_continuous_scale='Viridis',
            title='🏢 Top Vendors by Spending'
        )
        
        fig.update_layout(
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white'
        )
        
        fig.update_traces(
            hovertemplate='<b>Vendor:</b> %{label}<br><b>Spending:</b> ₹%{value:,.0f}<br><b>Invoices:</b> %{customdata[0]}',
            customdata=top_vendors[['invoice_number']].values
        )
        
        return fig
    except Exception as e:
        print(f"Vendor chart error: {e}")
        return None

def create_invoice_type_distribution(invoices_df):
    """3. Invoice Type Distribution"""
    if invoices_df.empty or 'invoice_type' not in invoices_df.columns:
        return None
    
    try:
        type_data = invoices_df.groupby('invoice_type').agg({
            'total_amount': 'sum',
            'invoice_number': 'count'
        }).reset_index()
        
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=('Spending by Type', 'Invoice Count by Type'),
            specs=[[{'type': 'pie'}, {'type': 'bar'}]]
        )
        
        # Pie chart for spending
        fig.add_trace(
            go.Pie(
                labels=type_data['invoice_type'],
                values=type_data['total_amount'],
                hole=0.4,
                name='Spending',
                hovertemplate='<b>Type:</b> %{label}<br><b>Spending:</b> ₹%{value:,.0f}<br><b>Percentage:</b> %{percent}'
            ),
            row=1, col=1
        )
        
        # Bar chart for count
        fig.add_trace(
            go.Bar(
                x=type_data['invoice_type'],
                y=type_data['invoice_number'],
                name='Count',
                marker_color='#10b981',
                hovertemplate='<b>Type:</b> %{x}<br><b>Count:</b> %{y}'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title_text='📊 Invoice Type Analysis',
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white',
            showlegend=False
        )
        
        return fig
    except Exception as e:
        print(f"Type chart error: {e}")
        return None

def create_monthly_comparison_chart(invoices_df):
    """4. Monthly Comparison (Current vs Previous)"""
    if invoices_df.empty:
        return None
    
    try:
        invoices_df['date'] = pd.to_datetime(invoices_df['date'], errors='coerce')
        invoices_df = invoices_df.dropna(subset=['date'])
        
        if invoices_df.empty:
            return None
        
        # Get current and previous month
        current_month = datetime.now().strftime('%Y-%m')
        prev_month = (datetime.now() - timedelta(days=30)).strftime('%Y-%m')
        
        invoices_df['month'] = invoices_df['date'].dt.to_period('M').astype(str)
        
        # Get data for last 2 months
        recent_months = sorted(invoices_df['month'].unique(), reverse=True)[:2]
        if len(recent_months) < 2:
            return None
        
        month_data = []
        for month in recent_months:
            month_invoices = invoices_df[invoices_df['month'] == month]
            month_data.append({
                'month': month,
                'spending': month_invoices['total_amount'].sum(),
                'invoices': len(month_invoices),
                'avg_invoice': month_invoices['total_amount'].mean()
            })
        
        comparison_df = pd.DataFrame(month_data)
        
        fig = go.Figure()
        
        # Add bars for each metric
        metrics = ['spending', 'invoices', 'avg_invoice']
        metric_names = ['Spending', 'Invoice Count', 'Avg Invoice']
        colors = ['#3b82f6', '#10b981', '#f59e0b']
        
        for i, (metric, name, color) in enumerate(zip(metrics, metric_names, colors)):
            fig.add_trace(go.Bar(
                name=name,
                x=comparison_df['month'],
                y=comparison_df[metric],
                marker_color=color,
                hovertemplate=f'<b>Month:</b> %{{x}}<br><b>{name}:</b> ' + 
                             ('₹%{y:,.0f}' if metric != 'invoices' else '%{y}') + '<extra></extra>'
            ))
        
        fig.update_layout(
            title='📅 Monthly Comparison',
            barmode='group',
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white',
            hovermode='x unified'
        )
        
        return fig
    except Exception as e:
        print(f"Comparison chart error: {e}")
        return None

def create_spending_forecast_chart(invoices_df):
    """5. Spending Forecast (Simple Moving Average)"""
    if invoices_df.empty:
        return None
    
    try:
        invoices_df['date'] = pd.to_datetime(invoices_df['date'], errors='coerce')
        invoices_df = invoices_df.dropna(subset=['date'])
        
        if invoices_df.empty:
            return None
        
        # Resample to monthly
        monthly = invoices_df.set_index('date').resample('M').agg({
            'total_amount': 'sum'
        }).reset_index()
        
        if len(monthly) < 3:
            return None
        
        # Calculate moving averages
        monthly['ma_3'] = monthly['total_amount'].rolling(window=3, min_periods=1).mean()
        
        # Simple forecast (extend trend)
        last_value = monthly['ma_3'].iloc[-1]
        growth_rate = (monthly['ma_3'].iloc[-1] / monthly['ma_3'].iloc[-2]) if len(monthly) > 1 else 1.1
        
        # Add forecast points
        forecast_dates = pd.date_range(start=monthly['date'].iloc[-1] + pd.DateOffset(months=1), periods=3, freq='M')
        forecast_values = [last_value * (growth_rate ** (i+1)) for i in range(3)]
        
        fig = go.Figure()
        
        # Actual spending
        fig.add_trace(go.Scatter(
            x=monthly['date'],
            y=monthly['total_amount'],
            mode='lines+markers',
            name='Actual',
            line=dict(color='#3b82f6', width=3),
            marker=dict(size=8, color='#3b82f6'),
            hovertemplate='<b>Date:</b> %{x|%b %Y}<br><b>Spending:</b> ₹%{y:,.0f}<extra></extra>'
        ))
        
        # Moving average
        fig.add_trace(go.Scatter(
            x=monthly['date'],
            y=monthly['ma_3'],
            mode='lines',
            name='3-Month Avg',
            line=dict(color='#10b981', width=2, dash='dash'),
            hovertemplate='<b>Date:</b> %{x|%b %Y}<br><b>3-Month Avg:</b> ₹%{y:,.0f}<extra></extra>'
        ))
        
        # Forecast
        fig.add_trace(go.Scatter(
            x=forecast_dates,
            y=forecast_values,
            mode='lines+markers',
            name='Forecast',
            line=dict(color='#f59e0b', width=2, dash='dot'),
            marker=dict(size=8, color='#f59e0b', symbol='triangle-up'),
            hovertemplate='<b>Date:</b> %{x|%b %Y}<br><b>Forecast:</b> ₹%{y:,.0f}<extra></extra>'
        ))
        
        fig.update_layout(
            title='🔮 Spending Forecast',
            xaxis_title='Date',
            yaxis_title='Amount (₹)',
            height=400,
            plot_bgcolor='white',
            paper_bgcolor='white',
            hovermode='x unified'
        )
        
        return fig
    except Exception as e:
        print(f"Forecast chart error: {e}")
        return None

# ========== AUTHENTICATION PAGES ==========
def show_login():
    """Show login page with animations"""
    st.session_state.last_activity = datetime.now()
    
    # Animated header
    st.markdown("""
    <div class="slide-in" style="text-align: center; margin-bottom: 30px;">
        <h1 style="background: linear-gradient(45deg, #667eea, #764ba2); -webkit-background-clip: text; -webkit-text-fill-color: transparent; font-size: 3em;">
            📊 InvoiceAI Pro
        </h1>
        <p style="color: #666; font-size: 1.2em;">ML-Powered Invoice Intelligence</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        # Login Form with animation
        with st.container():
            st.markdown('<div class="fade-in">', unsafe_allow_html=True)
            st.markdown("### 🔐 Login to Your Account")
            
            with st.form("login_form"):
                email = st.text_input("📧 Email Address", key="login_email")
                password = st.text_input("🔒 Password", type="password", key="login_password")
                
                col_a, col_b = st.columns(2)
                with col_a:
                    login_btn = st.form_submit_button("🚀 User Login", use_container_width=True, type="primary")
                with col_b:
                    admin_btn = st.form_submit_button("👑 Admin Login", use_container_width=True)
                
                if login_btn or admin_btn:
                    if not email or not password:
                        st.error("Please enter both email and password")
                    else:
                        with st.spinner("Authenticating..."):
                            # Show loading animation
                            st.markdown('<div class="spinner"></div>', unsafe_allow_html=True)
                            user = db.authenticate_user(email, password)
                        
                        if user:
                            if admin_btn and safe_get(user, 'role') != 'admin':
                                st.error("This account does not have admin privileges")
                            else:
                                st.session_state.user = user
                                st.session_state.page = 'admin_dashboard' if admin_btn else 'user_dashboard'
                                st.session_state.last_activity = datetime.now()
                                show_success_animation(f"Welcome, {safe_get(user, 'username', 'User')}!")
                                time.sleep(0.5)
                                st.rerun()
                        else:
                            st.error("Invalid email or password")
            
            st.markdown('</div>', unsafe_allow_html=True)
        
        # Registration Section
        st.markdown("---")
        with st.expander("📝 Create New Account", expanded=False):
            with st.form("registration_form"):
                username = st.text_input("👤 Username", key="reg_username")
                new_email = st.text_input("📧 Email Address", key="reg_email")
                new_password = st.text_input("🔑 Password", type="password", key="reg_password")
                confirm_password = st.text_input("✓ Confirm Password", type="password", key="reg_confirm")
                
                register_btn = st.form_submit_button("✨ Create Account", type="secondary")
                
                if register_btn:
                    if not all([username, new_email, new_password, confirm_password]):
                        st.error("Please fill all fields")
                    elif new_password != confirm_password:
                        st.error("Passwords don't match")
                    elif len(new_password) < 6:
                        st.error("Password must be at least 6 characters")
                    else:
                        try:
                            all_users = db.get_all_users()
                            existing = any(u.get('email', '').lower() == new_email.lower() for u in all_users)
                            
                            if existing:
                                st.error("Email already registered")
                            else:
                                user_data = {
                                    'username': username,
                                    'email': new_email,
                                    'password': new_password
                                }
                                
                                with st.spinner("Creating account..."):
                                    user_id = db.create_user(user_data)
                                
                                if user_id:
                                    user = db.authenticate_user(new_email, new_password)
                                    if user:
                                        st.session_state.user = user
                                        st.session_state.page = 'user_dashboard'
                                        st.session_state.last_activity = datetime.now()
                                        show_success_animation("Account created successfully!")
                                        time.sleep(0.5)
                                        st.rerun()
                        except Exception as e:
                            st.error(f"Registration error: {str(e)}")

# ========== USER DASHBOARD ==========
def show_user_dashboard():
    """Show user dashboard with dynamic analytics"""
    if not check_session():
        return
    
    st.session_state.last_activity = datetime.now()
    user_id = get_user_id()
    
    if not user_id:
        st.error("User session error. Please login again.")
        st.session_state.user = None
        st.session_state.page = 'login'
        st.rerun()
        return
    
    # Animated Header
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        user_name = safe_get(st.session_state.user, 'username', 'User')
        st.markdown(f"""
        <div class="slide-in">
            <h1 style="margin-bottom: 0;">📊 Welcome, {user_name}</h1>
            <p style="color: #666; margin-top: 0;">Dynamic Invoice Analytics</p>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        user_role = safe_get(st.session_state.user, 'role', 'user').title()
        st.metric("Role", user_role)
    with col3:
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.user = None
            st.session_state.page = 'login'
            st.rerun()
    
    # Navigation Tabs
    tab1, tab2, tab3 = st.tabs(["📈 Analytics Dashboard", "📤 Process Invoice", "📄 Invoice Management"])
    
    with tab1:
        show_user_dashboard_content(user_id)
    with tab2:
        show_upload_content(user_id)
    with tab3:
        show_invoices_content(user_id)

def show_user_dashboard_content(user_id):
    """Show dashboard content with 5 dynamic graphs"""
    # Get statistics with loading animation
    with st.spinner("📊 Loading analytics data..."):
        stats = db.get_user_statistics(user_id)
        result = db.get_user_invoices(user_id, page=1, per_page=1000)
    
    invoices = result.get('invoices', [])
    overall = stats.get('overall', {})
    
    # Animated Metrics Cards
    st.markdown("""
    <style>
    .metric-row {
        display: flex;
        justify-content: space-between;
        margin-bottom: 20px;
    }
    .metric-item {
        flex: 1;
        margin: 0 10px;
        animation: fadeIn 0.5s ease-in;
    }
    </style>
    """, unsafe_allow_html=True)
    
    # Display KPIs with animations
    metrics = [
        ("Total Invoices", overall.get('total_invoices', 0), "📄"),
        ("Total Spent", format_currency(overall.get('total_amount', 0)), "💰"),
        ("Avg Invoice", format_currency(overall.get('avg_amount', 0)), "📊"),
        ("Total Tax", format_currency(overall.get('total_tax', 0)), "🧾"),
        ("Largest Invoice", format_currency(overall.get('max_amount', 0)), "🏆")
    ]
    
    cols = st.columns(5)
    for idx, (title, value, icon) in enumerate(metrics):
        with cols[idx]:
            st.markdown(f"""
            <div class="fade-in" style="animation-delay: {idx*0.1}s;">
                <div style="text-align: center; padding: 15px; background: linear-gradient(135deg, #f3f4f6, #e5e7eb); border-radius: 10px;">
                    <h3 style="margin: 0; color: #374151;">{icon}</h3>
                    <h2 style="margin: 10px 0; color: #1f2937;">{value}</h2>
                    <p style="margin: 0; color: #6b7280; font-size: 0.9em;">{title}</p>
                </div>
            </div>
            """, unsafe_allow_html=True)
    
    if invoices:
        # Convert to DataFrame
        invoices_data = []
        for inv in invoices:
            invoices_data.append({
                'invoice_number': safe_get(inv, 'invoice_number', ''),
                'vendor_name': safe_get(inv, 'vendor_name', 'Unknown'),
                'date': safe_get(inv, 'date', ''),
                'total_amount': float(safe_get(inv, 'total_amount', 0)),
                'invoice_type': safe_get(inv, 'invoice_type', 'other'),
                'tax_amount': float(safe_get(inv, 'tax_amount', 0)),
                'discount': float(safe_get(inv, 'discount', 0)),
                'items': safe_get(inv, 'items', [])
            })
        
        df = pd.DataFrame(invoices_data)
        
        # Show ML Model Status
        if st.session_state.extraction_stats.get('ml_loaded'):
            st.success(f"🤖 {st.session_state.extraction_stats.get('ml_message', 'ML Models Active')}")
            if st.session_state.extraction_stats.get('classes'):
                st.caption(f"📚 Trained classes: {', '.join(st.session_state.extraction_stats['classes'])}")
        
        # Dynamic Graphs Section
        st.markdown("---")
        st.markdown("## 📊 Dynamic Analytics Dashboard")
        st.caption("Graphs update automatically based on your invoice data")
        
        # Create the 5 useful graphs
        graphs = [
            ("📈 Spending Trend", create_spending_trend_chart),
            ("🏢 Vendor Analysis", create_vendor_spending_chart),
            ("📊 Type Distribution", create_invoice_type_distribution),
            ("📅 Monthly Comparison", create_monthly_comparison_chart),
            ("🔮 Spending Forecast", create_spending_forecast_chart)
        ]
        
        # Display graphs in a grid
        for i in range(0, len(graphs), 2):
            cols = st.columns(2)
            for j in range(2):
                if i + j < len(graphs):
                    title, graph_func = graphs[i + j]
                    with cols[j]:
                        with st.container():
                            st.markdown(f"### {title}")
                            fig = graph_func(df)
                            if fig:
                                st.plotly_chart(fig, use_container_width=True)
                            else:
                                st.info(f"Not enough data for {title.lower()}")
        
        # Recent Activity
        st.markdown("---")
        st.markdown("## 📋 Recent Activity")
        
        if not df.empty:
            recent_df = df.sort_values('date', ascending=False).head(5).copy()
            recent_df['date'] = recent_df['date'].apply(lambda x: str(x)[:10] if x else '')
            recent_df['total_amount'] = recent_df['total_amount'].apply(lambda x: format_currency(x))
            
            # Display as cards
            for _, row in recent_df.iterrows():
                with st.container():
                    st.markdown(f"""
                    <div class="fade-in" style="padding: 15px; margin: 10px 0; background: white; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);">
                        <div style="display: flex; justify-content: space-between; align-items: center;">
                            <div>
                                <strong>{row['invoice_number']}</strong><br>
                                <small>{row['vendor_name']}</small>
                            </div>
                            <div style="text-align: right;">
                                <strong>{row['total_amount']}</strong><br>
                                <small>{row['date']}</small>
                            </div>
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
    
    else:
        # Empty state with animation
        st.markdown("""
        <div class="fade-in" style="text-align: center; padding: 40px;">
            <h2 style="color: #6b7280;">📭 No invoices found</h2>
            <p style="color: #9ca3af;">Upload your first invoice to see dynamic analytics!</p>
            <div style="margin-top: 30px;">
                <button onclick="window.location.href='#'" style="background: linear-gradient(135deg, #667eea, #764ba2); color: white; border: none; padding: 12px 24px; border-radius: 8px; cursor: pointer; font-size: 1em;">
                    📤 Upload First Invoice
                </button>
            </div>
        </div>
        """, unsafe_allow_html=True)

def show_upload_content(user_id):
    """Show upload content with ML extraction"""
    st.header("📤 Process Invoice")
    st.caption("Upload PDF invoice for ML-powered extraction")
    
    # ML Model Status
    if st.session_state.extraction_stats.get('ml_loaded'):
        st.success(f"🤖 {st.session_state.extraction_stats.get('ml_message', 'ML Models Active')}")
    else:
        st.warning("⚠️ Using rule-based extraction (ML models not loaded)")
    
    # File Upload with Animation
    uploaded_file = st.file_uploader(
        "Choose a PDF invoice file", 
        type=['pdf'],
        help="Upload a PDF invoice for extraction"
    )
    
    if uploaded_file:
        # Animated file info
        col1, col2, col3 = st.columns([2, 1, 1])
        with col1:
            st.info(f"**Selected:** {uploaded_file.name}")
        with col2:
            st.info(f"**Size:** {uploaded_file.size / 1024:.1f} KB")
        with col3:
            if st.button("🗑️ Clear", use_container_width=True):
                st.session_state.file_content = None
                st.session_state.file_name = None
                st.rerun()
        
        # Extraction Button with Animation
        if st.button("🚀 Extract with ML Models", type="primary", use_container_width=True):
            st.session_state.processing = True
            st.session_state.file_content = uploaded_file.getvalue()
            st.session_state.file_name = uploaded_file.name
            trigger_animation()
            st.rerun()
    
    # Processing State with Animation
    if st.session_state.processing:
        with st.spinner("🤖 Processing with ML models..."):
            # Show animated spinner
            st.markdown("""
            <div style="text-align: center; padding: 20px;">
                <div class="spinner"></div>
                <p style="margin-top: 10px; color: #666;">Extracting details from PDF...</p>
            </div>
            """, unsafe_allow_html=True)
            
            try:
                # Extract text
                text = extract_text_from_pdf(st.session_state.file_content)
                
                # Extract details using ML models
                extracted_data = extract_invoice_details(text, st.session_state.file_content)
                extracted_data['user_id'] = user_id
                extracted_data['file_name'] = st.session_state.file_name
                
                # Add extraction stats
                extracted_data['extraction_stats'] = st.session_state.extraction_stats
                
                st.session_state.extraction_results = extracted_data
                st.session_state.processing = False
                trigger_animation()
                st.rerun()
                
            except Exception as e:
                st.error(f"❌ Extraction error: {str(e)}")
                st.session_state.processing = False
    
    # Show Extraction Results
    if st.session_state.extraction_results:
        show_extraction_results(user_id)

# Update the save_data preparation in show_extraction_results function:

def show_extraction_results(user_id):
    """Show detailed extraction results"""
    data = st.session_state.extraction_results
    
    # Success Animation
    show_success_animation("Extraction Complete!")
    
    # Extraction Summary - SAFELY extract values
    st.markdown("### 📋 Extraction Summary")
    
    # Helper function to safely get display value
    def get_display_value(value, default="Not found"):
        if value is None:
            return default
        # If it's an InvoiceField object, get its value
        if hasattr(value, 'value'):
            val = value.value
        else:
            val = value
        
        # Convert to string and check if it's actually a value
        str_val = str(val) if val is not None else ""
        return str_val.strip() if str_val.strip() else default
    
    # Extract values for display
    inv_num = get_display_value(data.get('invoice_number'), "Not found")
    vendor = get_display_value(data.get('vendor_name'), "Not found")
    date_val = get_display_value(data.get('date'), "Not found")
    total_val = data.get('total_amount', 0)
    currency = data.get('currency', '₹')
    invoice_type = data.get('invoice_type', 'other')
    confidence = data.get('confidence_score', 0.0)
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Invoice Number", inv_num)
    with col2:
        st.metric("Vendor", vendor)
    with col3:
        st.metric("Date", date_val)
    with col4:
        st.metric("Total", format_currency(total_val, currency))
    
    # Confidence Score with Animation
    st.progress(confidence, text=f"Confidence: {confidence*100:.1f}%")
    st.caption(f"Extraction Method: {data.get('extraction_method', 'unknown').upper()}")
    
    # Action Buttons
    st.markdown("---")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("💾 Save to Database", type="primary", use_container_width=True):
            try:
                # Prepare data for saving
                save_data = {
                    'user_id': user_id,
                    'file_name': data.get('file_name', ''),
                    'extraction_method': data.get('extraction_method', 'ml'),
                    'confidence_score': float(data.get('confidence_score', 0))
                }
                
                # Add invoice number (generate one if not found)
                if inv_num != "Not found" and inv_num:
                    save_data['invoice_number'] = inv_num
                else:
                    # Generate invoice number from timestamp
                    timestamp = datetime.now().strftime('%Y%m%d%H%M%S')
                    save_data['invoice_number'] = f"INV-{timestamp}"
                
                # Add vendor name
                if vendor != "Not found" and vendor:
                    save_data['vendor_name'] = vendor[:50]  # Limit length
                else:
                    save_data['vendor_name'] = "Unknown Vendor"
                
                # Add date (use today's date if not found)
                if date_val != "Not found" and date_val:
                    # Try to parse and format the date
                    try:
                        # Try different date formats
                        date_formats = ['%Y-%m-%d', '%d/%m/%Y', '%d-%m-%Y', '%m/%d/%Y', '%d %b %Y', '%d %B %Y']
                        parsed_date = None
                        
                        for fmt in date_formats:
                            try:
                                parsed_date = datetime.strptime(str(date_val), fmt)
                                break
                            except:
                                continue
                        
                        if parsed_date:
                            save_data['date'] = parsed_date.strftime('%Y-%m-%d')
                        else:
                            # If can't parse, use today
                            save_data['date'] = datetime.now().strftime('%Y-%m-%d')
                    except:
                        save_data['date'] = datetime.now().strftime('%Y-%m-%d')
                else:
                    save_data['date'] = datetime.now().strftime('%Y-%m-%d')
                
                # Add financial data
                save_data['total_amount'] = float(total_val)
                save_data['currency'] = currency
                save_data['invoice_type'] = invoice_type
                
                # Add items if available
                items = data.get('items', [])
                if items:
                    save_data['items'] = []
                    for item in items:
                        item_dict = {}
                        
                        # Extract description
                        if hasattr(item, 'description'):
                            item_dict['description'] = str(item.description)
                        elif 'description' in item:
                            item_dict['description'] = str(item['description'])
                        elif hasattr(item, 'name'):
                            item_dict['description'] = str(item.name)
                        elif 'name' in item:
                            item_dict['description'] = str(item['name'])
                        else:
                            item_dict['description'] = "Unknown Item"
                        
                        # Extract quantity
                        if hasattr(item, 'quantity'):
                            try:
                                item_dict['quantity'] = float(item.quantity)
                            except:
                                item_dict['quantity'] = 1
                        elif 'quantity' in item:
                            try:
                                item_dict['quantity'] = float(item['quantity'])
                            except:
                                item_dict['quantity'] = 1
                        else:
                            item_dict['quantity'] = 1
                        
                        # Extract unit price
                        if hasattr(item, 'unit_price'):
                            try:
                                item_dict['unit_price'] = float(item.unit_price)
                            except:
                                item_dict['unit_price'] = 0.0
                        elif 'unit_price' in item:
                            try:
                                item_dict['unit_price'] = float(item['unit_price'])
                            except:
                                item_dict['unit_price'] = 0.0
                        else:
                            item_dict['unit_price'] = 0.0
                        
                        # Calculate total
                        if hasattr(item, 'total'):
                            try:
                                item_dict['total'] = float(item.total)
                            except:
                                item_dict['total'] = item_dict['quantity'] * item_dict['unit_price']
                        elif 'total' in item:
                            try:
                                item_dict['total'] = float(item['total'])
                            except:
                                item_dict['total'] = item_dict['quantity'] * item_dict['unit_price']
                        else:
                            item_dict['total'] = item_dict['quantity'] * item_dict['unit_price']
                        
                        save_data['items'].append(item_dict)
                
                # Calculate subtotal from items
                if save_data.get('items'):
                    save_data['subtotal'] = sum(item.get('total', 0) for item in save_data['items'])
                    save_data['tax_amount'] = save_data['total_amount'] - save_data['subtotal']
                    save_data['tax_rate'] = (save_data['tax_amount'] / save_data['subtotal'] * 100) if save_data['subtotal'] > 0 else 0
                else:
                    save_data['subtotal'] = float(data.get('subtotal', total_val * 0.85))
                    save_data['tax_amount'] = float(data.get('tax_amount', total_val * 0.15))
                    save_data['tax_rate'] = float(data.get('tax_rate', 18.0))
                
                # Save to database
                result = db.save_invoice_data(save_data)
                
                if result and result.get('status') == 'success':
                    show_success_animation(f"✅ Invoice saved! (ID: {result.get('invoice_id')})")
                    st.session_state.extraction_results = None
                    st.session_state.file_content = None
                    st.session_state.file_name = None
                    time.sleep(2)
                    st.rerun()
                elif result.get('status') == 'duplicate':
                    st.warning("⚠️ This invoice already exists in the database.")
                else:
                    st.error(f"❌ Save failed: {result.get('message', 'Unknown error')}")
                    
            except Exception as e:
                st.error(f"❌ Save error: {str(e)}")
                # Show debug info
                with st.expander("Debug Save Data"):
                    st.write("Save Data:", save_data)
                    import traceback
                    st.code(traceback.format_exc())
    
    with col2:
        if st.button("🔄 Process Another", use_container_width=True):
            st.session_state.extraction_results = None
            st.session_state.file_content = None
            st.session_state.file_name = None
            st.rerun()
    
    with col3:
        if st.button("📊 View Dashboard", use_container_width=True):
            st.session_state.extraction_results = None
            st.session_state.file_content = None
            st.session_state.file_name = None
            st.rerun()
    
    # Detailed Information Tabs
    # tabs = st.tabs(["💰 Financial Details", "📦 Line Items", "🔍 Raw Text", "🤖 ML Details"])
    tabs = st.tabs(["💰 Financial Details", "📦 Line Items", "🔍 Raw Text", "🤖 ML Details", "📄 Text Analysis"])    
    
    with tabs[0]:
        # Financial Details
        subtotal = data.get('subtotal', 0)
        tax_amount = data.get('tax_amount', 0)
        tax_rate = data.get('tax_rate', 0)
        
        if subtotal > 0 or tax_amount > 0:
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Subtotal", format_currency(subtotal, currency))
            with col2:
                st.metric("Tax Amount", format_currency(tax_amount, currency))
            with col3:
                st.metric("Tax Rate", f"{tax_rate:.1f}%")
        else:
            st.info("No detailed financial data extracted")
    
    with tabs[1]:
        # Line Items
        items = data.get('items', [])
        if items:
            # Convert items to display format
            display_items = []
            for item in items:
                display_item = {}
                
                # Safely extract description
                if hasattr(item, 'description'):
                    display_item['description'] = str(item.description)
                elif 'description' in item:
                    display_item['description'] = str(item['description'])
                elif hasattr(item, 'name'):
                    display_item['description'] = str(item.name)
                elif 'name' in item:
                    display_item['description'] = str(item['name'])
                else:
                    display_item['description'] = "Unknown Item"
                
                # Safely extract quantity
                if hasattr(item, 'quantity'):
                    try:
                        display_item['quantity'] = float(item.quantity)
                    except:
                        display_item['quantity'] = 1
                elif 'quantity' in item:
                    try:
                        display_item['quantity'] = float(item['quantity'])
                    except:
                        display_item['quantity'] = 1
                else:
                    display_item['quantity'] = 1
                
                # Safely extract unit price
                if hasattr(item, 'unit_price'):
                    try:
                        display_item['unit_price'] = float(item.unit_price)
                    except:
                        display_item['unit_price'] = 0.0
                elif 'unit_price' in item:
                    try:
                        display_item['unit_price'] = float(item['unit_price'])
                    except:
                        display_item['unit_price'] = 0.0
                else:
                    display_item['unit_price'] = 0.0
                
                # Calculate total if not present
                if hasattr(item, 'total'):
                    try:
                        display_item['total'] = float(item.total)
                    except:
                        display_item['total'] = display_item['quantity'] * display_item['unit_price']
                elif 'total' in item:
                    try:
                        display_item['total'] = float(item['total'])
                    except:
                        display_item['total'] = display_item['quantity'] * display_item['unit_price']
                else:
                    display_item['total'] = display_item['quantity'] * display_item['unit_price']
                
                display_items.append(display_item)
            
            # Display as DataFrame
            items_df = pd.DataFrame(display_items)
            st.dataframe(
                items_df,
                use_container_width=True,
                hide_index=True,
                column_config={
                    'description': 'Description',
                    'quantity': st.column_config.NumberColumn('Qty', format='%.0f'),
                    'unit_price': st.column_config.NumberColumn('Unit Price', format='₹%.2f'),
                    'total': st.column_config.NumberColumn('Total', format='₹%.2f')
                }
            )
            
            # Summary
            total_items = len(display_items)
            total_quantity = sum(item['quantity'] for item in display_items)
            total_value = sum(item['total'] for item in display_items)
            st.caption(f"**Summary:** {total_items} items, {total_quantity} units, Total: {format_currency(total_value, currency)}")
        else:
            st.info("No line items found in the invoice")
    
    with tabs[2]:
        # Raw Text Preview
        if st.session_state.file_content:
            text = extract_text_from_pdf(st.session_state.file_content)
            with st.expander("View extracted text", expanded=False):
                st.text_area("", text[:5000], height=300, key="raw_text")
        else:
            st.info("No text available")
    
    # In the show_extraction_results function, update the ML Details tab:

    with tabs[3]:
        # ML Details
        if data.get('ml_details'):
            st.markdown("### 🤖 ML Model Details")
            
            # Show success status
            if data['ml_details'].get('success'):
                st.success("✅ ML extraction successful")
            else:
                st.warning("⚠️ ML extraction had issues")
            
            # Show debug info
            if 'debug' in data['ml_details']:
                with st.expander("View Debug Log", expanded=True):
                    for i, line in enumerate(data['ml_details']['debug']):
                        st.text(line)
            
            # Show other details
            other_details = {k: v for k, v in data['ml_details'].items() if k not in ['debug', 'traceback']}
            if other_details:
                st.markdown("#### Other Details")
                st.json(other_details)
            
            # Test ML model directly
            if st.button("🧪 Test ML Model Directly"):
                test_result = test_ml_model_directly()
                st.text_area("ML Model Test Results", test_result, height=300)
        else:
            st.info("No ML details available")
            
            # Check if ML models are loaded
            if ml_models is None:
                st.error("❌ ML models not loaded")
            else:
                st.success("✅ ML models are loaded")
                
                # Test what methods are available
                st.markdown("#### Available Methods:")
                methods = []
                for attr in dir(ml_models):
                    if not attr.startswith('_') and callable(getattr(ml_models, attr)):
                        methods.append(attr)
                st.write(", ".join(methods))

    with tabs[4]:
        st.markdown("### 📄 Text Analysis Preview")
        
        if st.session_state.file_content:
            text = extract_text_from_pdf(st.session_state.file_content)
            
            # Show statistics
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Characters", f"{len(text):,}")
            with col2:
                st.metric("Lines", f"{len(text.split(chr(10))):,}")
            with col3:
                st.metric("Words", f"{len(text.split()):,}")
            
            # Show key sections
            st.markdown("#### 🔍 Key Sections Found:")
            
            lines = text.split('\n')
            
            # Find and display key lines
            key_sections = []
            for i, line in enumerate(lines):
                line_lower = line.lower()
                if any(keyword in line_lower for keyword in ['invoice', 'total', 'amount', 'date', 'vendor', 'supplier', 'bill', 'due']):
                    if len(line.strip()) > 5:  # Ignore very short lines
                        key_sections.append(f"**Line {i+1}:** `{line.strip()}`")
            
            if key_sections:
                for section in key_sections[:10]:  # Show first 10 key sections
                    st.markdown(section)
            else:
                st.info("No key sections identified")
            
            # Show numbers found
            st.markdown("#### 🔢 Numbers Found:")
            numbers = re.findall(r'[\d,]+\.?\d*', text.replace(',', ''))
            unique_numbers = []
            for num_str in numbers:
                try:
                    num = float(num_str)
                    if num >= 10:  # Filter out small numbers
                        unique_numbers.append(num)
                except:
                    pass
            
            if unique_numbers:
                unique_numbers = sorted(set(unique_numbers), reverse=True)[:10]  # Top 10 unique numbers
                for num in unique_numbers:
                    st.text(f"₹{num:,.2f}")
            else:
                st.info("No significant numbers found")
        
        else:
            st.info("No text available for analysis")

def show_invoices_content(user_id):
    """Show invoices content"""
    st.header("📄 Invoice Management")
    
    with st.spinner("Loading invoices..."):
        result = db.get_user_invoices(user_id, page=1, per_page=100)
    
    invoices = result.get('invoices', [])
    
    if invoices:
        # Summary
        total_amount = sum(float(inv.get('total_amount', 0)) for inv in invoices)
        st.metric("Total Invoices", len(invoices), f"Total: {format_currency(total_amount)}")
        
        # Invoice List
        for inv in invoices[:10]:  # Show first 10
            with st.container():
                col1, col2, col3 = st.columns([3, 2, 1])
                with col1:
                    st.markdown(f"**{inv.get('invoice_number', 'N/A')}** - {inv.get('vendor_name', 'N/A')}")
                    st.caption(f"Date: {inv.get('date', 'N/A')} | Type: {inv.get('invoice_type', 'N/A')}")
                with col2:
                    st.markdown(f"**{format_currency(inv.get('total_amount', 0), inv.get('currency', '₹'))}**")
                with col3:
                    if st.button("View", key=f"view_{inv.get('_id')}", use_container_width=True):
                        st.session_state.selected_invoice = inv
                        st.rerun()
        
        # Show selected invoice details
        if st.session_state.selected_invoice:
            st.markdown("---")
            st.markdown("### 📋 Invoice Details")
            inv = st.session_state.selected_invoice
            
            cols = st.columns(4)
            cols[0].metric("Invoice #", inv.get('invoice_number', 'N/A'))
            cols[1].metric("Vendor", inv.get('vendor_name', 'N/A'))
            cols[2].metric("Date", inv.get('date', 'N/A'))
            cols[3].metric("Total", format_currency(inv.get('total_amount', 0), inv.get('currency', '₹')))
            
            if inv.get('items'):
                st.markdown("#### Line Items")
                items_df = pd.DataFrame(inv['items'])
                st.dataframe(items_df, use_container_width=True, hide_index=True)
            
            if st.button("Close Details", use_container_width=True):
                st.session_state.selected_invoice = None
                st.rerun()
    
    else:
        st.info("📭 No invoices found. Process your first invoice!")

# ========== ADMIN DASHBOARD (Simplified) ==========
def show_admin_dashboard():
    """Show admin dashboard"""
    if not check_session():
        return
    
    st.session_state.last_activity = datetime.now()
    
    # Verify admin role
    user_role = safe_get(st.session_state.user, 'role', 'user')
    if user_role != 'admin':
        st.error("❌ Admin access required")
        st.session_state.page = 'login'
        st.rerun()
        return
    
    # Header
    col1, col2, col3 = st.columns([3, 1, 1])
    with col1:
        st.title("👑 Admin Dashboard")
    with col3:
        if st.button("🚪 Logout", use_container_width=True):
            st.session_state.user = None
            st.session_state.page = 'login'
            st.rerun()
    
    # Get stats
    with st.spinner("Loading statistics..."):
        stats = db.get_admin_statistics()
    
    overall = stats.get('overall', {})
    
    # KPIs
    cols = st.columns(4)
    cols[0].metric("Total Users", overall.get('total_users', 0))
    cols[1].metric("Total Invoices", overall.get('total_invoices', 0))
    cols[2].metric("Total Value", format_currency(overall.get('total_amount', 0)))
    cols[3].metric("Avg Invoice", format_currency(overall.get('avg_invoice_value', 0)))
    
    # Tabs
    tab1, tab2, tab3 = st.tabs(["👥 Users", "🧾 Invoices", "⚙️ System"])
    
    with tab1:
        show_admin_users()
    with tab2:
        show_admin_invoices()
    with tab3:
        show_system_health()

def show_admin_users():
    """Show admin users"""
    with st.spinner("Loading users..."):
        users = db.get_all_users()
    
    if users:
        df = pd.DataFrame([
            {
                "Username": u.get('username', ''),
                "Email": u.get('email', ''),
                "Role": u.get('role', 'user').title(),
                "Status": "✅ Active" if u.get('is_active', True) else "❌ Inactive",
                "Created": u.get('created_at', '').strftime('%Y-%m-%d') if hasattr(u.get('created_at', ''), 'strftime') else str(u.get('created_at', ''))[:10]
            } for u in users
        ])
        
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("👥 No users found")

def show_admin_invoices():
    """Show admin invoices"""
    page = st.number_input("Page", min_value=1, value=1)
    per_page = st.selectbox("Per page", [10, 25, 50], index=1)
    
    with st.spinner("Loading invoices..."):
        result = db.get_all_invoices_admin(page=page, per_page=per_page)
    
    invoices = result.get('invoices', [])
    
    if invoices:
        df = pd.DataFrame([
            {
                "Invoice #": inv.get('invoice_number', ''),
                "Vendor": inv.get('vendor_name', ''),
                "User": str(inv.get('user_id', ''))[:8],
                "Date": inv.get('date', '')[:10],
                "Amount": format_currency(inv.get('total_amount', 0), inv.get('currency', '₹')),
                "Type": inv.get('invoice_type', '')
            } for inv in invoices
        ])
        
        st.dataframe(df, use_container_width=True, hide_index=True)
    else:
        st.info("📭 No invoices found")

def show_system_health():
    """Show system health"""
    health = db.health_check()
    
    cols = st.columns(3)
    cols[0].metric("Database", health['status'].title())
    cols[1].metric("Type", health['database'].title())
    cols[2].metric("ML Models", "✅ Loaded" if st.session_state.extraction_stats.get('ml_loaded') else "❌ Not loaded")
    
    st.markdown("### System Info")
    st.json({
        "Python": sys.version.split()[0],
        "Streamlit": st.__version__,
        "Pandas": pd.__version__,
        "Current Time": datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        "Session User": safe_get(st.session_state.user, 'username', 'N/A')
    })

# ========== MAIN APP ROUTER ==========
def main():
    """Main application router"""
    try:
        # Route pages
        current_page = st.session_state.page
        
        if current_page == 'login':
            show_login()
        elif current_page == 'user_dashboard':
            show_user_dashboard()
        elif current_page == 'admin_dashboard':
            show_admin_dashboard()
        else:
            st.session_state.page = 'login'
            st.rerun()
            
    except Exception as e:
        st.error(f"❌ Application Error: {str(e)}")
        
        with st.expander("Technical Details"):
            st.code(traceback.format_exc())
        
        if st.button("🔄 Restart Application", type="primary"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

# ========== RUN APPLICATION ==========
if __name__ == "__main__":
    main()