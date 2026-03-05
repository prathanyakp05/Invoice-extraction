"""
Database Configuration Settings
"""

import os
from datetime import datetime
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

class DatabaseConfig:
    """Database configuration constants"""
    
    # MongoDB connection settings
    MONGODB_URI = os.getenv(
        "MONGODB_URI", 
        "mongodb://localhost:27017/invoice_extractor"
    )
    DB_NAME = os.getenv("DB_NAME", "invoice_extractor")
    
    # Connection parameters
    CONNECTION_PARAMS = {
        "serverSelectionTimeoutMS": 10000,
        "connectTimeoutMS": 10000,
        "socketTimeoutMS": 30000,
        "maxPoolSize": 50,
        "retryWrites": True,
        "w": "majority"
    }
    
    # Collection names
    COLLECTIONS = {
        "users": "users",
        "invoices": "invoices", 
        "vendors": "vendors",
        "extraction_logs": "extraction_logs",
        "analytics": "analytics",
        "system_config": "system_config"
    }
    
    # Default admin user
    DEFAULT_ADMIN = {
        "username": "admin",
        "email": "admin@invoice.com",
        "password": "admin123",  # Plain text for demo - hash in production
        "role": "admin",
        "phone": "",
        "profile": {},
        "is_active": True,
        "created_at": datetime.utcnow(),
        "last_login": None,
        "updated_at": datetime.utcnow()
    }
    
    # Pagination defaults
    DEFAULT_PAGE = 1
    DEFAULT_PER_PAGE_USERS = 20
    DEFAULT_PER_PAGE_ADMIN = 50
    
    # File upload settings
    ALLOWED_EXTENSIONS = {'.pdf', '.jpg', '.jpeg', '.png', '.tiff', '.tif', '.bmp'}
    
    CONTENT_TYPES = {
        'pdf': 'application/pdf',
        'jpg': 'image/jpeg',
        'jpeg': 'image/jpeg',
        'png': 'image/png',
        'tiff': 'image/tiff',
        'tif': 'image/tiff',
        'bmp': 'image/bmp'
    }