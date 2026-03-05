"""
Database Package for Invoice Details Extractor
"""

from .connection import DatabaseManager
from .user_manager import UserManager
from .invoice_manager import InvoiceManager
from .analytics_manager import AnalyticsManager
from .file_manager import FileManager

__all__ = [
    'DatabaseManager',
    'UserManager',
    'InvoiceManager', 
    'AnalyticsManager',
    'FileManager',
    'db'
]

# Global instance
db = DatabaseManager()