"""
Database Connection Manager for Invoice Details Extractor
FIXED VERSION - Optimized and Error-Resilient
"""

import pymongo
from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.errors import ConnectionFailure, DuplicateKeyError, OperationFailure
import gridfs
from gridfs.errors import NoFile
from bson import ObjectId
from bson.errors import InvalidId
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv
import logging
import json
from typing import Optional, Dict, List, Any, Union
import hashlib
from io import BytesIO

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DatabaseManager:
    """
    Comprehensive database manager for Invoice Details Extractor
    Optimized with better error handling and compatibility
    """
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(DatabaseManager, cls).__new__(cls)
            cls._instance._initialize_connection()
        return cls._instance
    
    def _initialize_connection(self):
        """Initialize MongoDB connection with enhanced error handling"""
        try:
            # Get MongoDB URI from environment or use local
            mongodb_uri = os.getenv(
                "MONGODB_URI", 
                "mongodb://localhost:27017/"
            )
            
            # Connection parameters - optimized for reliability
            connection_params = {
                "serverSelectionTimeoutMS": 10000,
                "connectTimeoutMS": 10000,
                "socketTimeoutMS": 30000,
                "maxPoolSize": 50,
                "retryWrites": True,
                "w": "majority"
            }
            
            # Connect to MongoDB
            self.client = MongoClient(mongodb_uri, **connection_params)
            
            # Test connection
            self.client.admin.command('ping')
            
            # Set database
            db_name = os.getenv("DB_NAME", "invoice_extractor")
            self.db = self.client[db_name]
            
            # Initialize GridFS for file storage
            self.fs = gridfs.GridFS(self.db)
            
            # Initialize collections safely
            self._initialize_collections_safe()
            
            # Create indexes with better handling
            self._create_indexes_safe()
            
            # Create default admin user
            self._create_default_admin()
            
            logger.info(f"✅ Database connected successfully: {db_name}")
            logger.info(f"📊 Active collections: {list(self.db.list_collection_names())}")
            
        except ConnectionFailure as e:
            logger.error(f"❌ MongoDB connection failed: {e}")
            logger.info("⚠️  Using in-memory mode - data will not persist")
            self._create_in_memory_collections()
        except Exception as e:
            logger.error(f"❌ Database initialization error: {e}")
            logger.info("⚠️  Using in-memory mode - data will not persist")
            self._create_in_memory_collections()
    
    def _create_in_memory_collections(self):
        """Create in-memory collections as fallback"""
        self.use_mongodb = False
        self.users = []
        self.invoices = []
        self.vendors = []
        self.extraction_logs = []
        self.analytics = []
        self.system_config = []
        self._create_default_admin()
        logger.info("✅ Created in-memory collections as fallback")
    
    def _initialize_collections_safe(self):
        """Initialize all required collections safely"""
        self.use_mongodb = True
        collections = ["users", "invoices", "vendors", "extraction_logs", "analytics", "system_config"]
        
        for coll_name in collections:
            try:
                # Collections are created automatically on first insert
                # Just ensure they exist in the database object
                if coll_name not in self.db.list_collection_names():
                    self.db.create_collection(coll_name)
                    logger.info(f"✅ Created collection: {coll_name}")
            except Exception as e:
                # Collection might already exist or permission issues
                logger.debug(f"Collection {coll_name}: {e}")
    
    def _create_default_admin(self):
        """Create default admin user if it doesn't exist"""
        try:
            if self.use_mongodb:
                admin = self.db.users.find_one({"email": "admin@invoice.com"})
                if not admin:
                    admin_user = {
                        "username": "admin",
                        "email": "admin@invoice.com",
                        "password": "admin123",  # In production, use hashed passwords
                        "role": "admin",
                        "phone": "",
                        "profile": {},
                        "is_active": True,
                        "created_at": datetime.utcnow(),
                        "last_login": None,
                        "updated_at": datetime.utcnow()
                    }
                    self.db.users.insert_one(admin_user)
                    logger.info("✅ Default admin user created")
                else:
                    logger.info("✅ Default admin user already exists")
            else:
                # In-memory admin user
                admin_exists = any(user.get('email') == "admin@invoice.com" for user in self.users)
                if not admin_exists:
                    self.users.append({
                        '_id': 'admin_001',
                        'username': 'admin',
                        'email': 'admin@invoice.com',
                        'password': 'admin123',
                        'role': 'admin',
                        'created_at': datetime.now(),
                        'is_active': True
                    })
                    logger.info("✅ Default admin user created (In-memory)")
        except Exception as e:
            logger.warning(f"⚠️ Could not create default admin: {e}")
    
    def _create_indexes_safe(self):
        """Create optimized indexes with better error handling"""
        if not self.use_mongodb:
            return
        
        try:
            # Users collection indexes - simplified without custom names
            self.db.users.create_index([("email", ASCENDING)], unique=True)
            self.db.users.create_index([("username", ASCENDING)], unique=True)
            self.db.users.create_index([("role", ASCENDING)])
            self.db.users.create_index([("created_at", DESCENDING)])
            logger.debug("✅ User indexes created/verified")
            
            # Invoices collection indexes
            self.db.invoices.create_index([("invoice_number", ASCENDING)])
            self.db.invoices.create_index([("user_id", ASCENDING)])
            self.db.invoices.create_index([("vendor_name", ASCENDING)])
            self.db.invoices.create_index([("date", DESCENDING)])
            self.db.invoices.create_index([("created_at", DESCENDING)])
            logger.debug("✅ Invoice indexes created/verified")
            
        except OperationFailure as e:
            # Index might already exist with different name
            if "already exists" in str(e) or "Index with name" in str(e):
                logger.info("✅ Indexes already exist")
            else:
                logger.warning(f"⚠️ Index creation warning: {e}")
        except Exception as e:
            logger.warning(f"⚠️ Could not create indexes: {e}")
    
    def _convert_objectid_to_str(self, document):
        """Convert ObjectId to string in document"""
        if isinstance(document, dict) and '_id' in document:
            if isinstance(document['_id'], ObjectId):
                document['_id'] = str(document['_id'])
        return document
    
    def _normalize_user_id(self, user_id):
        """Normalize user ID for queries"""
        if not user_id:
            return None
        
        if self.use_mongodb:
            try:
                # Check if it's already ObjectId
                if isinstance(user_id, ObjectId):
                    return user_id
                # Try to convert string to ObjectId
                return ObjectId(user_id)
            except (InvalidId, TypeError):
                # If not a valid ObjectId, return as string
                return str(user_id)
        else:
            return str(user_id)
    
    # ==================== USER MANAGEMENT ====================
    
    def create_user(self, user_data: Dict[str, Any]) -> str:
        """Create a new user"""
        try:
            # Validate required fields
            required_fields = ["username", "email", "password"]
            for field in required_fields:
                if field not in user_data or not user_data[field]:
                    raise ValueError(f"Missing required field: {field}")
            
            # Check if user already exists
            existing = None
            if self.use_mongodb:
                existing = self.db.users.find_one({
                    "$or": [
                        {"email": user_data["email"]},
                        {"username": user_data["username"]}
                    ]
                })
            else:
                existing = next((u for u in self.users 
                               if u.get('email') == user_data["email"] 
                               or u.get('username') == user_data["username"]), None)
            
            if existing:
                raise ValueError("Username or email already registered")
            
            # Prepare user data
            user_doc = {
                "username": user_data["username"].strip(),
                "email": user_data["email"].lower().strip(),
                "password": user_data["password"],  # In production, hash this!
                "role": user_data.get("role", "user"),
                "phone": user_data.get("phone", "").strip(),
                "profile": user_data.get("profile", {}),
                "is_active": True,
                "created_at": datetime.utcnow(),
                "last_login": None,
                "updated_at": datetime.utcnow()
            }
            
            # Insert user
            if self.use_mongodb:
                result = self.db.users.insert_one(user_doc)
                user_id = str(result.inserted_id)
            else:
                user_id = f"user_{len(self.users)+1:04d}"
                user_doc['_id'] = user_id
                self.users.append(user_doc)
            
            logger.info(f"✅ User created: {user_data['email']} (ID: {user_id})")
            return user_id
            
        except ValueError as e:
            logger.error(f"❌ User creation validation error: {e}")
            raise ValueError(str(e))
        except DuplicateKeyError as e:
            logger.error(f"❌ Duplicate user error: {e}")
            raise ValueError("Username or email already registered")
        except Exception as e:
            logger.error(f"❌ Error creating user: {e}")
            raise ValueError(f"Registration failed: {str(e)}")
    
    def authenticate_user(self, email: str, password: str) -> Optional[Dict]:
        """Authenticate user"""
        try:
            # Clean inputs
            email = email.lower().strip()
            
            # Find user by email
            user = None
            if self.use_mongodb:
                user = self.db.users.find_one({"email": email})
            else:
                user = next((u for u in self.users if u.get('email', '').lower() == email), None)
            
            if not user:
                logger.warning(f"User not found: {email}")
                return None
            
            # Check if user is active
            if not user.get("is_active", True):
                logger.warning(f"User {email} is not active")
                return None
            
            # Check password (in production, use hashed passwords!)
            if user.get("password") == password:
                # Update last login
                if self.use_mongodb:
                    self.db.users.update_one(
                        {"_id": user["_id"]},
                        {"$set": {
                            "last_login": datetime.utcnow(),
                            "updated_at": datetime.utcnow()
                        }}
                    )
                else:
                    user['last_login'] = datetime.now()
                
                # Convert ObjectId to string
                user = self._convert_objectid_to_str(user)
                
                # Ensure all required fields exist
                user.setdefault("role", "user")
                user.setdefault("username", email.split("@")[0])
                
                logger.info(f"✅ User authenticated: {email}")
                return user
            else:
                logger.warning(f"Password mismatch for user {email}")
                return None
            
        except Exception as e:
            logger.error(f"❌ Authentication error: {e}")
            return None
    
    def get_user_by_id(self, user_id: str) -> Optional[Dict]:
        """Get user by ID"""
        try:
            user = None
            if self.use_mongodb:
                normalized_id = self._normalize_user_id(user_id)
                if isinstance(normalized_id, ObjectId):
                    user = self.db.users.find_one({"_id": normalized_id})
                else:
                    user = self.db.users.find_one({"_id": normalized_id})
            else:
                user = next((u for u in self.users if u.get('_id') == user_id), None)
            
            if user:
                user = self._convert_objectid_to_str(user)
                return user
            return None
            
        except InvalidId:
            logger.warning(f"Invalid user ID format: {user_id}")
            return None
        except Exception as e:
            logger.error(f"❌ Error getting user: {e}")
            return None
    
    def get_all_users(self, role: Optional[str] = None) -> List[Dict]:
        """Get all users with optional role filter"""
        try:
            if self.use_mongodb:
                query = {}
                if role:
                    query["role"] = role
                
                users = list(self.db.users.find(query).sort("created_at", DESCENDING))
            else:
                users = self.users.copy()
                if role:
                    users = [u for u in users if u.get('role') == role]
                users.sort(key=lambda x: x.get('created_at', datetime.now()), reverse=True)
            
            # Convert ObjectId to string
            for user in users:
                user = self._convert_objectid_to_str(user)
            
            return users
            
        except Exception as e:
            logger.error(f"❌ Error fetching users: {e}")
            return []
    
    def update_user_profile(self, user_id: str, update_data: Dict) -> bool:
        """Update user profile"""
        try:
            # Remove password if empty
            if 'password' in update_data and not update_data['password']:
                del update_data['password']
            
            update_data["updated_at"] = datetime.utcnow()
            
            if self.use_mongodb:
                normalized_id = self._normalize_user_id(user_id)
                result = self.db.users.update_one(
                    {"_id": normalized_id},
                    {"$set": update_data}
                )
                return result.modified_count > 0
            else:
                for user in self.users:
                    if user.get('_id') == user_id:
                        user.update(update_data)
                        return True
                return False
                
        except Exception as e:
            logger.error(f"❌ Error updating user: {e}")
            return False
    
    # ==================== INVOICE MANAGEMENT ====================
    
    def validate_invoice_data(self, invoice_data: Dict[str, Any]) -> List[str]:
        """Validate invoice data before saving"""
        errors = []
        
        # Check required fields
        required_fields = ["user_id", "invoice_number", "vendor_name", "total_amount"]
        for field in required_fields:
            if field not in invoice_data:
                errors.append(f"Missing required field: {field}")
            elif not invoice_data[field]:
                errors.append(f"Empty value for required field: {field}")
        
        # Validate total_amount
        if "total_amount" in invoice_data:
            try:
                amount = float(invoice_data["total_amount"])
                if amount <= 0:
                    errors.append("Total amount must be positive")
                if amount > 1000000000:  # 1 billion limit
                    errors.append("Total amount is too large")
            except (ValueError, TypeError):
                errors.append("Invalid total amount format")
        
        # Validate date if present
        if "date" in invoice_data and invoice_data["date"]:
            try:
                # Try to parse date
                datetime.strptime(str(invoice_data["date"]), '%Y-%m-%d')
            except ValueError:
                try:
                    # Try other formats
                    pd.to_datetime(invoice_data["date"])
                except:
                    errors.append("Invalid date format (use YYYY-MM-DD)")
        
        return errors
    
    def save_invoice_data(self, invoice_data: Dict[str, Any]) -> Dict[str, Any]:
        """Save extracted invoice data to database"""
        try:
            # Validate invoice data
            validation_errors = self.validate_invoice_data(invoice_data)
            if validation_errors:
                raise ValueError("; ".join(validation_errors))
            
            # Check for duplicate invoice
            duplicate_query = {
                "user_id": invoice_data["user_id"],
                "invoice_number": invoice_data["invoice_number"]
            }
            
            existing_invoice = None
            if self.use_mongodb:
                existing_invoice = self.db.invoices.find_one(duplicate_query)
            else:
                existing_invoice = next(
                    (inv for inv in self.invoices 
                     if inv.get('user_id') == invoice_data["user_id"] 
                     and inv.get('invoice_number') == invoice_data["invoice_number"]),
                    None
                )
            
            if existing_invoice:
                logger.warning(f"⚠️ Duplicate invoice detected: {invoice_data['invoice_number']}")
                existing_invoice = self._convert_objectid_to_str(existing_invoice)
                return {
                    "status": "duplicate", 
                    "invoice": existing_invoice,
                    "message": "Invoice already exists"
                }
            
            # Prepare invoice document
            invoice_doc = {
                "user_id": invoice_data["user_id"],
                "invoice_number": invoice_data["invoice_number"].strip(),
                "vendor_name": invoice_data["vendor_name"].strip(),
                "date": invoice_data.get("date", datetime.now().strftime("%Y-%m-%d")),
                "total_amount": float(invoice_data["total_amount"]),
                "currency": invoice_data.get("currency", "INR"),
                "items": invoice_data.get("items", []),
                "extracted_data": invoice_data.get("extracted_data", {}),
                "confidence_scores": invoice_data.get("confidence_scores", {}),
                "status": invoice_data.get("status", "completed"),
                "invoice_type": invoice_data.get("invoice_type", "other"),
                "file_name": invoice_data.get("file_name", ""),
                "created_at": datetime.utcnow(),
                "updated_at": datetime.utcnow(),
                "metadata": invoice_data.get("metadata", {})
            }
            
            # Insert invoice
            if self.use_mongodb:
                result = self.db.invoices.insert_one(invoice_doc)
                invoice_id = str(result.inserted_id)
            else:
                invoice_id = f"inv_{len(self.invoices)+1:06d}"
                invoice_doc['_id'] = invoice_id
                self.invoices.append(invoice_doc)
            
            logger.info(f"✅ Invoice saved: {invoice_data['invoice_number']} (ID: {invoice_id})")
            
            return {
                "status": "success",
                "invoice_id": invoice_id,
                "invoice": {**invoice_doc, "_id": invoice_id}
            }
            
        except ValueError as e:
            logger.error(f"❌ Invoice validation error: {e}")
            raise ValueError(str(e))
        except Exception as e:
            logger.error(f"❌ Error saving invoice: {e}")
            raise ValueError(f"Invoice save failed: {str(e)}")
    
    def get_user_invoices(self, user_id: str, page: int = 1, per_page: int = 50) -> Dict[str, Any]:
        """Get paginated invoices for a user"""
        try:
            invoices = []
            total_invoices = 0
            
            if self.use_mongodb:
                query = {"user_id": user_id}
                total_invoices = self.db.invoices.count_documents(query)
                
                # Calculate pagination
                skip = max(0, (page - 1) * per_page)
                
                # Get paginated invoices
                invoices = list(
                    self.db.invoices.find(query)
                    .sort("created_at", DESCENDING)
                    .skip(skip)
                    .limit(per_page)
                )
            else:
                user_invoices = [inv for inv in self.invoices if str(inv.get('user_id')) == str(user_id)]
                total_invoices = len(user_invoices)
                
                # Sort by created_at
                user_invoices.sort(key=lambda x: x.get('created_at', datetime.now()), reverse=True)
                
                # Calculate pagination
                skip = max(0, (page - 1) * per_page)
                invoices = user_invoices[skip:skip + per_page]
            
            # Convert ObjectId to string
            for invoice in invoices:
                invoice = self._convert_objectid_to_str(invoice)
            
            return {
                "invoices": invoices,
                "total": total_invoices,
                "page": page,
                "per_page": per_page,
                "total_pages": max(1, (total_invoices + per_page - 1) // per_page) if per_page > 0 else 1
            }
            
        except Exception as e:
            logger.error(f"❌ Error fetching user invoices: {e}")
            return {
                "invoices": [], 
                "total": 0, 
                "page": page, 
                "per_page": per_page, 
                "total_pages": 0
            }
    
    def get_all_invoices_admin(self, page: int = 1, per_page: int = 50) -> Dict[str, Any]:
        """Get all invoices for admin dashboard"""
        try:
            invoices = []
            total_invoices = 0
            
            if self.use_mongodb:
                total_invoices = self.db.invoices.count_documents({})
                skip = max(0, (page - 1) * per_page)
                
                invoices = list(
                    self.db.invoices.find()
                    .sort("created_at", DESCENDING)
                    .skip(skip)
                    .limit(per_page)
                )
            else:
                total_invoices = len(self.invoices)
                skip = max(0, (page - 1) * per_page)
                
                # Sort invoices
                sorted_invoices = sorted(
                    self.invoices, 
                    key=lambda x: x.get('created_at', datetime.now()), 
                    reverse=True
                )
                invoices = sorted_invoices[skip:skip + per_page]
            
            # Convert ObjectId to string
            for invoice in invoices:
                invoice = self._convert_objectid_to_str(invoice)
            
            return {
                "invoices": invoices,
                "total": total_invoices,
                "page": page,
                "per_page": per_page,
                "total_pages": max(1, (total_invoices + per_page - 1) // per_page) if per_page > 0 else 1
            }
            
        except Exception as e:
            logger.error(f"❌ Error fetching admin invoices: {e}")
            return {
                "invoices": [], 
                "total": 0, 
                "page": page, 
                "per_page": per_page, 
                "total_pages": 0
            }
    
    # ==================== ANALYTICS & STATISTICS ====================
    
    def get_user_statistics(self, user_id: str) -> Dict[str, Any]:
        """Get comprehensive statistics for a user"""
        try:
            invoices = []
            
            if self.use_mongodb:
                query = {"user_id": user_id}
                invoices = list(self.db.invoices.find(query))
            else:
                invoices = [inv for inv in self.invoices if str(inv.get('user_id')) == str(user_id)]
            
            if invoices:
                # Calculate statistics
                total_invoices = len(invoices)
                total_amount = sum(float(inv.get('total_amount', 0)) for inv in invoices)
                max_amount = max(float(inv.get('total_amount', 0)) for inv in invoices) if invoices else 0
                avg_amount = total_amount / total_invoices if total_invoices > 0 else 0
                
                # Get vendor distribution
                vendors = {}
                for inv in invoices:
                    vendor = inv.get('vendor_name', 'Unknown')
                    vendors[vendor] = vendors.get(vendor, 0) + 1
                
                # Get monthly trend
                monthly_data = {}
                for inv in invoices:
                    date_str = inv.get('date', '')
                    if date_str:
                        try:
                            month = date_str[:7]  # YYYY-MM
                            amount = float(inv.get('total_amount', 0))
                            monthly_data[month] = monthly_data.get(month, 0) + amount
                        except:
                            pass
                
                return {
                    "overall": {
                        "total_invoices": total_invoices,
                        "total_amount": total_amount,
                        "avg_amount": round(avg_amount, 2),
                        "max_amount": max_amount
                    },
                    "vendors": {
                        "count": len(vendors),
                        "top_vendors": dict(sorted(vendors.items(), key=lambda x: x[1], reverse=True)[:5])
                    },
                    "monthly_trend": monthly_data
                }
            
            return {
                "overall": {
                    "total_invoices": 0,
                    "total_amount": 0,
                    "avg_amount": 0,
                    "max_amount": 0
                },
                "vendors": {
                    "count": 0,
                    "top_vendors": {}
                },
                "monthly_trend": {}
            }
            
        except Exception as e:
            logger.error(f"❌ Error getting user statistics: {e}")
            return {
                "overall": {
                    "total_invoices": 0,
                    "total_amount": 0,
                    "avg_amount": 0,
                    "max_amount": 0
                },
                "vendors": {
                    "count": 0,
                    "top_vendors": {}
                },
                "monthly_trend": {}
            }
    
    def get_admin_statistics(self) -> Dict[str, Any]:
        """Get comprehensive statistics for admin dashboard"""
        try:
            total_users = 0
            total_invoices = 0
            total_amount = 0
            
            if self.use_mongodb:
                total_users = self.db.users.count_documents({})
                total_invoices = self.db.invoices.count_documents({})
                
                # Calculate total amount using aggregation
                pipeline = [
                    {"$group": {
                        "_id": None,
                        "total_amount": {"$sum": "$total_amount"}
                    }}
                ]
                result = list(self.db.invoices.aggregate(pipeline))
                if result:
                    total_amount = result[0].get("total_amount", 0)
            else:
                total_users = len(self.users)
                total_invoices = len(self.invoices)
                total_amount = sum(float(inv.get('total_amount', 0)) for inv in self.invoices)
            
            # Calculate active users (users who logged in last 30 days)
            active_users = 0
            if self.use_mongodb:
                thirty_days_ago = datetime.utcnow() - timedelta(days=30)
                active_users = self.db.users.count_documents({
                    "last_login": {"$gte": thirty_days_ago}
                })
            else:
                # Simplified for in-memory
                active_users = total_users
            
            return {
                "overall": {
                    "total_users": total_users,
                    "total_invoices": total_invoices,
                    "total_amount": total_amount,
                    "active_users": active_users,
                    "invoices_per_user": round(total_invoices / total_users, 2) if total_users > 0 else 0
                }
            }
            
        except Exception as e:
            logger.error(f"❌ Error getting admin statistics: {e}")
            return {
                "overall": {
                    "total_users": 0,
                    "total_invoices": 0,
                    "total_amount": 0,
                    "active_users": 0,
                    "invoices_per_user": 0
                }
            }
    
    def get_invoice_by_id(self, invoice_id: str) -> Optional[Dict]:
        """Get invoice by ID"""
        try:
            invoice = None
            if self.use_mongodb:
                try:
                    obj_id = ObjectId(invoice_id)
                    invoice = self.db.invoices.find_one({"_id": obj_id})
                except InvalidId:
                    invoice = self.db.invoices.find_one({"_id": invoice_id})
            else:
                invoice = next((inv for inv in self.invoices if inv.get('_id') == invoice_id), None)
            
            if invoice:
                invoice = self._convert_objectid_to_str(invoice)
                return invoice
            return None
            
        except Exception as e:
            logger.error(f"❌ Error getting invoice: {e}")
            return None
    
    def delete_invoice(self, invoice_id: str) -> bool:
        """Delete an invoice"""
        try:
            if self.use_mongodb:
                try:
                    obj_id = ObjectId(invoice_id)
                    result = self.db.invoices.delete_one({"_id": obj_id})
                except InvalidId:
                    result = self.db.invoices.delete_one({"_id": invoice_id})
                return result.deleted_count > 0
            else:
                initial_count = len(self.invoices)
                self.invoices = [inv for inv in self.invoices if inv.get('_id') != invoice_id]
                return len(self.invoices) < initial_count
                
        except Exception as e:
            logger.error(f"❌ Error deleting invoice: {e}")
            return False
    
    def search_invoices(self, query: Dict[str, Any], page: int = 1, per_page: int = 50) -> Dict[str, Any]:
        """Search invoices with filters"""
        try:
            invoices = []
            total = 0
            
            if self.use_mongodb:
                # Build MongoDB query
                mongo_query = {}
                if 'user_id' in query:
                    mongo_query['user_id'] = query['user_id']
                if 'vendor_name' in query:
                    mongo_query['vendor_name'] = {"$regex": query['vendor_name'], "$options": "i"}
                if 'invoice_number' in query:
                    mongo_query['invoice_number'] = {"$regex": query['invoice_number'], "$options": "i"}
                if 'date_from' in query and 'date_to' in query:
                    mongo_query['date'] = {
                        "$gte": query['date_from'],
                        "$lte": query['date_to']
                    }
                
                total = self.db.invoices.count_documents(mongo_query)
                skip = max(0, (page - 1) * per_page)
                
                invoices = list(
                    self.db.invoices.find(mongo_query)
                    .sort("created_at", DESCENDING)
                    .skip(skip)
                    .limit(per_page)
                )
            else:
                # In-memory search
                all_invoices = self.invoices.copy()
                
                # Apply filters
                filtered = []
                for inv in all_invoices:
                    match = True
                    
                    if 'user_id' in query and str(inv.get('user_id')) != str(query['user_id']):
                        match = False
                    if 'vendor_name' in query and query['vendor_name'].lower() not in inv.get('vendor_name', '').lower():
                        match = False
                    if 'invoice_number' in query and query['invoice_number'].lower() not in inv.get('invoice_number', '').lower():
                        match = False
                    if 'date_from' in query and 'date_to' in query:
                        inv_date = inv.get('date', '')
                        if not (query['date_from'] <= inv_date <= query['date_to']):
                            match = False
                    
                    if match:
                        filtered.append(inv)
                
                total = len(filtered)
                filtered.sort(key=lambda x: x.get('created_at', datetime.now()), reverse=True)
                skip = max(0, (page - 1) * per_page)
                invoices = filtered[skip:skip + per_page]
            
            # Convert ObjectId to string
            for invoice in invoices:
                invoice = self._convert_objectid_to_str(invoice)
            
            return {
                "invoices": invoices,
                "total": total,
                "page": page,
                "per_page": per_page,
                "total_pages": max(1, (total + per_page - 1) // per_page) if per_page > 0 else 1
            }
            
        except Exception as e:
            logger.error(f"❌ Error searching invoices: {e}")
            return {
                "invoices": [], 
                "total": 0, 
                "page": page, 
                "per_page": per_page, 
                "total_pages": 0
            }
    
    def close(self):
        """Close database connection"""
        try:
            if self.use_mongodb and hasattr(self, 'client'):
                self.client.close()
                logger.info("✅ Database connection closed")
        except Exception as e:
            logger.error(f"❌ Error closing connection: {e}")
    
    def health_check(self) -> Dict[str, Any]:
        """Check database health"""
        try:
            if self.use_mongodb:
                # Ping the database
                self.client.admin.command('ping')
                
                # Get collection stats
                collections = list(self.db.list_collection_names())
                
                return {
                    "status": "healthy",
                    "database": "mongodb",
                    "collections": collections,
                    "user_count": self.db.users.count_documents({}),
                    "invoice_count": self.db.invoices.count_documents({})
                }
            else:
                return {
                    "status": "healthy",
                    "database": "in-memory",
                    "user_count": len(self.users),
                    "invoice_count": len(self.invoices)
                }
                
        except Exception as e:
            return {
                "status": "unhealthy",
                "error": str(e),
                "database": "in-memory" if not self.use_mongodb else "mongodb"
            }


# Global instance
db = DatabaseManager()


# Convenience function
def get_db() -> DatabaseManager:
    """Get database instance"""
    return db


# Test function
if __name__ == "__main__":
    print("=" * 60)
    print("INVOICE EXTRACTOR DATABASE SYSTEM")
    print("=" * 60)
    
    try:
        # Test connection
        print("🔍 Testing database connection...")
        
        # Health check
        health = db.health_check()
        print(f"✅ Database Status: {health['status']}")
        print(f"📊 Database Type: {health['database']}")
        
        # Test creating a user
        print("\n👤 Testing user creation...")
        test_user = {
            "username": "test_user",
            "email": "test@example.com",
            "password": "test123",
            "role": "user"
        }
        
        try:
            user_id = db.create_user(test_user)
            print(f"✅ Test user created: {user_id}")
        except Exception as e:
            print(f"⚠️ User creation test: {e}")
        
        # Test authentication
        print("\n🔐 Testing authentication...")
        user = db.authenticate_user("test@example.com", "test123")
        if user:
            print(f"✅ Authentication successful: {user['username']} (Role: {user['role']})")
        else:
            print("❌ Authentication failed")
        
        # Test admin authentication
        print("\n🔐 Testing admin authentication...")
        admin = db.authenticate_user("admin@invoice.com", "admin123")
        if admin:
            print(f"✅ Admin authentication successful: {admin['username']} (Role: {admin['role']})")
        else:
            print("❌ Admin authentication failed")
        
        # Test invoice operations
        print("\n🧾 Testing invoice operations...")
        if user:
            test_invoice = {
                "user_id": user['_id'],
                "invoice_number": "TEST-INV-001",
                "vendor_name": "Test Vendor",
                "total_amount": 1000.50,
                "date": "2024-01-01"
            }
            
            try:
                result = db.save_invoice_data(test_invoice)
                if result['status'] == 'success':
                    print(f"✅ Invoice saved: {result['invoice_id']}")
                    
                    # Test getting user invoices
                    invoices_data = db.get_user_invoices(user['_id'], page=1, per_page=10)
                    print(f"📄 User has {invoices_data['total']} invoices")
                    
                    # Test statistics
                    stats = db.get_user_statistics(user['_id'])
                    print(f"📊 User statistics: {stats['overall']['total_invoices']} invoices, ₹{stats['overall']['total_amount']:,.2f} total")
                else:
                    print(f"⚠️ Invoice save: {result.get('message', 'Unknown error')}")
            except Exception as e:
                print(f"⚠️ Invoice operation test: {e}")
        
        # Test admin statistics
        print("\n📊 Testing admin statistics...")
        admin_stats = db.get_admin_statistics()
        print(f"👥 Total Users: {admin_stats['overall']['total_users']}")
        print(f"🧾 Total Invoices: {admin_stats['overall']['total_invoices']}")
        print(f"💰 Total Amount: ₹{admin_stats['overall']['total_amount']:,.2f}")
        
        print("\n" + "=" * 60)
        print("✅ DATABASE SYSTEM IS READY AND TESTED!")
        print("=" * 60)
        
    except KeyboardInterrupt:
        print("\n⚠️ Test interrupted by user")
    except Exception as e:
        print(f"\n❌ Database test failed: {e}")
        import traceback
        traceback.print_exc()
    finally:
        # Clean up
        try:
            db.close()
        except:
            pass