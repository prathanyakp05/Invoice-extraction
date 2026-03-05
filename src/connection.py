"""
Database Connection Manager
"""

import logging
from pymongo import MongoClient, ASCENDING, DESCENDING
from pymongo.errors import ConnectionFailure
import gridfs
from bson import ObjectId
from datetime import datetime

from .config import DatabaseConfig

logger = logging.getLogger(__name__)


class DatabaseManager:
    """
    Main database connection manager
    """
    
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super(DatabaseManager, cls).__new__(cls)
            cls._instance._initialize()
        return cls._instance
    
    def _initialize(self):
        """Initialize MongoDB connection"""
        try:
            # Connect to MongoDB
            self.client = MongoClient(
                DatabaseConfig.MONGODB_URI,
                **DatabaseConfig.CONNECTION_PARAMS
            )
            
            # Test connection
            self.client.admin.command('ping')
            
            # Set database
            self.db = self.client[DatabaseConfig.DB_NAME]
            
            # Initialize GridFS
            self.fs = gridfs.GridFS(self.db)
            
            # Initialize collections
            self._initialize_collections()
            
            logger.info(f"✅ Database connected: {DatabaseConfig.DB_NAME}")
            
        except ConnectionFailure as e:
            logger.error(f"❌ MongoDB connection failed: {e}")
            raise
        except Exception as e:
            logger.error(f"❌ Database initialization error: {e}")
            raise
    
    def _initialize_collections(self):
        """Initialize all required collections"""
        for coll_name in DatabaseConfig.COLLECTIONS.values():
            if coll_name not in self.db.list_collection_names():
                try:
                    self.db.create_collection(coll_name)
                    logger.info(f"✅ Created collection: {coll_name}")
                except Exception as e:
                    logger.warning(f"⚠️ Could not create collection {coll_name}: {e}")
    
    def get_collection(self, collection_name: str):
        """Get a collection by name"""
        if collection_name in DatabaseConfig.COLLECTIONS.values():
            return self.db[collection_name]
        raise ValueError(f"Invalid collection name: {collection_name}")
    
    def close(self):
        """Close database connection"""
        try:
            if hasattr(self, 'client'):
                self.client.close()
                logger.info("✅ Database connection closed")
        except Exception as e:
            logger.error(f"❌ Error closing connection: {e}")