"""
Invoice Classification Model - Model 5
"""

import joblib
import os
from typing import Tuple, List, Dict

try:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import LabelEncoder
    from sklearn.metrics import accuracy_score
    ML_AVAILABLE = True
except ImportError:
    ML_AVAILABLE = False
    print("Warning: ML libraries not installed")


class InvoiceClassifier:
    """Invoice Type Classification Model"""
    
    def __init__(self):
        self.is_available = ML_AVAILABLE
        self.classifier = None
        self.vectorizer = None
        self.label_encoder = None
        
        if ML_AVAILABLE:
            self._initialize_model()
    
    def _initialize_model(self):
        """Initialize and train the classifier"""
        print("🔄 Initializing Classification Model...")
        
        # Training data
        training_data = [
            ("INV-001 Grocery Store Fresh Vegetables Fruits Milk Bread", "retail"),
            ("Medical Supplies Hospital Pharmacy Medicines Equipment", "medical"),
            ("Hotel Stay Room Service Food Beverage Accommodation", "hotel"),
            ("Electricity Bill Water Bill Internet Service Utility", "utility"),
            ("Consulting Services Freelance Work Professional Service", "service"),
            ("Supermarket Shopping Mart Retail Store Purchase", "retail"),
            ("Doctor Appointment Clinic Visit Medical Checkup", "medical"),
            ("Restaurant Dinner Cafe Coffee Lunch Breakfast", "hotel"),
            ("Mobile Bill Broadband Service Telecom Phone", "utility"),
            ("Cleaning Service Maintenance Repair Technical", "service"),
        ]
        
        texts = [data[0] for data in training_data]
        labels = [data[1] for data in training_data]
        
        try:
            # Create TF-IDF features
            self.vectorizer = TfidfVectorizer(max_features=100, ngram_range=(1, 2))
            X = self.vectorizer.fit_transform(texts)
            
            # Encode labels
            self.label_encoder = LabelEncoder()
            y = self.label_encoder.fit_transform(labels)
            
            # Train Random Forest classifier
            self.classifier = RandomForestClassifier(
                n_estimators=100, 
                random_state=42
            )
            self.classifier.fit(X, y)
            
            # Training accuracy
            train_pred = self.classifier.predict(X)
            train_acc = accuracy_score(y, train_pred)
            print(f"✅ Classification Model Trained (Accuracy: {train_acc:.1%})")
            
        except Exception as e:
            print(f"⚠️ Classification model training error: {e}")
            self.classifier = None
    
    def classify(self, text: str, vendor_name: str = "") -> Tuple[str, float]:
        """Classify invoice type"""
        # Default values
        invoice_type = "other"
        confidence = 0.5
        
        combined_text = f"{text} {vendor_name}".lower()
        
        # Use ML classifier if available
        if self.classifier and self.vectorizer and ML_AVAILABLE:
            try:
                features = self.vectorizer.transform([combined_text])
                prediction = self.classifier.predict(features)[0]
                probabilities = self.classifier.predict_proba(features)[0]
                
                invoice_type = self.label_encoder.inverse_transform([prediction])[0]
                confidence = probabilities[prediction]
                
                if confidence < 0.6:
                    # Fallback to keyword-based classification
                    keyword_type, keyword_confidence = self._classify_by_keywords(combined_text)
                    confidence = max(confidence, keyword_confidence * 0.8)
                    if keyword_confidence > 0.6:
                        invoice_type = keyword_type
                        
            except Exception as e:
                print(f"⚠️ ML classification error: {e}")
                invoice_type, confidence = self._classify_by_keywords(combined_text)
        else:
            # Keyword-based classification
            invoice_type, confidence = self._classify_by_keywords(combined_text)
        
        return invoice_type, confidence
    
    def _classify_by_keywords(self, text: str) -> Tuple[str, float]:
        """Classify using keyword matching"""
        text_lower = text.lower()
        
        # Invoice type keywords
        type_keywords = {
            'retail': ['shop', 'store', 'mart', 'supermarket', 'grocery', 'retail', 'super market'],
            'medical': ['hospital', 'clinic', 'pharmacy', 'medical', 'doctor', 'medicine', 'health'],
            'hotel': ['hotel', 'restaurant', 'cafe', 'food', 'lodging', 'accommodation', 'resort'],
            'utility': ['electricity', 'water', 'gas', 'internet', 'mobile', 'broadband', 'utility'],
            'service': ['service', 'consulting', 'freelance', 'maintenance', 'repair', 'technical'],
            'education': ['school', 'college', 'university', 'education', 'tuition', 'course'],
            'transportation': ['taxi', 'uber', 'train', 'bus', 'flight', 'transport', 'travel']
        }
        
        scores = {}
        
        for inv_type, keywords in type_keywords.items():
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
    
    def get_type_probabilities(self, text: str, vendor_name: str = "") -> Dict[str, float]:
        """Get probabilities for all invoice types"""
        combined_text = f"{text} {vendor_name}".lower()
        
        if self.classifier and self.vectorizer and ML_AVAILABLE:
            try:
                features = self.vectorizer.transform([combined_text])
                probabilities = self.classifier.predict_proba(features)[0]
                
                result = {}
                for i, prob in enumerate(probabilities):
                    type_name = self.label_encoder.inverse_transform([i])[0]
                    result[type_name] = round(float(prob), 3)
                
                return result
            except:
                pass
        
        # Fallback to keyword-based probabilities
        return self._keyword_probabilities(combined_text)
    
    def _keyword_probabilities(self, text: str) -> Dict[str, float]:
        """Get probabilities based on keyword matching"""
        text_lower = text.lower()
        
        type_keywords = {
            'retail': ['shop', 'store', 'mart', 'supermarket'],
            'medical': ['hospital', 'clinic', 'pharmacy'],
            'hotel': ['hotel', 'restaurant', 'cafe'],
            'utility': ['electricity', 'water', 'internet'],
            'service': ['service', 'consulting', 'maintenance'],
            'other': []
        }
        
        scores = {}
        total_score = 0
        
        for inv_type, keywords in type_keywords.items():
            score = 0
            for keyword in keywords:
                if keyword in text_lower:
                    score += 1
            
            scores[inv_type] = score
            total_score += score
        
        # Convert to probabilities
        probabilities = {}
        for inv_type, score in scores.items():
            if total_score > 0:
                probabilities[inv_type] = round(score / total_score, 3)
            else:
                probabilities[inv_type] = 0.0
        
        # Ensure "other" has some probability
        if probabilities.get('other', 0) < 0.1:
            probabilities['other'] = 0.1
        
        return probabilities
    
    def save(self, path: str = "models/"):
        """Save trained models"""
        if not ML_AVAILABLE:
            return
        
        os.makedirs(path, exist_ok=True)
        
        if self.classifier:
            joblib.dump(self.classifier, os.path.join(path, "classifier.pkl"))
        if self.vectorizer:
            joblib.dump(self.vectorizer, os.path.join(path, "vectorizer.pkl"))
        if self.label_encoder:
            joblib.dump(self.label_encoder, os.path.join(path, "label_encoder.pkl"))
    
    def load(self, path: str = "models/"):
        """Load trained models"""
        if not ML_AVAILABLE:
            return
        
        if os.path.exists(os.path.join(path, "classifier.pkl")):
            self.classifier = joblib.load(os.path.join(path, "classifier.pkl"))
        if os.path.exists(os.path.join(path, "vectorizer.pkl")):
            self.vectorizer = joblib.load(os.path.join(path, "vectorizer.pkl"))
        if os.path.exists(os.path.join(path, "label_encoder.pkl")):
            self.label_encoder = joblib.load(os.path.join(path, "label_encoder.pkl"))