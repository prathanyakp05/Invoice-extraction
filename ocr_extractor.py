"""
OCR Extraction Model - Model 1
"""

import cv2
import numpy as np
import pdf2image
from datetime import datetime
from typing import Tuple, Optional
import os

try:
    import pytesseract
    TESSERACT_AVAILABLE = True
except ImportError:
    TESSERACT_AVAILABLE = False
    print("Warning: pytesseract not installed. OCR will not work.")


class OCRExtractor:
    """OCR Text Extraction using Tesseract"""
    
    def __init__(self, tesseract_path: Optional[str] = None):
        self.is_available = TESSERACT_AVAILABLE
        
        if tesseract_path and TESSERACT_AVAILABLE:
            pytesseract.pytesseract.tesseract_cmd = tesseract_path
        
        if TESSERACT_AVAILABLE:
            self.engine = pytesseract
        else:
            self.engine = None
    
    def extract_text(self, file_path: str, is_pdf: bool = False) -> Tuple[str, float]:
        """Extract text using Tesseract OCR"""
        start_time = datetime.now()
        
        if not self.is_available or not self.engine:
            return "", 0.0
        
        try:
            if is_pdf or file_path.lower().endswith('.pdf'):
                return self._process_pdf(file_path)
            else:
                return self._process_image(file_path)
                
        except Exception as e:
            print(f"❌ OCR Extraction Error: {e}")
            return "", 0.0
    
    def _process_pdf(self, pdf_path: str) -> Tuple[str, float]:
        """Process PDF file"""
        try:
            images = pdf2image.convert_from_path(pdf_path)
            all_text = []
            
            for img in images:
                open_cv_image = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
                processed_img = self._preprocess_image(open_cv_image)
                text = self.engine.image_to_string(processed_img, config='--psm 6')
                all_text.append(text)
            
            full_text = '\n'.join(all_text)
            processing_time = (datetime.now() - start_time).total_seconds()
            
            # Calculate confidence based on text quality
            confidence = self._calculate_ocr_confidence(full_text)
            
            print(f"📄 PDF processed: {len(images)} pages, {len(full_text)} chars")
            
            return full_text, confidence
            
        except Exception as e:
            print(f"⚠️ PDF processing error: {e}")
            return "", 0.0
    
    def _process_image(self, image_path: str) -> Tuple[str, float]:
        """Process image file"""
        try:
            img = cv2.imread(image_path)
            if img is None:
                raise ValueError(f"Cannot read image: {image_path}")
            
            processed_img = self._preprocess_image(img)
            full_text = self.engine.image_to_string(processed_img, config='--psm 6')
            
            processing_time = (datetime.now() - start_time).total_seconds()
            confidence = self._calculate_ocr_confidence(full_text)
            
            print(f"🖼️ Image processed: {len(full_text)} chars in {processing_time:.1f}s")
            
            return full_text, confidence
            
        except Exception as e:
            print(f"⚠️ Image processing error: {e}")
            return "", 0.0
    
    def _preprocess_image(self, img):
        """Preprocess image for better OCR"""
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        
        # Apply thresholding
        _, thresh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        
        # Optional: denoise
        # thresh = cv2.medianBlur(thresh, 3)
        
        return thresh
    
    def _calculate_ocr_confidence(self, text: str) -> float:
        """Calculate confidence based on text quality"""
        if not text:
            return 0.0
        
        lines = text.split('\n')
        non_empty_lines = [line for line in lines if line.strip()]
        
        if not non_empty_lines:
            return 0.0
        
        # Calculate average line length
        avg_line_length = sum(len(line) for line in non_empty_lines) / len(non_empty_lines)
        
        # Check for common invoice keywords
        invoice_keywords = ['invoice', 'bill', 'total', 'date', 'amount', 'tax']
        keyword_hits = sum(1 for keyword in invoice_keywords if keyword in text.lower())
        
        # Calculate confidence
        length_confidence = min(len(text) / 1000, 1.0)  # Normalize by 1000 chars
        line_confidence = min(avg_line_length / 30, 1.0)  # Normalize by 30 chars per line
        keyword_confidence = min(keyword_hits / 3, 1.0)  # Normalize by 3 keywords
        
        # Weighted average
        confidence = (length_confidence * 0.3 + 
                     line_confidence * 0.3 + 
                     keyword_confidence * 0.4)
        
        return min(max(confidence, 0.1), 0.95)