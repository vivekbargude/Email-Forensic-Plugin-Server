from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import joblib
import numpy as np

import csv
import os



DATASET_FILE = "feedback_dataset.csv"
# Load ML model & vectorizer
vectorizer = joblib.load("vectorizer.pkl")
model = joblib.load("spam_model.pkl")

app = FastAPI(title="Email Forensic Server", version="2.0")

# ============= CORS MIDDLEWARE FOR CHROME EXTENSION =============
# This allows Chrome extension to make requests to this server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins (including Chrome extensions)
    allow_credentials=True,
    allow_methods=["*"],  # Allows all HTTP methods
    allow_headers=["*"],  # Allows all headers
)
# ================================================================

class FeedbackData(BaseModel):
    subject: str
    body: str
    model_prediction: str
    user_feedback: str
    final_label: str
    spam_probability: float
    suspicious_keywords: list
    timestamp: str

@app.post("/feedback")
def receive_feedback(data: FeedbackData):
    file_exists = os.path.isfile(DATASET_FILE)

    with open(DATASET_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow([
                "subject",
                "body",
                "model_prediction",
                "user_feedback",
                "final_label",
                "spam_probability",
                "suspicious_keywords",
                "timestamp"
            ])

        writer.writerow([
            data.subject,
            data.body,
            data.model_prediction,
            data.user_feedback,
            data.final_label,
            data.spam_probability,
            ", ".join(data.suspicious_keywords),
            data.timestamp
        ])

    return {"status": "success", "message": "Feedback stored successfully"}



class EmailData(BaseModel):
    subject: str
    body: str

def extract_top_keywords(text, top_n=5):
    """
    Extract suspicious keywords based on TF-IDF scores.
    Works with Naive Bayes and other models.
    """
    # Transform email into vector
    X = vectorizer.transform([text])
    
    # Get feature importance scores
    feature_names = vectorizer.get_feature_names_out()
    scores = X.toarray()[0]
    
    # Get top keyword indices based on TF-IDF scores
    top_indices = scores.argsort()[-top_n:][::-1]
    
    # Map indices to words (only include non-zero scores)
    keywords = [feature_names[i] for i in top_indices if scores[i] > 0]
    
    return keywords

@app.get("/")
def root():
    """
    Root endpoint with API information
    """
    return {
        "message": "Email Forensic Server - Spam Detection API",
        "status": "online",
        "model": "Naive Bayes (Best Performer)",
        "version": "2.0",
        "endpoints": {
            "/analyze-email": "POST - Analyze email for spam",
            "/model-info": "GET - View model details",
            "/health": "GET - Check server health"
        }
    }

@app.get("/health")
def health_check():
    """
    Health check endpoint for Chrome extension
    """
    try:
        # Check if model and vectorizer are loaded
        test_text = "test"
        test_vector = vectorizer.transform([test_text])
        test_pred = model.predict_proba(test_vector)
        
        return {
            "status": "healthy",
            "model_loaded": True,
            "vectorizer_loaded": True
        }
    except Exception as e:
        return {
            "status": "error",
            "message": str(e)
        }

@app.get("/model-info")
def model_info():
    """
    Returns information about the trained model
    """
    try:
        # Try to load model metadata if available
        model_metadata = joblib.load("model_info.pkl")
        return {
            "selected_model": model_metadata.get('algorithm', 'Unknown'),
            "accuracy": f"{model_metadata.get('accuracy', 0)*100:.2f}%",
            "precision": f"{model_metadata.get('precision', 0)*100:.2f}%",
            "recall": f"{model_metadata.get('recall', 0)*100:.2f}%",
            "f1_score": f"{model_metadata.get('f1_score', 0)*100:.2f}%",
            "dataset_size": model_metadata.get('dataset_size', 'Unknown'),
            "training_size": model_metadata.get('training_size', 'Unknown'),
            "test_size": model_metadata.get('test_size', 'Unknown')
        }
    except:
        # Fallback if metadata not available
        return {
            "selected_model": "Naive Bayes / Best Algorithm",
            "feature_extraction": "TF-IDF Vectorization",
            "status": "Model loaded successfully",
            "note": "Train model with train_model_with_dataset.py for detailed metrics"
        }

@app.post("/analyze-email")
def analyze(email: EmailData):
    """
    Analyze email for spam/malicious content
    
    Args:
        email: EmailData object with subject and body
        
    Returns:
        Dictionary with spam probability, classification, and suspicious keywords
    """
    try:
        # Combine subject and body
        text = email.subject + " " + email.body
        
        # Handle empty input
        if not text.strip():
            return {
                "error": True,
                "message": "Email subject and body are empty"
            }

        # 1. Predict spam probability
        vector = vectorizer.transform([text])
        spam_prob = model.predict_proba(vector)[0][1]

        # 2. Extract suspicious keywords
        keywords = extract_top_keywords(text)

        # 3. Determine confidence level
        if spam_prob > 0.8 or spam_prob < 0.2:
            confidence = "HIGH"
        elif spam_prob > 0.6 or spam_prob < 0.4:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"

        response = {
            "spam_probability": round(float(spam_prob), 3),
            "result": "SPAM" if spam_prob > 0.5 else "SAFE",
            "confidence": confidence,
            "suspicious_keywords": keywords,
            "model_used": "Naive Bayes",
            "timestamp": None  # Can add timestamp if needed
        }

        return response
        
    except Exception as e:
        return {
            "error": True,
            "message": f"Analysis failed: {str(e)}"
        }

# Example test emails for demonstration
@app.get("/test-examples")
def test_examples():
    """
    Returns example emails for testing the API
    """
    return {
        "spam_examples": [
            {
                "subject": "Urgent! Update your password now",
                "body": "Your account has been compromised. Click here immediately to verify."
            },
            {
                "subject": "You've won $1,000,000!",
                "body": "Congratulations! Click this link to claim your prize now. Limited time offer!"
            },
            {
                "subject": "Get cheap pills now",
                "body": "Discount medications available. No prescription needed. Buy now!"
            }
        ],
        "safe_examples": [
            {
                "subject": "Meeting agenda for tomorrow",
                "body": "Hi team, please find attached the agenda for our quarterly review meeting."
            },
            {
                "subject": "Invoice #12345",
                "body": "Thank you for your recent purchase. Please find your invoice attached."
            },
            {
                "subject": "Project update",
                "body": "Here's the latest update on our project timeline and deliverables."
            }
        ]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)