import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

# Import all algorithms
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

import warnings
warnings.filterwarnings('ignore')

print("=" * 80)
print("EMAIL SPAM DETECTION - LOADING DATASET FROM CSV")
print("=" * 80)

# Load dataset from CSV file
# Expected format: CSV file with columns 'label' and 'text' OR 'v1' and 'v2' (SMS Spam Collection format)
try:
    # Try to read the CSV file
    # Common dataset formats:
    # 1. spam.csv from SMS Spam Collection (columns: v1, v2)
    # 2. emails.csv from Email Spam dataset (columns: label, text)
    
    df = pd.read_csv('spam.csv', encoding='latin-1')
    
    print(f"\n✅ Dataset loaded successfully!")
    print(f"Dataset shape: {df.shape}")
    print(f"\nFirst few rows:")
    print(df.head())
    
    # Detect column names and standardize
    if 'v1' in df.columns and 'v2' in df.columns:
        # SMS Spam Collection format
        print("\n📱 Detected SMS Spam Collection Dataset format")
        df = df[['v1', 'v2']]  # Keep only relevant columns
        df.columns = ['label', 'text']
    elif 'Category' in df.columns and 'Message' in df.columns:
        # Alternative format
        print("\n📧 Detected Email Spam Dataset format")
        df.columns = ['label', 'text']
    elif 'spam' in df.columns and 'text' in df.columns:
        df.columns = ['label', 'text']
    elif 'label' in df.columns and 'text' in df.columns:
        print("\n✅ Dataset already in correct format")
    else:
        print(f"\n⚠️  Column names: {df.columns.tolist()}")
        print("Assuming first column is label and second column is text")
        df.columns = ['label', 'text']
    
    # Convert labels to binary (0 = ham/safe, 1 = spam)
    print(f"\n🏷️  Original labels: {df['label'].unique()}")
    df['label'] = df['label'].map({'ham': 0, 'spam': 1, 'Ham': 0, 'Spam': 1, 0: 0, 1: 1})
    
    # Remove any rows with missing values
    df = df.dropna()
    
    print(f"\n📊 Dataset Statistics:")
    print(f"Total emails: {len(df)}")
    print(f"Spam emails: {df['label'].sum()} ({df['label'].sum()/len(df)*100:.2f}%)")
    print(f"Safe emails: {len(df) - df['label'].sum()} ({(len(df) - df['label'].sum())/len(df)*100:.2f}%)")
    
    # Extract features and labels
    emails = df['text'].tolist()
    labels = df['label'].tolist()
    
except FileNotFoundError:
    print("\n❌ ERROR: spam.csv file not found!")
    print("\n📥 Please download one of these datasets from Kaggle:")
    print("   1. SMS Spam Collection Dataset")
    print("      URL: https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset")
    print("      File: spam.csv (5,574 messages)")
    print("\n   2. Email Spam Classification Dataset")
    print("      URL: https://www.kaggle.com/datasets/balaka18/email-spam-classification-dataset-csv")
    print("\n   3. Spam Mails Dataset")
    print("      URL: https://www.kaggle.com/datasets/venky73/spam-mails-dataset")
    print("\n📝 Instructions:")
    print("   - Download the dataset")
    print("   - Save as 'spam.csv' in the same folder as this script")
    print("   - Run this script again")
    exit(1)

except Exception as e:
    print(f"\n❌ ERROR loading dataset: {str(e)}")
    print("\nPlease check:")
    print("   - File format is CSV")
    print("   - File has proper encoding")
    print("   - Columns contain label and text data")
    exit(1)

# Convert text to vectors
print("\n" + "=" * 80)
print("FEATURE EXTRACTION - TF-IDF VECTORIZATION")
print("=" * 80)

vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)
X = vectorizer.fit_transform(emails)

print(f"\n✅ Text converted to {X.shape[1]} TF-IDF features")

# Split data into train and test
X_train, X_test, y_train, y_test = train_test_split(X, labels, test_size=0.2, random_state=42, stratify=labels)

print(f"\n📊 Data Split:")
print(f"Training Set: {len(y_train)} emails ({len(y_train)/len(labels)*100:.1f}%)")
print(f"Test Set: {len(y_test)} emails ({len(y_test)/len(labels)*100:.1f}%)")

# Define 5 algorithms to compare
algorithms = {
    "Naive Bayes": MultinomialNB(),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Support Vector Machine": SVC(kernel='linear', probability=True, random_state=42),
    "Decision Tree": DecisionTreeClassifier(random_state=42)
}

print("\n" + "=" * 80)
print("TRAINING AND EVALUATING 5 ALGORITHMS")
print("=" * 80)

results = {}

# Train and evaluate each algorithm
for name, model in algorithms.items():
    print(f"\n\n{'='*80}")
    print(f"ALGORITHM: {name}")
    print('='*80)
    
    # Train the model
    print("Training model...")
    model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = model.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    
    # Store results
    results[name] = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'model': model
    }
    
    # Print metrics
    print(f"\n✅ Training completed!")
    print(f"\nEvaluation Metrics:")
    print(f"  Accuracy  : {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"  Precision : {precision:.4f} ({precision*100:.2f}%)")
    print(f"  Recall    : {recall:.4f} ({recall*100:.2f}%)")
    print(f"  F1-Score  : {f1:.4f} ({f1*100:.2f}%)")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = cm.ravel()
    
    print(f"\nConfusion Matrix:")
    print(f"  True Negative (Safe predicted as Safe)   : {tn}")
    print(f"  False Positive (Safe predicted as Spam)  : {fp}")
    print(f"  False Negative (Spam predicted as Safe)  : {fn}")
    print(f"  True Positive (Spam predicted as Spam)   : {tp}")

# Find the best algorithm
print("\n\n" + "="*80)
print("FINAL COMPARISON - ALL ALGORITHMS")
print("="*80)
print(f"\n{'Algorithm':<30} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
print("-"*80)

for name, metrics in results.items():
    print(f"{name:<30} {metrics['accuracy']:.4f}      {metrics['precision']:.4f}      {metrics['recall']:.4f}      {metrics['f1_score']:.4f}")

# Determine best algorithm based on F1-score (better metric for imbalanced data)
best_algorithm = max(results.items(), key=lambda x: x[1]['f1_score'])
best_name = best_algorithm[0]
best_metrics = best_algorithm[1]

print("\n" + "="*80)
print("🏆 BEST ALGORITHM SELECTED")
print("="*80)
print(f"\nAlgorithm: {best_name}")
print(f"Accuracy: {best_metrics['accuracy']:.4f} ({best_metrics['accuracy']*100:.2f}%)")
print(f"Precision: {best_metrics['precision']:.4f} ({best_metrics['precision']*100:.2f}%)")
print(f"Recall: {best_metrics['recall']:.4f} ({best_metrics['recall']*100:.2f}%)")
print(f"F1-Score: {best_metrics['f1_score']:.4f} ({best_metrics['f1_score']*100:.2f}%)")

print(f"\n✅ {best_name} has been selected as the best model for spam detection!")
print(f"✅ This model achieved F1-Score of {best_metrics['f1_score']*100:.2f}%")

# Save the best model and vectorizer
best_model = best_metrics['model']
joblib.dump(vectorizer, "vectorizer.pkl")
joblib.dump(best_model, "spam_model.pkl")

# Save model metadata
model_info = {
    'algorithm': best_name,
    'accuracy': best_metrics['accuracy'],
    'precision': best_metrics['precision'],
    'recall': best_metrics['recall'],
    'f1_score': best_metrics['f1_score'],
    'dataset_size': len(labels),
    'training_size': len(y_train),
    'test_size': len(y_test)
}
joblib.dump(model_info, "model_info.pkl")

print(f"\n📁 Files saved:")
print(f"  - vectorizer.pkl (TF-IDF Vectorizer)")
print(f"  - spam_model.pkl ({best_name} Model)")
print(f"  - model_info.pkl (Model metadata)")

print("\n" + "="*80)
print("🎉 TRAINING COMPLETED SUCCESSFULLY!")
print("="*80)
print("\nNext steps:")
print("  1. Run: uvicorn main:app --reload --port 8000")
print("  2. Open: http://localhost:8000/docs")
print("  3. Test the API with your emails!")