import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
import joblib

try:
    trained_models = joblib.load("models/trained_models.joblib")
    print("Trained models loaded successfully!")

    print("Available models:")
    print(trained_models.keys())

    X_test, y_test = joblib.load("models/test_data.joblib")
    print("Test data loaded successfully!")

except Exception as e:
    print("Error:", repr(e))
    
results = []
for name, model in trained_models.items():
    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, pos_label='Y', zero_division=0)
    recall = recall_score(y_test, predictions, pos_label='Y', zero_division=0)
    f1 = f1_score(y_test, predictions, pos_label='Y', zero_division=0)
    
    print("\nModel:",model)
    print("Accuracy:",accuracy)
    print("Precision:",precision)
    print("Recall:",recall)
    print("F1 Score:",f1)
    
    print("Confusion Matrix:")
    print(confusion_matrix(y_test, predictions))
    
    print("Classification Report:")
    print(classification_report(y_test, predictions))
    
    results.append({
        "Model":name,
        "Accuracy":accuracy,
        "Precision":precision,
        "Recall":recall,
        "F1 Score":f1
    })
    results_df = pd.DataFrame(results)
    print("\nFinal Model Comparision:")
    print(results_df)    