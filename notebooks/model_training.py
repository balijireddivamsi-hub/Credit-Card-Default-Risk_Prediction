import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report
from preprocessing import create_preprocessor

#load the dataset
df = pd.read_csv("data/credit_card.csv")

#Separate X and y
target = "default"
X = df.drop(columns=[target])
y = df[target]

#Identify columns
numeric_cols =X.select_dtypes(include="number").columns.tolist()

categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

#Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

#reuser preprocessor
preprocessor = create_preprocessor(
    numeric_cols,
    categorical_cols
)

#create models
models = {
    "Logistic Regression":LogisticRegression(max_iter=1000),
    "Decision Tree":DecisionTreeClassifier(
        max_depth=5, random_state=42
    ),
    "Random Forest":RandomForestClassifier(
        n_estimators=100, random_state=42
    ),
    "KNN":KNeighborsClassifier(
        n_neighbors=5
    ),
    "SVM":SVC(
        kernel="rbf",
        C=1.0
    )
}

#train and evalute
trained_models = {}
for name, classifier in models.items():
    pipeline = Pipeline([
        ("Preprocessing", preprocessor),
        ("classifier",classifier)
    ])
    pipeline.fit(X_train, y_train)
    
    #save trained pipeline in dictionary
    trained_models[name] = pipeline
    
    predictions = pipeline.predict(X_test)
    
    print("\nModel:",name)
    print("Accuracy:",accuracy_score(y_test, predictions))
    print("Classification Report:")
    print(classification_report(y_test, predictions))
    
import os
import joblib
os.makedirs("models", exist_ok=True)

joblib.dump(trained_models, "models/trained_models.joblib")

joblib.dump((X_test, y_test), "models/test_data.joblib")

print("Models Saved Successfully")
