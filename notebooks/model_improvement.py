import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from preprocessing import create_preprocessor
#load the dataset
df = pd.read_csv("data/credit_card.csv")

#Separate X and y
target = "default"
X = df.drop(columns=[target])
y = df[target].map({"N":0,"Y":1})

#Identify columns
numeric_cols =X.select_dtypes(include="number").columns.tolist()

categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

#Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

preprocessor = create_preprocessor(numeric_cols, categorical_cols)

#five models and hyperparameters
models = {
    "Logistic Regression":{
        "model":LogisticRegression(max_iter=2000,class_weight="balanced"),
        "params":{
            "classifier__C":[0.1,1,10]
        }
    },
    "Decision Tree":{
        "model":DecisionTreeClassifier(random_state=42, class_weight="balanced"),
        "params":{
            "classifier__max_depth":[3,5,7],
            "classifier__min_samples_split":[2, 10]
        }
    },
    "Random Forest":{
        "model":RandomForestClassifier(random_state=42, class_weight="balanced",n_jobs=1),
        "params":{
            "classifier__n_estimators":[100, 200],
            "classifier__max_depth":[5,10, None]
        }
    },
    "KNN":{
        "model":KNeighborsClassifier(),
        "params":{
            "classifier__n_neighbors":[3,5,7],
            "classifier__weights":["uniform","distance"]
        }
    },
    "SVM":{
        "model":CalibratedClassifierCV(
            estimator=SVC(
                C=1,
                cache_size=1000,
                class_weight="balanced"
            ),
            method="sigmoid",
            cv=3,
            ensemble=False
        ),
        "params":{
            "classifier__estimator__C":[0.1,1,10],
            "classifier__estimator__kernel":["rbf"],
            "classifier__estimator__gamma":["scale"]
        }
      
    }
}

results = []

#gridSearchCv for all models
for name, config in models.items():
    print("\nTraining:",name)
    pipeline = Pipeline([
        ("preprocessing",preprocessor),
        ("classifier",config['model'])
    ])
    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=config['params'],
        cv=3,
        scoring="f1",
        n_jobs=1,
        verbose=2,
        error_score="raise"
    )
    grid.fit(X_train, y_train)
    
    #best model
    best_model = grid.best_estimator_
    
    #predictions
    predictions = best_model.predict(X_test)
    
    #probability
    probability = best_model.predict_proba(X_test)[:, 1]
       
   # Evaluation
    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions, zero_division=0
    )

    recall = recall_score(
        y_test, predictions, zero_division=0
    )

    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    auc = roc_auc_score(y_test, probability)

    results.append({
        "Model": name,
        "Best CV F1": grid.best_score_,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC AUC": auc,
        "Best Parameters": grid.best_params_
    })

    print("Best Parameters:", grid.best_params_)
    print("Best CV F1:", grid.best_score_)
    print("Test Accuracy:", accuracy)
    print("Test Precision:", precision)
    print("Test Recall:", recall)
    print("Test F1:", f1)
    print("Test ROC-AUC:", auc)

# 11. Compare all models
results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="F1 Score",
    ascending=False
)

print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))

# 12. Save results
results_df.to_csv(
    "models/model_improvement_results.csv",
    index=False
)
print("\nResults saved successfully!")

import joblib
import os

#create the models folder 
os.makedirs("models", exist_ok=True)

#save best model
joblib.dump(best_model, "models/best_model.joblib")

print("Model Saved Successfully")