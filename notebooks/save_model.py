import joblib
import pandas as pd

model = joblib.load("models/best_model.joblib")
print("Model loaded successfully!")

#Make predictions
new_customer = pd.DataFrame({
    "ID":[1],
    "LIMIT_BAL":[20000],
    "SEX":[2],
    "EDUCATION":[2],
    "MARRIAGE":[1],
    "AGE":[25],
    "PAY_0":[2],
    "PAY_2":[2],
    "PAY_3":[0],
    "PAY_4":[0],
    "PAY_5":[0],
    "PAY_6":[0],
    "BILL_AMT1":[3913],
    "BILL_AMT2":[3102],
    "BILL_AMT3":[689],
    "BILL_AMT4":[0],
    "BILL_AMT5":[0],
    "BILL_AMT6":[0],
    "PAY_AMT1":[0],
    "PAY_AMT2":[689],
    "PAY_AMT3":[0],
    "PAY_AMT4":[0],
    "PAY_AMT5":[0],
    "PAY_AMT6":[0]
})

#predict
prediction = model.predict(new_customer)
probability = model.predict_proba(new_customer)

print("Prediction:",prediction[0])
print("Default Probability:",probability[0][1])

