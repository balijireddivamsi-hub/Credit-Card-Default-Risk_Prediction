import numpy as np
import pandas as pd

df = pd.read_csv("data/credit_card.csv")
print(df)

#understanding dataset using pandas functions
print(df.head())

print(df.tail())

#shape -> Number of rows and columns
print(df.shape)

df.shape[0] #rows
df.shape[1]  #columns

#columns column names
print(df.columns)

#dataset structure
print(df.info())

#statistical summary
print(df.describe())

#Data types
print(df.dtypes)

numerical_features = df.select_dtypes(
    include=["int64","float64"]
).columns
categorical_features = df.select_dtypes(
    include=["object","category","bool"]
).columns

print("Numerical Features:")
print(numerical_features)

print("Categorical Features:")
print(categorical_features)

print(df['default'].unique())

print(df["default"].value_counts())

#checking missing values
print(df.isnull().sum())

#check missing perecentage
missing_percentage = (
    df.isnull().mean() * 100
)
print(missing_percentage)

#check duplicate records
print(df.duplicated().sum())

#understand unique values
print(df['EDUCATION'].unique())

print(df['EDUCATION'].value_counts())