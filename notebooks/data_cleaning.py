import pandas as pd
import numpy as np
df = pd.read_csv("data/credit_card.csv")

#checking missing values
print(df.isnull().sum())

#checking Total missing values
print(df.isnull().sum().sum())

#check missing perecentage
missing_percentage = (
    df.isnull().mean() * 100
)
print(missing_percentage)

 #visualize missing values
import seaborn as sns
import matplotlib.pyplot as plt

plt.figure(figsize=(12,6))
sns.heatmap(
    df.isnull(),
    cbar=False,
    yticklabels=False
)
plt.title("Missing Values Visualization")
plt.show()

#check Duplicate Records
print(df.duplicated().sum())

#display duplicate rows 
duplicates = df[df.duplicated()]
print(duplicates)

#if duplicates records are there remove 
df = df.drop_duplicates()

print(df['ID'].duplicated().sum())

#outlier detection
Q1 = df['LIMIT_BAL'].quantile(0.25)
Q3 = df['LIMIT_BAL'].quantile(0.75)
IQR = Q3 - Q1
lower_bound = Q1 - 1.5 *IQR
upper_bound = Q3 + 1.5 *IQR
print("Lower Bound:",lower_bound)
print("Upper Bound:",upper_bound)

#Identify outliers
outliers = df[
    (df['LIMIT_BAL']<lower_bound) |
    (df['LIMIT_BAL']>upper_bound)
]
print(outliers)

#outliers visualize using Boxplot
sns.boxplot(x=df['LIMIT_BAL'])
plt.title("Credit Limit Outlier Detection")
plt.show()

#invalid values Handling
invalid_age = df[df["AGE"] < 0]
print(invalid_age)

print(df['AGE'].min())
print(df['AGE'].max())