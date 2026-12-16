import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

#Load cleaned dataset
df = pd.read_csv('data/credit_card.csv')
print(df.head())

#1.Univariate Analysis
#histplot  numerical data distribution example:age
plt.figure(figsize=(8,5))
sns.histplot(
    data=df,
    x="AGE",
    bins=20,
    kde=True
)
plt.title("Customer Age Distribution")
plt.xlabel("age")
plt.ylabel("number of customers")
plt.show()

#Countplot usiing categorical values frequency example:education
plt.figure(figsize=(8,5))
sns.countplot(
    data=df,
    x="EDUCATION"
)
plt.title("EDUCATION Distribution")
plt.show()

#boxplot understand the potential outliers
plt.figure(figsize=(8,5))
sns.boxplot(
    data=df,
    x="LIMIT_BAL"
)
plt.title("Credit Limit Distribution")
plt.show()

#2.Bivariate Analysis
#Scatter plot suppose relationship between age and credit limit
plt.figure(figsize=(8,5))
sns.scatterplot(
    data=df,
    x="AGE",
    y="LIMIT_BAL"
)
plt.title("Age vs Credit Limit")
plt.show()

#Boxplot feature vs target
plt.figure(figsize=(8,5))
sns.boxplot(
    data=df,
    x="default",
    y="LIMIT_BAL"
)
plt.title("Credit Limit Vs default status")
plt.xlabel("Default Status")
plt.ylabel("Credit Limit")
plt.show()

#Countplot-Target Analysis
plt.figure(figsize=(7,5))
sns.countplot(
    data=df,
    x="default"
)
plt.title("Default vs Non Default")
plt.xlabel("Default Status")
plt.ylabel("Customer Count")
plt.show()

#3.Multivariate Analysis -> Now 3 varibles or more than 3 variables analyze the relationship
#correlation matrix
correlation = df.corr(
    numeric_only=True
)
print(correlation)

#correlation heatmap
plt.figure(figsize=(14,10))
sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)
plt.title("Correlation Heatmap")
plt.show()


#Pairplot ->pairplot is visualize the relationship between multiple numerical features
sns.pairplot(
    df[
        ["AGE","LIMIT_BAL","default"]
    ],
    hue="default"
)
plt.show()

#countplot using payment history analysis
sns.countplot(
    data=df,
    x="PAY_0",
    hue="default"
)
plt.title("Payment Status vs default")
plt.show()

