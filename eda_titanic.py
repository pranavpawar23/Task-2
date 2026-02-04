# ----------------------------------
# Titanic Dataset: Data Cleaning + EDA
# ----------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load Dataset
df = pd.read_csv("train.csv")

print("First 5 rows of dataset:")
print(df.head())

# 2. Dataset Information
print("\nDataset Info:")
print(df.info())

print("\nStatistical Summary:")
print(df.describe())

# 3. Check Missing Values
print("\nMissing Values:")
print(df.isnull().sum())

# 4. Data Cleaning
# Fill missing Age with median
df['Age'].fillna(df['Age'].median(), inplace=True)

# Fill missing Embarked with most frequent value
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Drop Cabin column (too many missing values)
df.drop(columns=['Cabin'], inplace=True)

print("\nMissing Values After Cleaning:")
print(df.isnull().sum())

# ----------------------------------
# Exploratory Data Analysis (EDA)
# ----------------------------------

# 5. Survival Count
df['Survived'].value_counts().plot(kind='bar')
plt.xlabel("Survived (0 = No, 1 = Yes)")
plt.ylabel("Count")
plt.title("Survival Count")
plt.show()

# 6. Survival Rate by Gender
gender_survival = df.groupby('Sex')['Survived'].mean()
gender_survival.plot(kind='bar')
plt.xlabel("Gender")
plt.ylabel("Survival Rate")
plt.title("Survival Rate by Gender")
plt.show()

# 7. Survival Rate by Passenger Class
class_survival = df.groupby('Pclass')['Survived'].mean()
class_survival.plot(kind='bar')
plt.xlabel("Passenger Class")
plt.ylabel("Survival Rate")
plt.title("Survival Rate by Passenger Class")
plt.show()

# 8. Age Distribution
plt.hist(df['Age'], bins=30)
plt.xlabel("Age")
plt.ylabel("Frequency")
plt.title("Age Distribution")
plt.show()

# 9. Age vs Survival
survived_age = df[df['Survived'] == 1]['Age']
not_survived_age = df[df['Survived'] == 0]['Age']

plt.hist(survived_age, bins=30, alpha=0.7, label='Survived')
plt.hist(not_survived_age, bins=30, alpha=0.7, label='Not Survived')
plt.xlabel("Age")
plt.ylabel("Count")
plt.title("Age vs Survival")
plt.legend()
plt.show()

# 10. Fare Distribution
plt.hist(df['Fare'], bins=30)
plt.xlabel("Fare")
plt.ylabel("Frequency")
plt.title("Fare Distribution")
plt.show()

# 11. Correlation Analysis
print("\nCorrelation Matrix:")
correlation = df[['Survived', 'Pclass', 'Age', 'Fare']].corr()
print(correlation)
