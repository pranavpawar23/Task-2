🚢 Task 2: Titanic Dataset – Data Cleaning & Exploratory Data Analysis (EDA)
📌 Project Overview

This project focuses on data cleaning and exploratory data analysis (EDA) using the famous Titanic dataset from Kaggle. The goal is to analyze passenger data, handle missing values, and identify patterns and trends that influenced survival during the Titanic disaster.

📂 Folder Structure
Task 2
│── train.csv
│── main.py
│── README.md

📊 Dataset Information

Dataset Name: Titanic Dataset
Source: Kaggle
Records: 891 passengers

Key Features:

Survived – Survival status (0 = No, 1 = Yes)
Pclass – Passenger class
Sex – Gender
Age – Passenger age
Fare – Ticket fare
Embarked – Port of embarkation

🧹 Data Cleaning Steps

The following preprocessing steps were applied:
Filled missing Age values using the median
Filled missing Embarked values using the most frequent category
Dropped the Cabin column due to excessive missing data
Verified dataset integrity after cleaning

📈 Exploratory Data Analysis (EDA)

The analysis demonstrates:
Overall survival distribution
Survival rate comparison by gender
Survival rate comparison by passenger class
Age distribution of passengers
Age vs survival analysis
Fare distribution analysis
Correlation between numerical features
Visualizations were created using Matplotlib without using Seaborn.

🛠 Technologies Used
Python
Pandas
NumPy
Matplotlib