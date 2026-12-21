import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score, recall_score, f1_score
from sklearn.model_selection import cross_val_score

df = pd.read_csv("Week 6/train.csv")

print(df.head())
print(df.shape)


df = df[["Pclass","Sex","Age","SibSp",
         "Parch", "Fare", "Embarked", "Cabin","Survived"]].copy()

df["Age"] = df["Age"].fillna(df["Age"].median())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
df["Cabin"] = df["Cabin"].fillna(df["Cabin"].mode()[0])

print(df.isnull().sum())

df = pd.get_dummies(df, columns=["Sex","Embarked"], drop_first=True, dtype=int)
print(df.head())

X = df.drop("Survived", axis=1)
y = df["Survived"]

X_train, X_test , y_train , y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)



