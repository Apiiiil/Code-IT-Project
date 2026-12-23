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
df = df.drop("Cabin",axis=1)

print(df.isnull().sum())

df = pd.get_dummies(df, columns=["Sex","Embarked"], drop_first=True, dtype=int)
print(df.head())

X = df.drop("Survived", axis=1)
y = df["Survived"]

X_train, X_test , y_train , y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

k_values = [1, 3, 5, 7, 9]
k_scores = []

for k in k_values:

  
    model = make_pipeline(
        StandardScaler(),
        KNeighborsClassifier(n_neighbors=k)
    )

    scores = cross_val_score(
        model, X_train, y_train, cv=5, scoring="accuracy"
    )

    k_scores.append(scores.mean())

    print("K:", k, "Accuracy:", scores.mean())

plt.plot(k_values, k_scores, marker="o")
plt.xlabel("Value of K")
plt.ylabel("Validation Accuracy")
plt.title("Effect of K on KNN Accuracy")
plt.show()

