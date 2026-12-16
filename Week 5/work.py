import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    ConfusionMatrixDisplay
)

df = pd.read_csv("Week 5/Cleaned_Titanic_Dataset.csv")

print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())

X = df[["Passenger class", "Sex", "Age", "SibSp",
        "Parch", "Fare", "Embarked"]]

y = df["Survived"]

numeric_features = ["Passenger class", "Age", "SibSp",
                    "Parch", "Fare"]

categorical_features = ["Sex", "Embarked"]

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])


model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(max_iter=1000))
])

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Records:", len(X_train))
print("Testing Records:", len(X_test))


model.fit(X_train, y_train)

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("F1 Score:", f1)


print("\nCLASSIFICATION REPORT")

print(classification_report(
    y_test,
    y_pred,
    target_names=["Not Survived", "Survived"]
))


cm = confusion_matrix(y_test, y_pred)

print("Confusion Matrix:")
print(cm)

ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Not Survived", "Survived"]
).plot(cmap="Blues")

plt.title("Confusion Matrix")
plt.show()

fpr, tpr, thresholds = roc_curve(y_test, y_prob)

auc = roc_auc_score(y_test, y_prob)

print("AUC Score:", auc)

plt.figure(figsize=(7, 5))

plt.plot(fpr, tpr, label=f"ROC Curve (AUC = {auc:.3f})")
plt.plot([0, 1], [0, 1], linestyle="--", label="Random Classifier")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")

plt.legend()
plt.grid()
plt.show()


for threshold in [0.3, 0.5, 0.7]:

    # Convert probabilities into predictions
    threshold_pred = (y_prob >= threshold).astype(int)

    print(f"\nTHRESHOLD: {threshold}")

    print("Accuracy:",
          accuracy_score(y_test, threshold_pred))

    print("Precision:",
          precision_score(y_test, threshold_pred,
                          zero_division=0))

    print("Recall:",
          recall_score(y_test, threshold_pred,
                       zero_division=0))

    print("F1 Score:",
          f1_score(y_test, threshold_pred,
                   zero_division=0))




"""
Short Note: 

 For the Titanic survival prediction problem, recall is particularly important because we want 
 to identify as many actual survivors as possible. A low recall means the model incorrectly predicts 
 many survivors as people who did not survive.

 Therefore, recall is the most important metric for this problem, although accuracy, precision, and
 F1 score are also useful.

 """