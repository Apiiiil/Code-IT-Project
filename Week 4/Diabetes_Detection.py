from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

diabetes = load_diabetes(as_frame=True)
df = diabetes.frame
print(df.head())

print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())

X = diabetes.data
y = diabetes.target

X_train, y_train, X_test, y_test = train_test_split(X, y, test_size=0.2, random_state = 42)



