import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

data = {
    "Size": [500,700,900,1200, 1500, 1800, 2000, 2200, 2500,3000],
    "Price": [100000, 140000, 160000, 200000, 240000,
              300000, 360000, 400000, 440000, 500000]
}

df = pd.DataFrame(data)
print(df)


X = df[["Size"]]
y = df["Price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = 42)

print("Training Records:",len(X_train))
print("Testing Records:",len(X_test))

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Actual prices:")
print(y_test.values)

print("Predicted Values")
print(y_pred)

print("Slope:",model.coef_[0])
print("Intercept:",model.intercept_)

mae = mean_absolute_error(y_test, y_pred)
print("MAE:",mae)

mse = mean_squared_error(y_test ,y_pred)
print("MSE:",mse)

rmse = np.sqrt(mse)
print("RMSE:",rmse)

r2 = r2_score(y_test, y_pred)
print("R2 Score:",r2)

plt.scatter(y_test, y_pred)

plt.xlabel("Actual Prices")
plt.ylabel("Predicted Prices")
plt.title("Actual vs Predicted House Prices")

plt.show()