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


