#Machine Learning
##November 3rd: Part 2: Train machine learning models
#import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
#Splitting the data 70/30
from sklearn.model_selection import train_test_split
#model 1(linear)
from sklearn.linear_model import LinearRegression
#model 2 (tree-based)
from sklearn.ensemble import RandomForestRegressor
#MAE, RMSE, R^2
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

#Load the cleaned data and separate the target
#Read the cleaned data
read_data = pd.read_csv('Data/insurance_clean.csv')
X = read_data.drop(columns=['charges'])
y = read_data['charges']
print(X.shape)
print(y.shape)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
print(X_train.shape, X_test.shape)
