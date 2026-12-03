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

#Baseline: Guessing the mean bill for everyone 
#Baseline: guess the training average for everyone
baseline_guess = y_train.mean()
print('Average bill in training set:', baseline_guess)

baseline_pred = np.full(len(y_test), baseline_guess)
print('Baseline MAE:', mean_absolute_error(y_test, baseline_pred))
#Model 1: Linear regression
linear = LinearRegression()
linear.fit(X_train, y_train)
linear_pred = linear.predict(X_test)
print('Linear regression MAE:', mean_absolute_error(y_test, linear_pred))
#Model 2: Random forest
forest = RandomForestRegressor(random_state=42)
forest.fit(X_train, y_train)
forest_pred = forest.predict(X_test)
print('Random forest MAE:', mean_absolute_error(y_test, forest_pred))

#Results table: score all three on the same test set
results = []
for name, pred in [('Baseline', baseline_pred),
                   ('Linear regression', linear_pred),
                   ('Random forest', forest_pred)]:
    results.append({'Model': name,
                    'MAE': mean_absolute_error(y_test, pred),
                    'RMSE': np.sqrt(mean_squared_error(y_test, pred)),
                    'R2': r2_score(y_test, pred)})

results = pd.DataFrame(results).round(2)
print(results)
results.to_csv('results/model_results.csv', index=False)


# AI note: parts of this script were written with help from Claude (AI).
# I understand every line and can explain it.
#Figure 1: predicted vs actual charges (random forest)
plt.figure(figsize=(6, 6))
plt.scatter(y_test, forest_pred, alpha=0.5)
plt.plot([0, 65000], [0, 65000], color='red', linestyle='--')
plt.xlabel('Actual charges ($)')
plt.ylabel('Predicted charges ($)')
plt.title('Random forest: predicted vs actual charges')
plt.savefig('figures/fig1_predicted_vs_actual.png', dpi=200, bbox_inches='tight')
plt.close()

#Figure 2: which clues the random forest relied on most
importance = pd.Series(forest.feature_importances_, index=X.columns).sort_values()
plt.figure(figsize=(7, 4))
plt.barh(importance.index, importance.values)
plt.xlabel('Importance')
plt.title('What the random forest relies on')
plt.savefig('figures/fig2_feature_importance.png', dpi=200, bbox_inches='tight')
plt.close()
print(importance.sort_values(ascending=False).round(3))
