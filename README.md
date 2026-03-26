# Bike-Train-Share



Bike Share Demand Prediction Model

Project Overview

This project aims to predict bike share demand based on various environmental and temporal features. By analyzing historical bike rental data, the goal is to build a robust regression model that can forecast the number of bikes rented at a given hour.



Dataset

The dataset used contains hourly bike rental data, including features such as:



datetime: Hourly date + timestamp

season: (1: winter, 2: spring, 3: summer, 4: fall)

holiday: whether the day is a holiday or not

workingday: whether the day is neither a weekend nor holiday

weather: (1: Clear, Few clouds, Partly cloudy, Partly cloudy, 2: Mist + Cloudy, Mist + Broken clouds, Mist + Few clouds, Mist, 3: Light Snow, Light Rain + Thunderstorm + Scattered clouds, Light Rain + Scattered clouds, 4: Heavy Rain + Ice Pallets + Thunderstorm + Mist, Snow + Fog)

temp: temperature in Celsius

atemp: 'feels like' temperature in Celsius

humidity: relative humidity

windspeed: wind speed

casual: count of casual users

registered: count of registered users

count: total count of bike rentals (casual + registered) - This is the target variable.

Methodology

1\. Data Loading and Initial Exploration

Loaded bike\_train.csv and bike\_test.csv datasets.

Performed initial checks on dataset size, missing values, and feature types (.info(), .describe(), .shape, .isnull().sum()).

2\. Exploratory Data Analysis (EDA)

Visualized the distribution of the target variable (count) using a boxplot and histogram to identify outliers and understand its spread.

Explored correlations between numerical features using a heatmap.

Visualized relationships between count and numerical features (e.g., temp, atemp, humidity, windspeed) using scatter plots.

Visualized relationships between count and categorical features (season, holiday, workingday, weather) using box plots.

Identified potentially informative features based on EDA.

3\. Feature Engineering

Extracted time-based features from the datetime column: year, month, hour, dayofweek.

Applied one-hot encoding to categorical features (season, weather, holiday, workingday, year, month, hour, dayofweek) using pd.get\_dummies.

Applied np.log1p transformation to the target variable (count) to handle its skewed distribution and improve model performance for RMSLE.

Visualized the correlation of count with newly created year, month, and hour features using bar and point plots.

Outlier elimination: Removed outliers from the training data using the 3-sigma rule on the count variable.

4\. Model Training and Evaluation

Split the training data into training and validation sets (80/20 split).

Defined an rmsle (Root Mean Squared Logarithmic Error) function as the evaluation metric.

Implemented an evaluate function to train models, make predictions, and calculate RMSLE.

Models Used:

Linear Regression: A baseline model.

Ridge Regression: Applied L2 regularization.

Lasso Regression: Applied L1 regularization.

Polynomial Features: Extended the feature space using PolynomialFeatures(degree=2) on numerical features (temp, atemp, humidity, windspeed) to capture non-linear relationships.

Hyperparameter Tuning: Tuned the alpha parameter for Ridge and Lasso Regression using GridSearchCV to find the optimal regularization strength.

5\. Results Summary

Model	RMSLE (Validation)	Key Observations

Linear Regression	0.6464	Baseline model. Performance indicates initial fit and serves as a benchmark for regularized models.

Ridge Regression	0.5980	Improved RMSLE over Linear Regression, indicating better handling of potential multicollinearity or overfitting. Best alpha: 0.01.

Lasso Regression	0.6032	Slightly higher RMSLE than Ridge, but still an improvement over plain Linear Regression. Noted convergence warnings during fitting, suggesting potential instability or need for more iterations. Best alpha: 0.001.

6\. Residual Analysis

Plotted residuals (Predicted vs. Residuals scatter plot and Histogram of Residuals) for the best-performing model (Ridge Regression) to assess model assumptions and fit.

Key Findings

Ridge Regression was the best-performing model, achieving the lowest RMSLE of 0.5980 on the validation set. This indicates that L2 regularization effectively handled multicollinearity and prevented overfitting after introducing polynomial features.

Feature engineering, particularly the extraction of time-based features and the polynomial transformation of numerical features, significantly improved model performance.

The log1p transformation of the target variable was crucial for improving the distribution of errors and better optimizing for RMSLE.

How to Reproduce

Run all cells in the Jupyter notebook sequentially.

Ensure all necessary libraries are installed (pandas, numpy, matplotlib, seaborn, sklearn).

The data is loaded directly from GitHub, so no local file setup is required.

Future Work

Explore higher-degree polynomial features or different interaction terms.

Experiment with other regression models (e.g., RandomForest, Gradient Boosting, XGBoost, LGBM).

Investigate advanced time series modeling techniques.

Implement more sophisticated outlier detection and handling methods.

Perform feature scaling before applying regularization, especially for Lasso which is sensitive to feature scales.

