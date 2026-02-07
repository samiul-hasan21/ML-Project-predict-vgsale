
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.impute import SimpleImputer
from sklearn.model_selection import KFold
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('vgsales.csv')

print("Dataset Shape:", df.shape)
print("\nFirst 5 rows:")
print(df.head())
print("\nData Info:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())


df['Year'] = pd.to_numeric(df['Year'], errors='coerce')
df['Year'].fillna(df['Year'].median(), inplace=True)


df['Decade'] = (df['Year'] // 10) * 10
df['NA_Ratio'] = df['NA_Sales'] / (df['Global_Sales'] + 1e-6)
df['EU_Ratio'] = df['EU_Sales'] / (df['Global_Sales'] + 1e-6)
publisher_counts = df['Publisher'].value_counts()
df['Publisher_Size'] = df['Publisher'].map(publisher_counts)

rare_publishers = publisher_counts[publisher_counts < 10].index
df['Publisher_Grouped'] = df['Publisher'].replace(rare_publishers, 'Other')

q99 = df['Global_Sales'].quantile(0.99)
df['Global_Sales'] = df['Global_Sales'].clip(upper=q99)

features = ['Platform', 'Genre', 'Year', 'Decade', 'Publisher_Grouped', 
           'NA_Sales', 'EU_Sales', 'JP_Sales', 'Other_Sales', 
           'NA_Ratio', 'EU_Ratio', 'Publisher_Size']
target = 'Global_Sales'

X = df[features].copy()
y = df[target].copy()

print("\nPreprocessed Features Shape:", X.shape)
print("\nFeature Sample:")
print(X.head())


categorical_features = ['Platform', 'Genre', 'Publisher_Grouped']
numerical_features = ['Year', 'Decade', 'NA_Sales', 'EU_Sales', 
                     'JP_Sales', 'Other_Sales', 'NA_Ratio', 'EU_Ratio', 'Publisher_Size']

preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_features)
    ])

pipeline = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(random_state=42))
])

print(pipeline)



X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining set size: {X_train.shape[0]}")
print(f"Test set size: {X_test.shape[0]}")


pipeline.fit(X_train, y_train)



cv = KFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(pipeline, X_train, y_train, 
                           cv=cv, scoring='neg_mean_squared_error')

cv_rmse = np.sqrt(-cv_scores)

print("\n===== CROSS-VALIDATION RESULTS =====")
print(f"CV RMSE Scores: {cv_rmse}")
print(f"Average RMSE: {cv_rmse.mean():.4f}")
print(f"Standard Deviation: {cv_rmse.std():.4f}")


param_grid = {
    'regressor__n_estimators': [100, 200, 300],
    'regressor__max_depth': [10, 20, 30, None],
    'regressor__min_samples_split': [2, 5, 10],
    'regressor__min_samples_leaf': [1, 2, 4],
    'regressor__max_features': ['sqrt', 'log2']
}

grid_search = GridSearchCV(
    pipeline,
    param_grid,
    cv=3,
    scoring='neg_mean_squared_error',
    n_jobs=-1,
    verbose=1
)

grid_search.fit(X_train, y_train)

print("\n===== HYPERPARAMETER TUNING RESULTS =====")
print(f"Parameters Tested: {len(grid_search.cv_results_['params'])} combinations")
print(f"Best Parameters: {grid_search.best_params_}")
print(f"Best CV RMSE: {np.sqrt(-grid_search.best_score_):.4f}")

results = pd.DataFrame(grid_search.cv_results_)
print("\nTop 5 Configurations:")
print(results.nsmallest(5, 'rank_test_score')[['params', 'mean_test_score', 'std_test_score']])

best_model = grid_search.best_estimator_
print("\nBest model selected from GridSearchCV")
print(f"Best estimator: {best_model.named_steps['regressor']}")

y_pred = best_model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\n===== FINAL MODEL PERFORMANCE (Test Set) =====")
print(f"Root Mean Squared Error (RMSE): {rmse:.4f}")
print(f"Mean Absolute Error (MAE):      {mae:.4f}")
print(f"R² Score:                       {r2:.4f}")
print(f"Mean Actual Value:              {y_test.mean():.4f}")
print(f"RMSE as % of Mean:              {(rmse/y_test.mean())*100:.2f}%")

feature_names = (numerical_features + 
                list(best_model.named_steps['preprocessor']
                    .named_transformers_['cat']
                    .get_feature_names_out(categorical_features)))

importances = best_model.named_steps['regressor'].feature_importances_
feature_importance_df = pd.DataFrame({
    'feature': feature_names,
    'importance': importances
}).sort_values('importance', ascending=False)

print("\nTop 10 Most Important Features:")
print(feature_importance_df.head(10))

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.xlabel('Actual Global Sales')
plt.ylabel('Predicted Global Sales')
plt.title('Actual vs Predicted Global Sales')
plt.tight_layout()
plt.show()

# Save Model
with open("vgsales_rf_pipeline.pkl", "wb") as f:
    pickle.dump(best_model, f)