# 🎮 Video Game Sales Prediction using Machine Learning

A machine learning project that predicts the **global sales of video games** based on information such as platform, genre, release year, publisher, and regional sales.

The project uses a **Random Forest Regression** model with data preprocessing, feature engineering, cross-validation, and hyperparameter tuning. A **Gradio-based web interface** is also provided so users can enter video game information and receive a predicted global sales value.

## 📌 Project Overview

The video game industry produces a large amount of historical sales data across different platforms, genres, publishers, and regions. This project uses historical video game sales data to build a regression model capable of estimating the **Global Sales** of a game.

The machine learning pipeline includes:

* Data loading and preprocessing
* Missing-value handling
* Feature engineering
* Categorical feature encoding
* Numerical feature scaling
* Random Forest Regression
* K-Fold cross-validation
* Hyperparameter tuning using GridSearchCV
* Model evaluation
* Feature importance analysis
* Interactive prediction using Gradio

## 🧠 Machine Learning Model

The project uses a **Random Forest Regressor**.

Random Forest is an ensemble learning algorithm that combines multiple decision trees to produce a more robust prediction. It is suitable for this project because the dataset contains both numerical and categorical information and may contain nonlinear relationships between the input features and global sales.

The model is implemented inside a Scikit-learn `Pipeline`, which combines preprocessing and regression into a single workflow.

### Model Pipeline

```text
Raw Dataset
     ↓
Data Cleaning
     ↓
Feature Engineering
     ↓
Categorical Encoding + Numerical Scaling
     ↓
Random Forest Regressor
     ↓
GridSearchCV Hyperparameter Tuning
     ↓
Best Model
     ↓
Global Sales Prediction
```

## 📊 Dataset

The project uses the `vgsales.csv` dataset containing historical video game sales information.

Important columns include:

| Feature        | Description                                    |
| -------------- | ---------------------------------------------- |
| `Platform`     | Gaming platform on which the game was released |
| `Genre`        | Genre of the game                              |
| `Year`         | Release year                                   |
| `Publisher`    | Publisher of the game                          |
| `NA_Sales`     | Sales in North America                         |
| `EU_Sales`     | Sales in Europe                                |
| `JP_Sales`     | Sales in Japan                                 |
| `Other_Sales`  | Sales in other regions                         |
| `Global_Sales` | Total global sales                             |

## 🔧 Feature Engineering

Several additional features are created during preprocessing.

### Decade

The release year is converted into a decade-based feature:

```python
df['Decade'] = (df['Year'] // 10) * 10
```

### Regional Sales Ratios

The project calculates the proportion of North American and European sales relative to global sales:

```python
NA_Ratio = NA_Sales / Global_Sales
EU_Ratio = EU_Sales / Global_Sales
```

A small value is added to the denominator to avoid division by zero.

### Publisher Size

The number of games associated with each publisher is calculated and used as an additional feature.

Rare publishers with fewer than 10 games are grouped into an `"Other"` category. This helps reduce the number of unique categorical values.

### Global Sales Outlier Handling

The upper 1% of `Global_Sales` values are clipped using the 99th percentile to reduce the effect of extreme outliers.

## 🧹 Data Preprocessing

The following preprocessing steps are performed:

1. Load the CSV dataset using Pandas.
2. Convert the `Year` column to numeric values.
3. Replace missing year values with the median year.
4. Create additional features.
5. Group rare publishers.
6. Handle extreme global-sales values.
7. Standardize numerical features using `StandardScaler`.
8. Encode categorical features using `OneHotEncoder`.

The preprocessing is implemented using Scikit-learn's `ColumnTransformer`.

### Categorical Features

* Platform
* Genre
* Publisher

### Numerical Features

* Year
* Decade
* NA Sales
* EU Sales
* JP Sales
* Other Sales
* NA Sales Ratio
* EU Sales Ratio
* Publisher Size

## 🌲 Random Forest Regression

The main prediction model is:

```python
RandomForestRegressor(random_state=42)
```

The dataset is divided into:

* **80% training data**
* **20% testing data**

using a fixed random state of `42`.

## 🔍 Cross-Validation

A **5-fold cross-validation** process is applied to the training data.

The project calculates:

* Cross-validation RMSE scores
* Average RMSE
* Standard deviation of RMSE

This provides an additional assessment of how consistently the model performs across different subsets of the training data.

## ⚙️ Hyperparameter Tuning

`GridSearchCV` is used to search for a suitable combination of Random Forest hyperparameters.

The parameters tested include:

* `n_estimators`
* `max_depth`
* `min_samples_split`
* `min_samples_leaf`
* `max_features`

The best configuration is selected based on **negative mean squared error**, which is converted to RMSE for reporting.

## 📈 Model Evaluation

The final model is evaluated on the unseen test set using:

### Mean Squared Error (MSE)

Measures the average squared difference between actual and predicted sales.

### Root Mean Squared Error (RMSE)

The square root of MSE, giving the error in the same unit as the target variable.

### Mean Absolute Error (MAE)

Measures the average absolute difference between actual and predicted sales.

### R² Score

Measures how well the model explains the variation in the target variable.

The project also displays:

* Mean actual sales
* RMSE as a percentage of mean sales
* Top 10 most important features

An **Actual vs Predicted Global Sales** plot is generated to visually compare model predictions with actual values.

## 🌐 Web Application

The project includes an interactive **Gradio** interface called:

**Video Game Sales Predictor**

The application loads the trained model from:

```text
vgsales_rf_pipeline.pkl
```

Users can provide:

* Platform
* Genre
* Release Year
* North America Sales
* Europe Sales
* Japan Sales
* Other Sales
* Publisher

The application then returns:

```text
Predicted Global Sales: X.XX million copies
```

The web interface and prediction logic are implemented in `app.py`.

## 📁 Project Structure

```text
ML-Project-predict-vgsale/
│
├── app.py
├── vgsale.py
├── vgsales.csv
├── vgsales_rf_pipeline.pkl
├── requirements.txt
└── README.md
```

### `vgsale.py`

Contains the complete machine learning workflow, including:

* Data preprocessing
* Feature engineering
* Model training
* Cross-validation
* Hyperparameter tuning
* Model evaluation
* Feature importance analysis
* Model saving

The trained model is saved as:

```text
vgsales_rf_pipeline.pkl
```

### `app.py`

Contains the Gradio application used to make predictions through a web interface.

### `vgsales.csv`

The dataset used to train and evaluate the model.

### `vgsales_rf_pipeline.pkl`

The serialized, trained Scikit-learn pipeline used by the application for predictions.

### `requirements.txt`

Contains the Python dependencies required to run the project. The repository currently specifies packages including Gradio, Pandas, NumPy, and Scikit-learn.

## 🚀 Installation

### 1. Clone the repository

```bash
git clone https://github.com/samiul-hasan21/ML-Project-predict-vgsale.git
```

### 2. Navigate to the project directory

```bash
cd ML-Project-predict-vgsale
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows:**

```bash
venv\Scripts\activate
```

**Linux/macOS:**

```bash
source venv/bin/activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

## ▶️ Running the Project

### Train the Machine Learning Model

To run the complete machine learning workflow:

```bash
python vgsale.py
```

This will:

1. Load the dataset.
2. Preprocess the data.
3. Engineer features.
4. Train the Random Forest model.
5. Perform cross-validation.
6. Perform hyperparameter tuning.
7. Evaluate the final model.
8. Display feature importance information.
9. Generate an actual-vs-predicted plot.
10. Save the trained model as `vgsales_rf_pipeline.pkl`.

### Launch the Web Application

After the trained model is available, run:

```bash
python app.py
```

The Gradio application will launch locally and provide a browser-based interface for making predictions.

## 🖥️ Using the Application

1. Launch `app.py`.
2. Open the local Gradio URL shown in the terminal.
3. Select a video game platform.
4. Select the game genre.
5. Enter the release year.
6. Enter regional sales values.
7. Select the publisher.
8. Submit the inputs.
9. View the predicted global sales.

## 📌 Example

An example input could look like:

```text
Platform: PS4
Genre: Action
Year: 2015
NA Sales: 1.0 million
EU Sales: 0.8 million
JP Sales: 0.2 million
Other Sales: 0.3 million
Publisher: Sony Computer Entertainment
```

The application will return an estimated global sales value in millions of copies.

## 💾 Saved Model

The trained pipeline is stored using Python's `pickle` module:

```text
vgsales_rf_pipeline.pkl
```

This allows the Gradio application to load the already-trained model instead of retraining it every time the application starts.

## 🛠️ Technologies Used

* **Python**
* **Pandas** – Data manipulation
* **NumPy** – Numerical computation
* **Scikit-learn** – Machine learning and preprocessing
* **Matplotlib** – Data visualization
* **Seaborn** – Visualization
* **Gradio** – Interactive web interface
* **Pickle** – Model serialization

## 🔮 Future Improvements

Possible improvements include:

* Comparing Random Forest with other regression algorithms.
* Adding XGBoost or Gradient Boosting models.
* Creating additional visualizations and exploratory data analysis.
* Improving the treatment of publisher information.
* Adding automated model retraining.
* Deploying the Gradio application online.
* Adding prediction confidence or uncertainty estimates.
* Creating a more detailed dashboard for analyzing video game sales trends.

## 👨‍💻 Author

**Samiul Hasan**

GitHub:
https://github.com/samiul-hasan21

## 📄 License

This project is intended for educational and academic purposes.
