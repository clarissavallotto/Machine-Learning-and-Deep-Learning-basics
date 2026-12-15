# ML-code.py

## Part A

`ML-code.py` is an end-to-end, progressive reference script covering foundational and intermediate **Machine Learning** concepts in Python using `pandas`, `scikit-learn`, and `xgboost`. The script takes you from basic exploratory data analysis and single decision trees through model validation, bias-variance optimization, ensemble methods, automated preprocessing pipelines, $k$-fold cross-validation, gradient boosting, and target leakage diagnosis.

---

## Prerequisites & Dependencies

This project is designed for use in a [**Google Colab**](https://colab.research.google.com/) environment.

To execute `ML-code.py`, you need **Python 3.8+** and the following third-party libraries:

| Library | Purpose in Script |
| :--- | :--- |
| `pandas` | Data ingestion (`read_csv`), DataFrame manipulation, summary statistics, and CSV export. |
| `scikit-learn` | Preprocessing (`SimpleImputer`, `OrdinalEncoder`, `OneHotEncoder`, `ColumnTransformer`, `Pipeline`), splitting/validation (`train_test_split`, `cross_val_score`), metrics (`mean_absolute_error`), and models (`DecisionTreeRegressor`, `RandomForestRegressor`, `RandomForestClassifier`). |
| `xgboost` | Gradient boosted decision trees (`XGBRegressor`) with early stopping support. |

### Installation

Install all required packages via `pip`:

```bash
pip install pandas scikit-learn xgboost
```

---

## Environment Setup & Data Extraction

At the very start of `ML-code.py`, the built-in `zipfile` module extracts `data.zip` into a local `data/` directory:

```python
import zipfile

with zipfile.ZipFile("data.zip", "r") as zip_ref:
    zip_ref.extractall("data")
```

Ensure `data.zip` is present in your working directory before running the script.

---

## Datasets Used

The script utilizes **four CSV datasets** extracted from `data.zip`:

| Dataset Filename | Domain / Description | Target Variable | Sections Used |
| :--- | :--- | :--- | :--- |
| `melb_data.csv` | Melbourne Housing Snapshot containing property attributes (`Rooms`, `Bathroom`, `Landsize`, `BuildingArea`, `YearBuilt`, `Distance`, `Lattitude`, `Longtitude`, and categorical features). | `Price` (Regression) | Intro to ML (Modules 1–6), Intermediate ML (Missing Values, Categorical Variables, Pipelines, Cross-Validation, XGBoost) |
| `train.csv` | Ames Housing training dataset containing 79 explanatory variables (numerical and categorical). | `SalePrice` (Regression) | ML Competitions, Intermediate ML Introduction |
| `test.csv` | Ames Housing test dataset (omits `SalePrice`, retains `Id`) used to generate competition predictions. | N/A (Inference) | ML Competitions, Intermediate ML Introduction |
| `AER_credit_card_data.csv` | Credit card application dataset containing applicant demographics, financial history, and post-approval card usage metrics (`yes`/`no` boolean strings). | `card` (Binary Classification) | Intermediate ML (Data Leakage) |

---

## Module-by-Module Breakdown

### Part 1: Intro to Machine Learning

#### 1. How Models Work
- **Core Concept:** Establishes the fundamental supervised learning workflow: **Load Data** $\rightarrow$ **Select Features ($X$) & Target ($y$)** $\rightarrow$ **Define Model** $\rightarrow$ **Fit Model** $\rightarrow$ **Predict**.
- **Implementation:** Initializes `DecisionTreeRegressor(random_state=1)` on `melb_data.csv` using 5 core predictors (`Rooms`, `Bathroom`, `Landsize`, `Lattitude`, `Longtitude`) to predict `Price`, printing the first five predictions.

#### 2. Basic Data Exploration
- **Structural Inspection:** Audits dataset dimensions and schema using `.head()`, `.tail()`, `.head(10)`, `.shape`, `.columns`, and `.info()`.
- **Statistical Profiling:** Computes global `.describe()`, `.mean(numeric_only=True)`, `.median(numeric_only=True)`, `.std(numeric_only=True)`, `.min(numeric_only=True)`, and `.max(numeric_only=True)`.
- **Completeness & Target Analysis:** Checks non-null counts (`.count()`) and missing values (`.isnull().sum()`), followed by targeted summary statistics for `melbourne_data["Price"]`.

#### 3. Your First Machine Learning Model
- **Data Cleaning:** Removes rows containing any missing values via `melbourne_data.dropna(axis=0)`.
- **Reproducibility:** Demonstrates setting `random_state=1` in `DecisionTreeRegressor` to guarantee deterministic splits across runs, verifying predictions against `X.head()`.

#### 4. Model Validation
- **Evaluation Metric:** Introduces **Mean Absolute Error (MAE)** via `sklearn.metrics.mean_absolute_error`.
- **In-Sample vs. Out-of-Sample Comparison:**
  - **Part A (In-Sample):** Trains and evaluates `DecisionTreeRegressor()` on the exact same dataset, demonstrating why in-sample MAE is misleadingly low.
  - **Part B (Out-of-Sample):** Splits the data via `train_test_split(X, y, random_state=0)` and evaluates predictions on unseen validation records (`val_X`, `val_y`), revealing true generalization error.

#### 5. Underfitting and Overfitting
- **Bias-Variance Tradeoff:** Controls tree complexity using `max_leaf_nodes`.
- **Automated Model Selection:** Defines a helper function `get_mae(max_leaf_nodes, train_X, val_X, train_y, val_y)` and loops over `candidate_max_leaf_nodes = [5, 50, 500, 5000]`. Automatically tracks `best_tree_size` corresponding to `best_mae`, then trains and validates `final_model` using that optimal leaf count.

#### 6. Random Forests
- **Ensemble Learning:** Replaces a single decision tree with `RandomForestRegressor(random_state=1)` on the same 7-feature Melbourne split (`Rooms`, `Bathroom`, `Landsize`, `BuildingArea`, `YearBuilt`, `Lattitude`, `Longtitude`) to reduce variance without manual depth tuning.
- **Model Introspection:** Prints the model representation and inspects the default ensemble size (`forest_model.n_estimators`).

#### 7. Machine Learning Competitions
- **Competition Pipeline:** Trains `RandomForestRegressor(n_estimators=100, random_state=1)` on `train.csv` using 7 structural predictors (`LotArea`, `YearBuilt`, `1stFlrSF`, `2ndFlrSF`, `FullBath`, `BedroomAbvGr`, `TotRmsAbvGrd`).
- **Submission Export:** Predicts `SalePrice` on `test.csv` and writes `submission.csv` (`Id`, `SalePrice`) without row indices.

---

### Part 2: Intermediate Machine Learning

#### 1. Introduction (Full Pipeline Baseline)
- **All-Feature Modeling:** Expands beyond a small manual subset of features to use **all** predictors in `train.csv` (dropping only `SalePrice` and `Id`).
- **Automated Preprocessing:**
  - `SimpleImputer(strategy="median")` for numerical columns.
  - `Pipeline` of `SimpleImputer(strategy="most_frequent")` $\rightarrow$ `OneHotEncoder(handle_unknown="ignore")` for object/categorical columns.
  - `ColumnTransformer` + `RandomForestRegressor(n_estimators=100, random_state=0)` bundled into `my_pipeline` to generate an updated `submission.csv`.

#### 2. Missing Values
- **Experimental Setup:** Uses an 80/20 train-validation split (`random_state=0`) on numerical predictors of `melb_data.csv` and evaluates three strategies with a 10-tree `RandomForestRegressor` via `score_dataset()`:
  1. **Approach 1 — Drop Columns:** Drops all columns containing missing values in `X_train` (`cols_with_missing`).
  2. **Approach 2 — Imputation:** Replaces missing values with training column means using `SimpleImputer()`.
  3. **Approach 3 — Imputation + Missing Indicators:** Appends binary boolean indicator columns (`<col>_was_missing`) prior to mean imputation so the model retains information about missingness patterns.
- **Comparison:** Aggregates all three MAE scores into a sorted summary `DataFrame` and prints per-column missing value counts.

#### 3. Categorical Variables
- **Feature Filtering:** Drops columns with missing values, then retains numerical columns (`int64`, `float64`) and low-cardinality categorical columns (`nunique() < 10` and `dtype == 'object'`).
- **Experimental Setup:** Benchmarks three categorical encoding methods using a 100-tree `RandomForestRegressor`:
  1. **Approach 1 — Drop Categorical Variables:** Trains exclusively on numerical features (`select_dtypes(exclude=['object'])`).
  2. **Approach 2 — Ordinal Encoding:** Maps unique categories to integers via `OrdinalEncoder()`.
  3. **Approach 3 — One-Hot Encoding:** Expands categories into binary indicator columns via `OneHotEncoder(handle_unknown='ignore', sparse_output=False)` and concatenates them with numerical features.
- **Comparison:** Outputs a sorted `DataFrame` ranking all three encoding strategies by validation MAE.

#### 4. Pipelines
- **Leakage-Free Workflow:** Encapsulates preprocessing and modeling into a single `scikit-learn` `Pipeline` (`my_pipeline`) on the 80/20 Melbourne housing split:
  - **Numerical Transformer:** `SimpleImputer(strategy='constant')` (fills missing numerical entries with `0`).
  - **Categorical Transformer:** Sequential `SimpleImputer(strategy='most_frequent')` and `OneHotEncoder(handle_unknown='ignore')`.
  - **ColumnTransformer:** Applies both transformers in parallel to `numerical_cols` and `categorical_cols`.
  - **Estimator:** `RandomForestRegressor(n_estimators=100, random_state=0)`, evaluated with `mean_absolute_error(y_valid, preds)`.

#### 5. Cross-Validation
- **$k$-Fold Evaluation:** Uses `cross_val_score(..., cv=5, scoring='neg_mean_absolute_error')` across the full `melb_data.csv` dataset (without dropping missing values beforehand) using a `Pipeline` of `SimpleImputer()` and `RandomForestRegressor(n_estimators=50, random_state=0)`.
- **Performance Distribution:** Multiplies negative MAE scores by `-1` and reports all 5 fold scores alongside their mean (`average_mae`), minimum, maximum, and standard deviation.

#### 6. XGBoost
- **Gradient Boosting:** Trains `XGBRegressor` on `melb_data.csv` (`Rooms`, `Distance`, `Landsize`, `BuildingArea`, `YearBuilt`) using `n_estimators=1000`, `learning_rate=0.05`, `early_stopping_rounds=5`, `n_jobs=4`, and `random_state=0`.
- **Early Stopping & Inspection:** Passes `eval_set=[(X_valid, y_valid)]` with `verbose=False` during `.fit()`, evaluates validation MAE, and inspects `my_model.best_iteration` and `my_model.best_iteration + 1` (optimal tree count).

#### 7. Data Leakage
- **Target Leakage Diagnosis:** Loads `AER_credit_card_data.csv` (parsing `'yes'`/`'no'` as booleans) and evaluates a `RandomForestClassifier(n_estimators=100, random_state=0)` pipeline with 5-fold cross-validation (`scoring='accuracy'`).
- **Root-Cause Analysis:** Compares zero-expenditure rates between rejected applicants (`~y`) and accepted cardholders (`y`), demonstrating that `expenditure` (and related post-approval features) leaks future target outcomes.
- **Remediation:** Drops leaky predictors (`['expenditure', 'share', 'active', 'majorcards']`) to produce `X2` and compares initial inflated accuracy against realistic post-cleanup cross-validation accuracy.

---

## Generated Output Artifacts

Running `ML-code.py` creates the following files and directories on disk:

1. `data/` — Extracted directory containing `melb_data.csv`, `train.csv`, `test.csv`, and `AER_credit_card_data.csv`.
2. `submission.csv` — prediction CSV with columns `Id` and `SalePrice`.

---

## Execution & Path Configuration Notes

- **Google Colab File Paths:** All `pd.read_csv()` calls reference `/content/data/data/<filename>.csv`. If running locally outside of Google Colab, update these paths to match your local extraction path (for example, `data/<filename>.csv` or `data/data/<filename>.csv` depending on how `data.zip` is structured internally).
- **Independent Sections:** Each major module re-imports its required libraries and reloads its dataset independently, allowing you to run individual sections in isolation (such as Jupyter Notebook cells) once `data.zip` has been extracted.

## Part B

This project is an end-to-end, progressive reference implementation covering foundational and intermediate Time Series Analysis and Forecasting concepts in Python using pandas, NumPy, Matplotlib, Seaborn, scikit-learn, statsmodels, SciPy, and XGBoost.

The collection of scripts takes you from introductory time series visualization and linear regression through time-step and lag-based modeling, trend estimation, moving averages, deterministic time features, seasonal decomposition concepts, Fourier features, autocorrelation analysis, autoregressive forecasting, hybrid statistical-machine learning models, and multi-step forecasting.

The project progressively explores how historical observations, temporal trends, seasonal patterns, and external explanatory variables can be transformed into predictive features for supervised machine learning.

The implementation covers the following major topics:

- **Linear Regression with Time Series:** Introduces time-step features, lag features, trend visualization, and linear regression applied to historical observations.
- **Trend:** Explores moving averages, deterministic time features, linear and quadratic trends, and future trend extrapolation.
- **Seasonality:** Investigates weekly and annual seasonal patterns, periodograms, Fourier features, and seasonal forecasting.
- **Time Series as Features:** Demonstrates lag plots, autocorrelation, partial autocorrelation, autoregressive features, and the integration of external search data.
- **Hybrid Models:** Combines deterministic trend estimation with XGBoost residual modeling to capture nonlinear patterns beyond the underlying trend.
- **Forecasting with Machine Learning:** Implements multi-output linear regression and direct XGBoost forecasting to predict multiple future time steps simultaneously.

The scripts use several real-world datasets, including book sales, tunnel traffic, unemployment rates, influenza-related search activity and medical visits, and US retail sales across multiple industries.

The overall objective is to demonstrate how time-dependent data can be transformed into structured regression problems, how different temporal components can be modeled independently or jointly, and how machine learning algorithms can be used to generate short- and medium-term forecasts.

## **Prerequisites & Dependencies**

This project is designed for execution in a Google Colab environment.

To execute the scripts, you need Python 3.8+ and the following third-party libraries:

| Library        | Purpose in Scripts                                                                                                                                                                                    |
| -------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `pandas`       | Data ingestion (`read_csv`), date parsing, `DatetimeIndex` and `PeriodIndex` management, time-series manipulation, rolling statistics, shifting, feature alignment, reshaping, and forecast indexing. |
| `numpy`        | Numerical operations, time-step generation (`arange`), Fourier transformations (`sin`, `cos`), missing-value handling, and RMSE calculations.                                                         |
| `matplotlib`   | Time-series visualization, trend and forecast plots, subplot configuration, axes customization, and plotting configuration.                                                                           |
| `seaborn`      | Regression plots (`regplot`), seasonal visualizations (`lineplot`), LOWESS smoothing, and color palette generation.                                                                                   |
| `scikit-learn` | Linear regression (`LinearRegression`), chronological train/test splitting (`train_test_split`), multi-output modeling (`MultiOutputRegressor`), and evaluation (`mean_squared_error`).               |
| `statsmodels`  | Deterministic time features (`DeterministicProcess`), calendar-based Fourier features (`CalendarFourier`), and partial autocorrelation visualization (`plot_pacf`).                                   |
| `scipy`        | Frequency-domain analysis through `scipy.signal.periodogram`.                                                                                                                                         |
| `xgboost`      | Gradient-boosted decision trees (`XGBRegressor`) for residual modeling and direct multi-step forecasting.                                                                                             |

Additional standard-library modules:

| Module     | Purpose                                                          |
| ---------- | ---------------------------------------------------------------- |
| `pathlib`  | Platform-independent construction of dataset paths using `Path`. |
| `warnings` | Suppression of warning messages using `simplefilter("ignore")`.  |
| `math`     | Dynamic subplot-grid calculation using `ceil()`.                 |

## **Installation**

Install all required packages via pip:

```
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels scipy xgboost
```

For Google Colab, most of these libraries are already available. If a dependency is missing or an incompatible version is installed, execute the installation command in a notebook cell before running the scripts.

## **Environment Setup & Data Extraction**

The scripts expect the datasets to be available in the following Google Colab directory:

```
/content/data/data/
```

Unlike the previous machine learning project, the supplied code does not include a ZIP extraction routine. The datasets must therefore be uploaded or extracted into the expected directory before execution.

Create the directory and ensure that the required CSV files are available:

```
from pathlib import Pathdata_dir = Path("/content/data/data")data_dir.mkdir(parents=True, exist_ok=True)
```

The scripts use two approaches to construct file paths:

**Approach 1 — Direct paths**

```
pd.read_csv("/content/data/data/book_sales.csv")
```

**Approach 2 — Pathlib**

```
from pathlib import Pathdata_dir = Path("/content/data/data")pd.read_csv(data_dir / "tunnel.csv")
```

Ensure that the datasets are placed in the expected directory before running the corresponding sections.

## **Datasets Used**

The project utilizes five CSV datasets:

| Dataset Filename      | Domain / Description                                                                                                                       | Target Variable                   | Sections Used                                                                                           |
| --------------------- | ------------------------------------------------------------------------------------------------------------------------------------------ | --------------------------------- | ------------------------------------------------------------------------------------------------------- |
| `book_sales.csv`      | Book sales time series containing historical sales observations for Hardcover and Paperback formats, indexed by date.                      | `Hardcover` (Regression)          | Linear Regression with Time Series (time-step features, trend visualization, lag relationships).        |
| `tunnel.csv`          | Daily tunnel traffic dataset containing historical vehicle counts indexed by day.                                                          | `NumVehicles` (Regression)        | Linear Regression with Time Series, Trend, Seasonality.                                                 |
| `reserve.csv`         | Federal Reserve economic dataset containing historical unemployment-rate observations, constructed from Year, Month, and Day columns.      | `Unemployment Rate` (Regression)  | Time Series as Features (lag analysis, autocorrelation, partial autocorrelation).                       |
| `flu-trends.csv`      | Weekly influenza dataset containing flu-related office visits and Google search activity for several influenza-related terms.              | `FluVisits` (Regression)          | Time Series as Features, Forecasting with Machine Learning (autoregressive and multi-step forecasting). |
| `us-retail-sales.csv` | Monthly US retail sales dataset containing sales observations for multiple industries, including building materials and food and beverage. | `Sales` (Multi-output Regression) | Hybrid Models (quadratic trend modeling and XGBoost residual forecasting).                              |

**Dataset-specific notes:**

- `book_sales.csv` must contain a `Date` column, a `Hardcover` column, and a `Paperback` column. The script removes `Paperback` before modeling.
- `tunnel.csv` must contain `Day` and `NumVehicles` columns.
- `reserve.csv` must contain `Year`, `Month`, `Day`, and `Unemployment Rate` columns.
- `flu-trends.csv` must contain a `Week` column, `FluVisits`, and the eight Google search variables used in the extended forecasting model.
- `us-retail-sales.csv` must contain `Month`, `BuildingMaterials`, and `FoodAndBeverage` columns.

## **Module-by-Module Breakdown**

# **Part 1: Linear Regression with Time Series**

This section introduces the fundamental relationship between time-dependent observations and supervised linear regression. It demonstrates how chronological information can be converted into numerical features and how historical observations can be used as predictors of current values.

### **1. Library Imports and Visualization Configuration**

**Libraries:** Imports pandas, NumPy, Matplotlib, Seaborn, `Path`, and scikit-learn's `LinearRegression`.

**Warning Management:** Uses `simplefilter("ignore")` to suppress warning messages during execution.

**Visualization Settings:**

- Applies the `seaborn-v0_8-whitegrid` plotting style.
- Configures default figure dimensions to 11 × 4 inches.
- Sets bold axis labels and titles.
- Defines reusable `plot_params` for consistent time-series visualization, including line style, marker appearance, and color.

### **2. Hardcover Book Sales — Dataset Preparation**

**Data Ingestion:** Loads `book_sales.csv` using `pd.read_csv()` with:

- `index_col="Date"` to use the observation date as the index.
- `parse_dates=["Date"]` to convert date strings into datetime objects.

**Feature Selection:** Removes the `Paperback` column, retaining Hardcover sales as the target variable.

**Initial Inspection:** Prints the first five observations using `.head()`.

### **3. Time-Step Feature Engineering**

**Core Concept:** Introduces a numerical time-step feature that represents the chronological position of each observation.

**Implementation:**

```
df["Time"] = np.arange(len(df.index))
```

Each observation receives a sequential integer beginning at zero.

**Purpose:** Converts chronological progression into a numerical predictor, allowing linear regression to estimate the underlying direction of the time series.

### **4. Linear Trend Visualization**

**Trend Analysis:** Plots Hardcover sales against the generated `Time` feature.

**Implementation:**

- Uses Matplotlib's `ax.plot()` to display the original time series.
- Uses Seaborn's `sns.regplot()` to overlay a fitted linear regression line.
- Sets `ci=None` to disable the confidence interval.

**Visualization:** Produces a time plot showing the historical Hardcover sales observations and their estimated linear trend.

### **5. Lag Feature Engineering**

**Core Concept:** Introduces lagged observations as predictors of current values.

**Implementation:**

```
df["Lag_1"] = df["Hardcover"].shift(1)
```

The `Lag_1` feature represents the previous observation's Hardcover sales value.

**Purpose:** Demonstrates how temporal dependencies can be represented as supervised learning features.

**Lag Visualization:** Uses `sns.regplot()` to plot current Hardcover sales against the previous observation, with an equal axis aspect ratio.

This allows the relationship between consecutive sales observations to be visually inspected.

### **6. Tunnel Traffic — Dataset Preparation**

**Data Ingestion:** Loads `tunnel.csv` using `Path("/content/data/data")` and parses the `Day` column as dates.

**Index Configuration:**

- Sets `Day` as the DataFrame index.
- Converts the `DatetimeIndex` into a `PeriodIndex` using `.to_period()`.
- Creates an independent working copy using `.copy()`.

**Initial Inspection:** Prints the first five observations.

**Target Variable:** `NumVehicles`, representing the number of vehicles passing through the tunnel.

### **7. Time-Step Feature Engineering for Tunnel Traffic**

**Implementation:**

```
df["Time"] = np.arange(len(df.index))
```

Creates a sequential numerical feature representing the position of each daily traffic observation.

**Purpose:** Enables the model to learn a linear relationship between chronological progression and tunnel traffic volume.

### **8. Linear Regression Using Time**

**Feature Selection:**

- Predictor (`X`): `Time`
- Target (`y`): `NumVehicles`

**Model Definition:** Initializes `LinearRegression()`.

**Model Training:** Fits the regression model using the complete dataset.

**Prediction:** Generates fitted values using `model.predict(X)` and stores them in a pandas Series indexed by the original observation dates.

**Model Introspection:** Prints:

- `model.coef_[0]`: Estimated change in vehicle traffic per time step.
- `model.intercept_`: Estimated baseline traffic when the time-step feature equals zero.

**Interpretation:** The coefficient indicates whether tunnel traffic has an increasing or decreasing linear trend over time.

### **9. Time-Series Trend Visualization**

**Actual vs. Fitted Values:** Plots the original `NumVehicles` series alongside the regression predictions.

**Implementation:**

- Uses the reusable `plot_params` dictionary for the original observations.
- Overlays the fitted regression line with an increased linewidth.
- Uses the date-based index to preserve chronological alignment.

**Purpose:** Evaluates visually how well a simple linear trend represents the historical traffic series.

### **10. Lag Feature Engineering for Tunnel Traffic**

**Implementation:**

```
df["Lag_1"] = df["NumVehicles"].shift(1)
```

Creates a one-period lag of the vehicle count.

**Purpose:** Replaces chronological time with historical traffic volume as the explanatory variable.

This approach models the relationship between current traffic and the immediately preceding observation.

### **11. Feature and Target Preparation**

**Feature Selection:** Uses `Lag_1` as the sole predictor.

**Missing-Value Handling:** Removes the first observation containing a missing lag value through `.dropna()`.

**Target Selection:** Uses the original `NumVehicles` series.

**Index Alignment:** Uses:

```
y, X = y.align(X, join="inner")
```

This ensures that the predictor and target contain exactly the same observation dates.

### **12. Linear Regression Using Lagged Traffic**

**Model Definition:** Initializes a new `LinearRegression()` instance.

**Training:** Fits the model using `Lag_1` to predict current `NumVehicles`.

**Prediction:** Generates fitted values and stores them in a date-indexed pandas Series.

**Model Introspection:** Prints:

- `model.coef_[0]`: Estimated relationship between previous and current traffic.
- `model.intercept_`: Estimated baseline traffic when the previous traffic observation is zero.

**Interpretation:** A positive lag coefficient indicates that higher previous traffic is associated with higher current traffic.

### **13. Lag Relationship Visualization**

**Scatter Plot:** Displays current vehicle counts against their corresponding lagged values.

**Regression Line:** Overlays the predictions generated by the lag-based linear regression model.

**Axis Configuration:** Uses `ax.set_aspect("equal")` to make the two axes visually comparable.

**Purpose:** Demonstrates the strength and direction of the relationship between consecutive traffic observations.

### **14. Actual vs. Lag-Based Predictions**

**Time-Series Comparison:** Plots:

- Actual tunnel traffic.
- Fitted predictions generated using the previous observation.

**Purpose:** Evaluates how effectively a one-period lag explains the observed traffic series over time.

# **Part 2: Time Series — Trend**

This section explores how long-term movements in time-series data can be isolated and modeled using moving averages and deterministic time-based regression features.

It progresses from descriptive trend smoothing to linear and quadratic trend estimation, followed by extrapolation into future periods.

### **1. Library Imports and Visualization Configuration**

**Libraries:** Imports pandas, NumPy, Matplotlib, scikit-learn's `LinearRegression`, and statsmodels' `DeterministicProcess`.

**Visualization Settings:**

- Applies the white-grid plotting style.
- Configures figures to 11 × 5 inches.
- Defines bold axis labels and titles.
- Creates reusable plotting parameters for historical observations.

### **2. Tunnel Traffic — Dataset Preparation**

**Data Ingestion:** Loads `tunnel.csv` using `Path`.

**Date Processing:**

- Parses `Day` into datetime objects.
- Sets `Day` as the index.
- Converts the index into a `PeriodIndex` using `.to_period()`.

**Purpose:** Establishes a consistent chronological structure for rolling calculations, deterministic feature generation, and future forecasting.

### **3. Moving Average Trend Estimation**

**Core Concept:** Introduces moving averages as a smoothing technique for extracting long-term movements from noisy time-series observations.

**Implementation:**

```
moving_average = tunnel.rolling(    window=365,    center=True,    min_periods=183).mean()
```

**Parameters:**

- `window=365`: Uses a 365-observation rolling window.
- `center=True`: Centers the rolling window around each observation.
- `min_periods=183`: Requires at least 183 valid observations to calculate a rolling mean.

**Visualization:**

- Plots the original daily traffic observations.
- Overlays the smoothed moving-average series.
- Uses an increased linewidth to distinguish the trend from the original observations.

**Purpose:** Reduces short-term fluctuations and reveals longer-term movements in traffic volume.

### **4. Deterministic Time Features**

**Core Concept:** Introduces statsmodels' `DeterministicProcess` to generate structured time-based predictors.

**Implementation:**

```
dp = DeterministicProcess(    index=tunnel.index,    constant=True,    order=1,    drop=True)
```

**Parameters:**

- `index`: Uses the historical time-series index.
- `constant=True`: Includes a constant feature.
- `order=1`: Generates a first-order time trend.
- `drop=True`: Removes redundant deterministic features where applicable.

**Feature Generation:** Uses `dp.in_sample()` to generate historical regression features.

**Purpose:** Automates the creation of deterministic trend variables instead of manually constructing a time-step column.

### **5. Linear Trend Regression**

**Feature Selection:** Uses the deterministic features generated by `dp.in_sample()`.

**Target:** `NumVehicles`.

**Model Definition:** Initializes:

```
LinearRegression(fit_intercept=False)
```

The intercept is disabled because the deterministic feature matrix already contains a constant.

**Training:** Fits the regression model on the complete historical dataset.

**Prediction:** Generates fitted values as a date-indexed pandas Series.

**Model Introspection:** Prints the estimated linear trend coefficients.

### **6. Linear Trend Visualization**

**Actual Observations:** Plots historical tunnel traffic using a point-based visualization.

**Fitted Trend:** Overlays the linear regression predictions.

**Purpose:** Separates the estimated long-term trend from the daily fluctuations in the original traffic data.

### **7. Thirty-Day Linear Trend Forecast**

**Out-of-Sample Feature Generation:**

```
X_fore = dp.out_of_sample(steps=30)
```

Generates deterministic features for the next 30 periods following the historical dataset.

**Forecast Generation:** Uses the previously trained regression model to predict traffic values for the future feature matrix.

**Output:** Stores the predictions in a pandas Series indexed by the generated future periods.

**Inspection:** Prints the first five forecast values.

**Purpose:** Demonstrates how deterministic time features can be extended beyond the training period to generate future predictions.

### **8. Linear Trend Forecast Visualization**

**Historical Window:** Restricts the visualization to observations beginning in May 2005 using `"2005-05":`.

**Plot Components:**

- Original historical tunnel traffic.
- Historical fitted linear trend.
- Future 30-day linear trend forecast.

**Purpose:** Illustrates how a fitted deterministic trend can be extrapolated beyond the available observations.

### **9. Optional: Quadratic Trend Modeling**

**Core Concept:** Extends linear trend modeling by introducing a second-order time component.

**Feature Generation:**

```
dp_quad = DeterministicProcess(    index=tunnel.index,    constant=True,    order=2,    drop=True)
```

**Implementation:**

- Generates quadratic deterministic features through `dp_quad.in_sample()`.
- Initializes `LinearRegression(fit_intercept=False)`.
- Fits the model on the historical traffic target.
- Generates quadratic fitted values.

**Comparison:** Plots the original traffic observations alongside:

- Linear trend predictions.
- Quadratic trend predictions.

**Purpose:** Demonstrates how quadratic regression can capture curved long-term movements that a simple linear trend cannot represent.

### **10. Optional: Quadratic Trend Forecast**

**Future Feature Generation:** Uses:

```
X_fore_quad = dp_quad.out_of_sample(steps=30)
```

Generates the next 30 periods of quadratic deterministic features.

**Forecasting:** Uses the trained quadratic model to generate future predictions.

**Output:** Stores the forecast in a date-indexed pandas Series and prints the first five values.

**Purpose:** Compares the forecasting capabilities of first-order and second-order deterministic trend models.

# **Part 3: Time Series — Seasonality**

This section investigates recurring patterns in time-series observations and demonstrates how seasonal effects can be identified, visualized, and incorporated into regression-based forecasting models.

It introduces seasonal plots, periodograms, manually constructed Fourier features, calendar-based Fourier transformations, and a complete regression model combining linear trends and seasonal components.

### **1. Library Imports and Visualization Configuration**

**Libraries:** Imports pandas, NumPy, Matplotlib, Seaborn, scikit-learn's `LinearRegression`, SciPy's `periodogram`, and statsmodels' `CalendarFourier` and `DeterministicProcess`.

**Visualization Settings:**

- Applies the white-grid plotting style.
- Configures figures to 11 × 5 inches.
- Sets bold axis labels and titles.
- Defines reusable plotting parameters.
- Uses Seaborn's HUSL color palette to distinguish seasonal categories.

### **2. Tunnel Traffic — Dataset Preparation**

**Data Ingestion:** Loads `tunnel.csv` and parses the `Day` column as dates.

**Index Configuration:**

```
tunnel = tunnel.set_index("Day").to_period("D")
```

Converts the date index into a daily `PeriodIndex`.

**Purpose:** Establishes a consistent daily frequency for seasonal feature engineering and Fourier-based modeling.

### **Part 1: Seasonal Plots**

### **3. Seasonal Plot Function**

**Core Concept:** Creates a reusable visualization function for comparing seasonal patterns across different periods.

**Function:** `seasonal_plot(X, y, period, freq, ax=None)`

**Implementation:**

- Creates an axis when one is not supplied.
- Generates a distinct color for each seasonal category using `sns.color_palette("husl")`.
- Uses `sns.lineplot()` to plot the target variable against a within-period frequency.
- Groups observations using the specified seasonal period.
- Disables confidence intervals using `errorbar=None`.
- Annotates the endpoint of each seasonal line with its corresponding category.

**Purpose:** Makes it possible to compare recurring patterns across weekdays, weeks, months, years, or other calendar-based groupings.

### **4. Seasonal Feature Engineering**

**Core Concept:** Extracts calendar-related variables from the daily `PeriodIndex`.

**Implementation:**

Creates a working copy of the tunnel dataset and derives four temporal features:

| Feature     | Description                                                     |
| ----------- | --------------------------------------------------------------- |
| `day`       | Day of the week, represented numerically from Monday to Sunday. |
| `week`      | ISO week number extracted from the corresponding timestamp.     |
| `dayofyear` | Position of the observation within the calendar year.           |
| `year`      | Calendar year associated with each observation.                 |

**Weekly Seasonality:**

```
X["day"] = X.index.dayofweek
```

**Annual Seasonality:** Uses `dayofyear` and `year` to distinguish positions within individual calendar years.

**Purpose:** Transforms calendar information into variables that can be used to investigate recurring seasonal behavior.

### **5. Weekly and Annual Seasonal Visualization**

**Weekly Seasonal Plot:**

- Uses `week` as the seasonal grouping variable.
- Uses `day` as the within-period frequency.
- Compares traffic behavior across different weeks of the dataset.

**Annual Seasonal Plot:**

- Uses `year` as the seasonal grouping variable.
- Uses `dayofyear` as the within-period frequency.
- Compares traffic patterns across different years.

**Visualization:** Displays both seasonal plots in vertically arranged subplots.

**Purpose:** Identifies recurring weekly and annual traffic patterns and highlights differences in their shapes across calendar periods.

### **Part 2: Periodogram**

### **6. Periodogram Function**

**Core Concept:** Introduces frequency-domain analysis to identify dominant periodic patterns in a time series.

**Function:** `plot_periodogram(ts, detrend="linear", ax=None)`

**Implementation:**

- Defines a sampling frequency of `fs=365`, representing daily observations per year.
- Calls `scipy.signal.periodogram()` to estimate the frequency spectrum.
- Uses linear detrending to remove the underlying linear trend.
- Applies a boxcar window.
- Uses `scaling="spectrum"` to calculate the spectral representation.
- Plots the resulting frequencies and spectral values using a step plot.
- Configures a logarithmic frequency axis.

**Frequency Labels:**

The x-axis includes reference frequencies corresponding to:

| Frequency | Interpretation |
| --------- | -------------- |
| 1         | Annual         |
| 2         | Semiannual     |
| 4         | Quarterly      |
| 6         | Bimonthly      |
| 12        | Monthly        |
| 26        | Biweekly       |
| 52        | Weekly         |
| 104       | Semiweekly     |

**Purpose:** Helps identify which frequencies account for substantial variation in the observed traffic series.

### **7. Periodogram Visualization**

**Implementation:** Applies `plot_periodogram()` to the `NumVehicles` target series.

**Visualization Components:**

- Logarithmic frequency scale.
- Spectral variance values.
- Reference labels for common seasonal frequencies.
- Scientific notation for the vertical axis.

**Interpretation:** Larger spectral peaks indicate frequencies associated with stronger recurring variation.

### **Part 3: Fourier Features**

### **8. Manual Fourier Feature Generation**

**Core Concept:** Introduces Fourier transformations to represent repeating seasonal patterns using sine and cosine functions.

**Function:** `fourier_features(index, freq, order)`

**Implementation:**

- Generates sequential time values using `np.arange()`.
- Calculates the fundamental angular frequency.
- Iteratively generates sine and cosine transformations for each harmonic.

**Mathematical Representation:**

For time index \\(t\\), frequency period \\(m\\), and harmonic order \\(k\\):

\\[ \sin\left(\frac{2\pi kt}{m}\right) \\]

\\[ \cos\left(\frac{2\pi kt}{m}\right) \\]

Each harmonic contributes two explanatory variables.

**Parameters:**

- `index`: Original time-series index.
- `freq`: Seasonal period.
- `order`: Number of Fourier harmonics.

**Example Implementation:**

```
X_fourier = fourier_features(    tunnel.index,    freq=365.25,    order=4)
```

Generates four annual Fourier pairs, resulting in eight seasonal predictors.

**Purpose:** Provides a compact numerical representation of smooth recurring seasonal patterns.

### **Part 4: Seasonal Forecasting Model**

### **9. Calendar-Based Fourier Features**

**Core Concept:** Uses statsmodels' `CalendarFourier` to generate Fourier features based on calendar periods.

**Implementation:**

```
fourier = CalendarFourier(    freq="YE",    order=10)
```

**Parameters:**

- `freq="YE"`: Defines a year-end calendar frequency.
- `order=10`: Generates ten Fourier harmonics.

**Purpose:** Captures complex annual seasonal patterns using multiple sine and cosine components.

### **10. Complete Deterministic Feature Set**

**Feature Engineering:** Combines three types of deterministic features using `DeterministicProcess`:

```
dp = DeterministicProcess(    index=tunnel.index,    constant=True,    order=1,    seasonal=True,    additional_terms=[fourier],    drop=True)
```

**Components:**

- Constant feature representing the baseline level.
- First-order linear trend.
- Seasonal dummy variables generated through `seasonal=True`.
- Annual Fourier features supplied through `additional_terms`.

**Feature Generation:** Uses `dp.in_sample()` to construct the historical feature matrix.

**Purpose:** Creates a unified feature set representing both long-term trend and recurring seasonal behavior.

### **11. Seasonal Linear Regression**

**Target:** `NumVehicles`.

**Model Definition:** Initializes `LinearRegression(fit_intercept=False)` because the deterministic feature matrix includes a constant.

**Training:** Fits the regression model using the complete historical feature matrix.

**Historical Prediction:** Generates fitted values and stores them in a date-indexed pandas Series.

**Purpose:** Estimates tunnel traffic using a combination of deterministic trend and seasonal features.

### **12. Ninety-Day Seasonal Forecast**

**Future Feature Generation:**

```
X_fore = dp.out_of_sample(steps=90)
```

Generates deterministic features for the next 90 periods.

**Prediction:** Uses the trained regression model to forecast future traffic.

**Output:** Stores the predicted values in a pandas Series indexed by future daily periods.

**Purpose:** Extends the learned trend and seasonal patterns into a 90-day forecasting horizon.

### **13. Seasonal Forecast Visualization**

**Plot Components:**

- Historical tunnel traffic observations.
- Historical fitted values from the seasonal regression model.
- Future 90-day seasonal forecasts.

**Visualization:** Uses separate labels and colors to distinguish actual observations, fitted seasonal values, and future forecasts.

**Purpose:** Evaluates how the combined trend-seasonality model represents historical traffic and extrapolates recurring patterns into the future.

# **Part 4: Time Series as Features**

This section explores how historical time-series observations can be transformed into explanatory variables for machine learning.

It introduces lag plots, multiple-lag visualization, autocorrelation, partial autocorrelation, autoregressive regression, and external explanatory variables from Google search activity.

### **1. Library Imports and Visualization Configuration**

**Libraries:** Imports pandas, NumPy, Matplotlib, Seaborn, scikit-learn's `LinearRegression` and `train_test_split`, statsmodels' `plot_pacf`, and Matplotlib's `AnchoredText`.

**Visualization Settings:**

- Applies the white-grid plotting style.
- Configures figures to 11 × 4 inches.
- Sets bold axis labels and titles.
- Defines reusable plotting parameters.

### **2. Lag Plot Function**

**Core Concept:** Creates a reusable function to visualize the relationship between a time series and its historical observations.

**Function:** `lagplot(x, y=None, lag=1, standardize=False, ax=None, **kwargs)`

**Implementation:**

- Generates a lagged version of the input series using `.shift(lag)`.
- Optionally standardizes the lagged and target variables.
- Calculates the Pearson correlation between the current and lagged observations.
- Uses `sns.regplot()` with `lowess=True` to display a smoothed nonlinear relationship.
- Adds the calculated correlation coefficient to the upper-left corner using `AnchoredText`.
- Configures the plot title and axis labels.

**Parameters:**

- `x`: Original time series.
- `y`: Optional target series.
- `lag`: Number of periods to shift.
- `standardize`: Enables or disables standardization.
- `ax`: Optional Matplotlib axis.
- `kwargs`: Additional plotting parameters.

**Purpose:** Evaluates the strength and shape of relationships between current observations and previous values.

### **3. Multiple Lag Plot Function**

**Core Concept:** Extends individual lag visualization to multiple historical periods.

**Function:** `plot_lags(x, y=None, lags=6, nrows=1, lagplot_kwargs=None, **kwargs)`

**Implementation:**

- Calculates the number of subplot columns using `math.ceil()`.
- Creates a grid of subplots with shared axes.
- Iterates over the requested lag values.
- Calls `lagplot()` for each lag.
- Disables unused subplot positions.
- Configures shared axis labels and subplot spacing.

**Purpose:** Allows multiple temporal dependencies to be compared simultaneously.

### **4. Lag Feature Generation**

**Function:** `make_lags(ts, lags)`

**Implementation:**

```
return pd.concat(    {        f"y_lag_{i}": ts.shift(i)        for i in range(1, lags + 1)    },    axis=1,)
```

Generates a DataFrame containing sequential historical observations.

**Example:** For `lags=4`, the generated features are:

- `y_lag_1`: Previous observation.
- `y_lag_2`: Two periods earlier.
- `y_lag_3`: Three periods earlier.
- `y_lag_4`: Four periods earlier.

**Purpose:** Converts a univariate time series into a structured regression feature matrix.

### **5. Optional: US Unemployment Rate Example**

**Data Ingestion:** Loads `reserve.csv` and combines the `Year`, `Month`, and `Day` columns into a single date index using `parse_dates`.

**Data Preparation:**

- Extracts `Unemployment Rate`.
- Removes missing observations using `.dropna()`.
- Converts the series into monthly periods using `.to_period("M")`.

**Lag Construction:** Creates a DataFrame containing:

- Original unemployment rate (`y`).
- First lag (`y_lag_1`).
- Second lag (`y_lag_2`).

**Purpose:** Demonstrates how economic time series can be represented using their own historical observations.

### **6. Unemployment Lag Analysis**

**Lag Visualization:** Uses `lagplot()` to compare current unemployment rates with the previous month's observations.

**Autocorrelation Calculation:** Computes correlations for lags 1 through 12 using pandas' `.corr()` and `.shift()`.

**Output:** Stores the correlation values in a dictionary with descriptive lag labels.

**Partial Autocorrelation:** Uses `plot_pacf()` with `method="ywm"` to calculate and visualize partial autocorrelations across 12 lags.

**Purpose:** Investigates temporal dependencies and identifies potentially useful historical predictors.

### **7. Flu Trends — Dataset Preparation**

**Data Ingestion:** Loads `flu-trends.csv` using `Path`.

**Index Configuration:**

- Converts the `Week` column into a weekly `PeriodIndex` using `pd.PeriodIndex(..., freq="W")`.
- Sets the resulting weekly index on the DataFrame.
- Removes the original `Week` column.

**Target Selection:** Extracts `FluVisits` as the primary forecasting target.

### **8. Flu Visits Visualization**

**Time-Series Plot:** Displays weekly flu-related office visits using the reusable plotting parameters.

**Axis Configuration:** Labels the vertical axis as `Office Visits`.

**Purpose:** Establishes the historical behavior of influenza-related medical visits before feature engineering.

### **9. Flu Visits — Lag Relationship Analysis**

**Multiple Lag Plots:** Uses `plot_lags()` to visualize the first 12 historical relationships.

**Layout:** Arranges the lag plots into two rows.

**Partial Autocorrelation:** Uses `plot_pacf()` with `method="ywm"` to visualize partial autocorrelations through lag 12.

**Purpose:** Identifies temporal dependencies that can inform the selection of autoregressive predictors.

### **10. Forecasting Using Target Lags Only**

**Feature Engineering:** Generates four lagged predictors using `make_lags(y, lags=4)`.

**Missing-Value Handling:** Replaces missing lag values with zero using `.fillna(0.0)`.

**Chronological Train/Test Split:**

```
train_test_split(    X,    y,    test_size=60,    shuffle=False)
```

Uses the final 60 observations as the test set while preserving chronological ordering.

**Model Training:** Fits `LinearRegression()` using the four historical flu-visit predictors.

**Prediction:**

- Generates fitted values for the training observations.
- Generates predictions for the test observations.
- Stores both outputs in date-indexed pandas Series.

**Visualization:**

- Plots training observations.
- Plots test observations.
- Overlays training predictions.
- Displays test-period forecasts.

A second visualization directly compares actual test values against predicted values.

**Purpose:** Establishes an autoregressive baseline using only historical flu-visit observations.

### **11. Google Search Terms — External Feature Exploration**

**Core Concept:** Introduces external explanatory variables to determine whether internet search activity provides additional predictive information about influenza-related medical visits.

**Search Variables:**

The script selects eight Google search terms:

- `FluContagious`
- `FluCough`
- `FluFever`
- `InfluenzaA`
- `TreatFlu`
- `IHaveTheFlu`
- `OverTheCounterFlu`
- `HowLongFlu`

**Visualization:** Compares `FluCough` search activity against `FluVisits` using a secondary vertical axis.

**Purpose:** Explores whether changes in search behavior are associated with changes in medical office visits.

### **12. Search-Term Lag Feature Engineering**

**External Feature Construction:** Generates three lagged observations for each of the eight Google search variables.

**Implementation:** Uses `make_lags()` on `flu_trends[search_terms]`.

**Column Processing:** Flattens the resulting MultiIndex column names into readable feature names.

**Target Lag Construction:** Generates four lagged observations of `FluVisits`.

**Feature Combination:** Concatenates the search-term lag features and target lag features into one DataFrame.

**Missing-Value Handling:** Replaces missing values generated by shifting with zero.

**Result:** The combined feature matrix contains:

- 24 Google search lag features (8 search variables × 3 lags).
- 4 historical flu-visit features.
- 28 total predictors.

### **13. Forecasting Using Search Terms and Target Lags**

**Experimental Setup:** Reuses the chronological 60-observation test split with the expanded feature matrix.

**Model:** Trains a new `LinearRegression()` model.

**Predictors:** Combines lagged Google search activity with historical flu-visit values.

**Prediction:** Generates training predictions and test-period forecasts.

**Evaluation Visualization:** Plots actual flu visits against model forecasts over the test period.

**Purpose:** Demonstrates how external explanatory variables can complement autoregressive predictors in a time-series forecasting model.

# **Part 5: Time Series — Hybrid Models**

This section introduces hybrid forecasting architectures that combine traditional deterministic regression with machine learning algorithms.

The main objective is to separate the predictable long-term trend from the remaining nonlinear patterns and model each component using an appropriate algorithm.

### **1. Library Imports and Visualization Configuration**

**Libraries:** Imports pandas, Matplotlib, scikit-learn's `LinearRegression` and `train_test_split`, statsmodels' `DeterministicProcess`, and XGBoost's `XGBRegressor`.

**Warning Management:** Uses `simplefilter("ignore")` to suppress warning messages.

**Visualization Settings:**

- Applies the white-grid plotting style.
- Configures figures to 11 × 4 inches.
- Sets bold axis labels and titles.
- Defines consistent figure-level formatting.

### **2. US Retail Sales — Dataset Preparation**

**Data Ingestion:** Loads `us-retail-sales.csv` using `Path`.

**Industry Selection:** Retains three columns:

- `Month`
- `BuildingMaterials`
- `FoodAndBeverage`

**Date Processing:**

- Parses `Month` into datetime values.
- Sets `Month` as the index.
- Converts the index to a daily `PeriodIndex` using `.to_period("D")`.

**Column Selection:** Uses `.reindex(columns=industries)` to preserve the two selected industry columns.

**Hierarchical Columns:** Uses `pd.concat()` with the key `Sales` to create a hierarchical column structure identifying the sales variables.

**Target:** Copies the resulting DataFrame into `y`.

**Purpose:** Establishes a multi-series forecasting dataset covering two retail industries.

### **3. Quadratic Trend Feature Engineering**

**Core Concept:** Creates deterministic features that represent the long-term trajectory of retail sales.

**Implementation:**

```
dp = DeterministicProcess(    index=y.index,    constant=True,    order=2,    drop=True)
```

**Components:**

- Constant feature.
- First-order time trend.
- Second-order quadratic time component.

**Feature Generation:** Uses `dp.in_sample()` to construct the historical trend feature matrix.

**Purpose:** Captures both linear and curved long-term movements in retail sales.

### **4. Chronological Train/Test Split**

**Implementation:** Uses `train_test_split()` on the time-series index.

```
idx_train, idx_test = train_test_split(    y.index,    test_size=12 * 4,    shuffle=False)
```

**Split Configuration:**

- Training set: Historical observations.
- Test set: Final 48 observations.
- `shuffle=False`: Preserves chronological ordering.

**Feature Alignment:** Uses `.loc[]` to select the corresponding training and test rows from the deterministic feature matrix and original sales DataFrame.

**Purpose:** Ensures the hybrid model is evaluated on observations occurring after the training period.

### **5. Linear Regression Trend Modeling**

**Model Definition:** Initializes `LinearRegression(fit_intercept=False)`.

**Training:** Fits the quadratic deterministic regression model using the training features and both industry targets.

**Predictions:**

- `y_fit`: Historical training trend predictions.
- `y_pred`: Trend predictions for the test period.

**Output Format:** Converts predictions into DataFrames using the corresponding time indices and original target column names.

**Purpose:** Establishes the deterministic baseline that captures the long-term structure of retail sales.

### **6. Wide-to-Long Data Transformation**

**Core Concept:** Reshapes the retail dataset to create a unified modeling structure for both industries.

**Implementation:**

```
X = retail.stack()y = X.pop("Sales")
```

**Transformation:**

- Converts the hierarchical sales DataFrame into a long-format Series.
- Extracts sales values as the target variable.
- Resets the `Industries` index level to become an explanatory variable.

**Categorical Encoding:** Uses `.factorize()` to convert categorical industry labels into numerical codes.

**Seasonal Feature:** Extracts the month number using:

```
X["Month"] = X.index.month
```

**Result:** The resulting feature matrix includes:

- Industry identifier.
- Calendar month.

**Purpose:** Creates a shared feature matrix that allows the residual model to learn patterns across multiple industries.

### **7. Long-Format Train/Test Splits**

**Feature Alignment:** Selects training and testing observations using the previously established chronological indices.

**Target Alignment:** Uses the corresponding long-format sales series.

**Purpose:** Ensures the residual model uses the same chronological partition as the deterministic trend model.

### **8. Trend Prediction Reshaping**

**Core Concept:** Converts the multi-industry trend predictions into the same long-format structure as the residual modeling dataset.

**Implementation:**

```
y_fit = y_fit.stack().squeeze()y_pred = y_pred.stack().squeeze()
```

**Purpose:** Aligns the trend predictions with the long-format training and testing observations, enabling direct residual calculation and hybrid prediction.

### **9. Residual Calculation**

**Core Concept:** Separates the original sales values into their deterministic trend component and unexplained residual component.

**Implementation:**

```
y_resid = y_train - y_fit
```

**Mathematical Representation:**

\\[ \text{Residual}\_t = \text{Actual}\_t-\text{Trend}\_t \\]

**Purpose:** Creates a residual target representing the variation that the deterministic quadratic trend model does not explain.

### **10. XGBoost Residual Modeling**

**Core Concept:** Uses gradient-boosted decision trees to learn nonlinear relationships and additional patterns in the trend residuals.

**Model Definition:**

```
xgb = XGBRegressor()
```

**Training:** Fits XGBoost using:

- Predictors: Industry identifier and calendar month.
- Target: Residual sales values.

**Purpose:** Allows the machine learning model to capture patterns beyond the deterministic trend, including nonlinear differences between industries and seasonal effects.

### **11. Hybrid Prediction Construction**

**Core Concept:** Combines deterministic regression predictions with XGBoost residual predictions.

**Training Predictions:**

```
y_fit_boosted = xgb.predict(X_train) + y_fit
```

**Test Predictions:**

```
y_pred_boosted = xgb.predict(X_test) + y_pred
```

**Mathematical Representation:**

\\[ \hat{y}\_t = \hat{T}\_t + \hat{R}\_t \\]

Where:

- \\(\hat{y}\_t\\): Final hybrid prediction.
- \\(\hat{T}\_t\\): Deterministic trend prediction.
- \\(\hat{R}\_t\\): XGBoost residual prediction.

**Purpose:** Combines the interpretability of deterministic trend regression with the nonlinear modeling capabilities of gradient boosting.

### **12. Hybrid Forecast Visualization**

**Visualization:** Generates separate plots for the two retail industries.

**Plot Components:**

- Actual historical training observations.
- Actual test-period observations.
- Hybrid training predictions.
- Hybrid test-period predictions.

**Presentation:** Converts long-format predictions back into wide-format DataFrames using `.unstack("Industries")`.

**Purpose:** Compares the hybrid model's ability to reconstruct historical sales and forecast unseen observations across both industries.

# **Part 6: Time Series — Forecasting with Machine Learning**

This section introduces multi-step forecasting, where the model predicts several future observations simultaneously rather than generating only the next time step.

It implements two forecasting strategies: multi-output linear regression and direct XGBoost using `MultiOutputRegressor`.

The section also introduces reusable functions for lag generation, multi-step target construction, forecast visualization, and RMSE evaluation.

### **1. Library Imports and Visualization Configuration**

**Libraries:** Imports pandas, NumPy, Matplotlib, Seaborn, scikit-learn's `LinearRegression`, `mean_squared_error`, `train_test_split`, and `MultiOutputRegressor`, alongside XGBoost's `XGBRegressor`.

**Visualization Settings:**

- Applies the white-grid plotting style.
- Configures figures to 11 × 4 inches.
- Defines bold axis labels and titles.
- Creates reusable plotting parameters.

### **2. Lag Feature Generation**

**Function:** `make_lags(ts, lags, lead_time=1)`

**Core Concept:** Generates historical observations as predictors while allowing control over the forecasting lead time.

**Implementation:**

```
return pd.concat(    {        f"y_lag_{i}": ts.shift(i)        for i in range(lead_time, lags + lead_time)    },    axis=1,)
```

**Parameters:**

- `ts`: Original time series.
- `lags`: Number of historical observations to include.
- `lead_time`: Number of periods between the forecast origin and the first predictor.

**Example:** With `lags=4` and `lead_time=1`, the function generates four consecutive historical features.

**Purpose:** Provides a flexible mechanism for constructing autoregressive predictors for different forecasting horizons.

### **3. Multi-Step Target Generation**

**Function:** `make_multistep_target(ts, steps)`

**Core Concept:** Constructs a target DataFrame containing multiple future observations for each forecasting origin.

**Implementation:**

```
return pd.concat(    {        f"y_step_{i + 1}": ts.shift(-i)        for i in range(steps)    },    axis=1,)
```

**Generated Features:**

- `y_step_1`: Current target value at the forecasting origin.
- `y_step_2`: Next-period target.
- Subsequent columns represent progressively later observations.

**Purpose:** Converts a univariate time series into a multi-output regression target, allowing one model to predict an entire forecast horizon.

### **4. Multi-Step Forecast Visualization**

**Function:** `plot_multistep(y, every=1, ax=None, palette_kwargs=None)`

**Core Concept:** Visualizes multiple forecasts generated from different historical forecasting origins.

**Implementation:**

- Creates a Seaborn HUSL color palette.
- Configures the Matplotlib color cycle.
- Iterates over forecast rows according to the `every` parameter.
- Assigns future `PeriodIndex` values to each forecast.
- Plots each forecast trajectory on the same axis.

**Parameters:**

- `y`: DataFrame containing multi-step predictions.
- `every`: Controls the spacing between plotted forecast origins.
- `ax`: Optional Matplotlib axis.
- `palette_kwargs`: Optional color palette configuration.

**Purpose:** Allows comparison of overlapping multi-step forecast trajectories and their relationship with actual observations.

### **5. RMSE Evaluation Function**

**Function:** `calculate_rmse(actual, predicted)`

**Core Concept:** Introduces Root Mean Squared Error as the primary performance metric for multi-step forecasting.

**Implementation:**

```
return np.sqrt(    mean_squared_error(actual, predicted))
```

**Mathematical Representation:**

\\[ RMSE = \sqrt{ \frac{1}{n} \sum\_{i=1}^{n} (y_i-\hat{y}\_i)^2 } \\]

**Purpose:** Quantifies the average magnitude of prediction errors while penalizing larger errors more heavily.

### **6. Flu Trends — Dataset Preparation**

**Data Ingestion:** Loads `flu-trends.csv`.

**Index Configuration:**

- Converts `Week` into a weekly `PeriodIndex`.
- Sets the resulting index on the DataFrame.
- Removes the original `Week` column.

**Target Selection:** Uses `FluVisits` as the forecasting target.

### **7. Multi-Step Forecasting Dataset Construction**

**Historical Predictors:** Generates four lag features using:

```
X = make_lags(    y,    lags=4,    lead_time=1,).fillna(0.0)
```

**Future Targets:** Constructs eight future prediction columns using:

```
y = make_multistep_target(    y,    steps=8).dropna()
```

**Target Alignment:** Uses `.align(join="inner", axis=0)` to retain only forecasting origins with matching predictor and target indices.

**Result:**

- Four historical predictors.
- Eight future target values.
- One forecasting origin per row.

**Purpose:** Prepares the dataset for simultaneous prediction of eight future weekly observations.

### **8. Chronological Train/Test Split**

**Implementation:**

```
train_test_split(    X,    y,    test_size=0.25,    shuffle=False)
```

**Configuration:**

- Training set: First 75% of aligned forecasting origins.
- Testing set: Final 25%.
- `shuffle=False`: Preserves temporal ordering.

**Purpose:** Evaluates both forecasting strategies using the same chronological partition.

### **Strategy 1: Multi-Output Linear Regression**

### **9. Multi-Output Linear Regression Training**

**Model Definition:** Initializes `LinearRegression()`.

**Training:** Fits the model using the four lagged predictors and eight future target columns.

**Core Concept:** Scikit-learn's linear regression supports multiple output variables, allowing the model to learn a separate regression relationship for each forecast horizon.

**Purpose:** Establishes a linear multi-step forecasting baseline.

### **10. Generate Multi-Step Linear Regression Predictions**

**Training Predictions:** Uses `model.predict(X_train)` to generate eight-step predictions for the training set.

**Testing Predictions:** Uses `model.predict(X_test)` to generate eight-step forecasts for the testing set.

**Output Format:** Stores both prediction matrices in pandas DataFrames with:

- Original forecasting-origin indices.
- The eight target horizon column names.

### **11. Evaluate Multi-Output Linear Regression**

**Evaluation Metrics:** Calculates training and testing RMSE using `calculate_rmse()`.

**Outputs:**

- `train_rmse`: Training prediction error.
- `test_rmse`: Test prediction error.

**Purpose:** Measures how well the linear model captures the historical relationships and generalizes to unseen forecasting origins.

### **12. Visualize Linear Regression Forecasts**

**Plot Configuration:** Creates two vertically arranged plots.

**Training Forecast Visualization:**

- Plots actual training-period flu visits.
- Overlays multi-step training forecasts generated by `plot_multistep()`.

**Testing Forecast Visualization:**

- Plots actual test-period flu visits.
- Overlays multi-step test forecasts.

**Purpose:** Evaluates forecast trajectories visually and illustrates how predictions evolve across different forecasting origins.

### **Strategy 2: Direct XGBoost**

### **13. Multi-Output XGBoost Model Definition**

**Core Concept:** Extends gradient boosting to multi-output regression using scikit-learn's `MultiOutputRegressor`.

**Implementation:**

```
model = MultiOutputRegressor(    XGBRegressor())
```

**Architecture:** Creates an independent XGBoost regression estimator for each future target column.

**Purpose:** Allows nonlinear relationships between historical observations and each forecasting horizon to be learned separately.

### **14. XGBoost Training**

**Training:** Fits the multi-output estimator using the same four historical lag features and eight future target columns.

**Implementation:**

```
model.fit(    X_train,    y_train)
```

**Purpose:** Trains eight individual gradient-boosting models, each responsible for one forecast horizon.

### **15. Generate Multi-Step XGBoost Predictions**

**Training Predictions:** Generates eight-step forecasts for the training observations.

**Testing Predictions:** Generates eight-step forecasts for the testing observations.

**Output Format:** Converts both prediction matrices into pandas DataFrames with the original target column names and forecasting-origin indices.

### **16. Evaluate Direct XGBoost**

**Evaluation:** Calculates training and testing RMSE using the same evaluation function applied to linear regression.

**Outputs:**

- XGBoost training RMSE.
- XGBoost testing RMSE.

**Comparison:** Enables direct performance comparison between multi-output linear regression and multi-output XGBoost.

**Purpose:** Determines whether nonlinear gradient-boosted models improve multi-step forecasting accuracy over the linear baseline.

### **17. Visualize XGBoost Forecasts**

**Training Visualization:**

- Plots actual training observations.
- Overlays multi-step XGBoost training forecasts.

**Testing Visualization:**

- Plots actual test observations.
- Overlays multi-step XGBoost forecasts.

**Purpose:** Compares the forecast trajectories produced by the nonlinear model against the actual influenza-related office visits.

## **Generated Output Artifacts**

Running the script produces visualizations and numerical outputs during execution. The code does not explicitly export prediction results, trained models, or evaluation summaries to external files.

The following outputs are generated:

| Output                             | Description                                                                 | Generated By                       |
| ---------------------------------- | --------------------------------------------------------------------------- | ---------------------------------- |
| Hardcover sales trend plot         | Historical Hardcover sales with fitted linear regression trend.             | Linear Regression with Time Series |
| Hardcover lag plot                 | Relationship between current and previous Hardcover sales.                  | Linear Regression with Time Series |
| Tunnel traffic trend plot          | Actual traffic observations and fitted time-step regression predictions.    | Linear Regression with Time Series |
| Tunnel traffic lag plot            | Relationship between current and previous vehicle counts.                   | Linear Regression with Time Series |
| Moving average plot                | Original tunnel traffic and centered 365-day moving average.                | Trend                              |
| Linear trend plot                  | Historical tunnel traffic and fitted deterministic linear trend.            | Trend                              |
| Linear trend forecast              | Historical trend and 30-day future forecast.                                | Trend                              |
| Quadratic trend comparison         | Comparison of linear and quadratic fitted trends.                           | Trend                              |
| Quadratic trend forecast           | Future predictions generated using quadratic deterministic features.        | Trend                              |
| Weekly seasonal plot               | Comparison of tunnel traffic patterns across weeks.                         | Seasonality                        |
| Annual seasonal plot               | Comparison of tunnel traffic patterns across years.                         | Seasonality                        |
| Periodogram                        | Frequency-domain representation of tunnel traffic variation.                | Seasonality                        |
| Seasonal forecast plot             | Historical traffic, fitted seasonal values, and 90-day forecasts.           | Seasonality                        |
| Unemployment lag plot              | Relationship between unemployment rates and their previous observations.    | Time Series as Features            |
| Unemployment PACF plot             | Partial autocorrelation across 12 monthly lags.                             | Time Series as Features            |
| Flu visits time plot               | Historical weekly influenza-related office visits.                          | Time Series as Features            |
| Flu lag plots                      | Relationships between flu visits and the first 12 historical lags.          | Time Series as Features            |
| Flu PACF plot                      | Partial autocorrelation of weekly flu visits.                               | Time Series as Features            |
| Autoregressive forecast plots      | Actual flu visits compared with predictions from four target lags.          | Time Series as Features            |
| Search-term comparison plot        | Google FluCough search activity compared with flu visits.                   | Time Series as Features            |
| Extended flu forecast plot         | Test-period forecasts using search-term lags and historical flu visits.     | Time Series as Features            |
| Hybrid retail forecast plots       | Actual retail sales and trend-plus-XGBoost predictions for both industries. | Hybrid Models                      |
| Linear regression multi-step plots | Training and testing forecast trajectories for eight future target steps.   | Forecasting with Machine Learning  |
| XGBoost multi-step plots           | Training and testing forecast trajectories generated by direct XGBoost.     | Forecasting with Machine Learning  |

**Console Outputs**

The scripts also print intermediate and final numerical results, including:

- First five observations of the loaded datasets.
- Generated deterministic feature matrices.
- Linear regression coefficients and intercepts.
- Historical and future trend predictions.
- First five values of the linear and quadratic forecasts.
- Unemployment autocorrelation coefficients for lags 1–12.
- First five seasonal forecast values.
- Training and testing RMSE for multi-output linear regression.
- Training and testing RMSE for direct XGBoost.

**Important:** All generated charts are displayed through `plt.show()`. No `plt.savefig()`, `to_csv()`, or model serialization operations are included.

## **Execution & Path Configuration Notes**

### **Google Colab File Paths**

All dataset-loading operations expect files to be located under:

```
/content/data/data/
```

The scripts use both direct file paths and `pathlib.Path` for dataset access.

Examples:

```
pd.read_csv("/content/data/data/book_sales.csv")
```

And:

```
data_dir = Path("/content/data/data")tunnel = pd.read_csv(    data_dir / "tunnel.csv")
```

If running locally outside Google Colab, update the paths to match the directory where the CSV files are stored.

For example:

```
data_dir = Path("data")tunnel = pd.read_csv(    data_dir / "tunnel.csv")
```

### **Dataset Availability**

Before executing the scripts, ensure that all five datasets are available:

```
data/
├── book_sales.csv
├── tunnel.csv
├── reserve.csv
├── flu-trends.csv
└── us-retail-sales.csv
```

The scripts do not automatically download or extract these datasets.

### **Independent Sections**

The code is organized into six major time-series learning modules:

1. Linear Regression with Time Series
2. Trend
3. Seasonality
4. Time Series as Features
5. Hybrid Models
6. Forecasting with Machine Learning

Each major module contains its own library imports, visualization configuration, dataset loading, feature engineering, model training, and prediction procedures.

This organization makes it possible to execute individual modules independently, provided that their required datasets and dependencies are available.

### **Chronological Data Splitting**

Time-series forecasting requires preserving the temporal ordering of observations.

Where train/test splitting is performed, the implementation uses:

```
train_test_split(    X,    y,    shuffle=False)
```

This ensures that earlier observations are used for training and later observations are reserved for testing.

Unlike conventional machine learning experiments, randomly shuffling time-series observations can introduce future information into the training set and compromise the evaluation.

### **Forecasting Horizons and Frequency**

The scripts demonstrate several forecasting horizons:

| Module                            | Dataset         | Forecast Horizon                       |
| --------------------------------- | --------------- | -------------------------------------- |
| Trend                             | Tunnel traffic  | 30 days                                |
| Seasonality                       | Tunnel traffic  | 90 days                                |
| Time Series as Features           | Flu trends      | 60 weekly observations in the test set |
| Hybrid Models                     | US retail sales | 48 final observations                  |
| Forecasting with Machine Learning | Flu trends      | 8 future weekly steps                  |

The forecasting frequency depends on the dataset:

- Tunnel traffic: Daily.
- Unemployment: Monthly.
- Flu trends: Weekly.
- US retail sales: Monthly.

**Note:** The US retail sales script converts its monthly date index to a daily `PeriodIndex` using `.to_period("D")`. The observations nevertheless remain monthly. The underlying data frequency should be considered when interpreting its time features and forecasts.

### **Important Modeling Considerations**

**1. Trend vs. Seasonality**

A time series can contain multiple components:

- Trend: Long-term upward or downward movement.
- Seasonality: Repeating patterns associated with calendar periods.
- Residual variation: Fluctuations not explained by the modeled components.

The project progressively demonstrates how these components can be modeled separately and combined.

**2. Lag-Based Forecasting**

Lag features use previous observations to predict current or future values.

When building forecasting systems, ensure that all predictors are genuinely available at the forecast origin. In particular, future target observations must never be used as input features.

**3. Fourier Features**

The number of Fourier harmonics controls the complexity of the seasonal representation.

A larger Fourier order can capture more complex seasonal shapes but may also increase the risk of overfitting.

**4. Hybrid Modeling**

The hybrid model follows an additive structure:

\\[ \text{Forecast} = \text{Trend Prediction} + \text{Residual Prediction} \\]

The deterministic regression captures long-term movements, while XGBoost learns additional nonlinear patterns from the residuals.

**5. Multi-Step Forecasting**

The final module compares two direct multi-output approaches:

- Multi-output linear regression.
- Direct XGBoost using `MultiOutputRegressor`.

Both approaches predict eight target columns simultaneously, rather than recursively feeding each prediction back into the next forecasting step.

**6. Forecast Evaluation**

The final module uses RMSE to compare training and testing performance.

A lower testing RMSE indicates smaller prediction errors, although model selection should also consider forecast stability and performance across individual horizons.

**7. Missing Values and Data Alignment**

Lag generation and future-target construction introduce missing values through pandas `.shift()` operations.

The scripts handle these using `.dropna()` or `.fillna(0.0)`, depending on the experiment. Feature and target alignment is also performed to ensure corresponding observations are paired correctly.

*Implementation note:* The eight-column multi-step target construction uses `shift(-0)` for its first column, meaning `y_step_1` represents the value at the forecast origin itself; the subsequent columns represent future observations. Also, the final test-period forecasts use actual historical lag values available at each forecasting origin, rather than recursively feeding predictions back into the model.

---

# DL-code.py

## Overview

`DL-code.py` is an end-to-end, progressive reference script covering foundational **Deep Learning** concepts in Python using **TensorFlow** and **Keras**. The script walks step-by-step from the mathematical mechanics of a single linear neuron and multi-layer perceptrons (MLPs) to training with Stochastic Gradient Descent (Adam), preventing overfitting via Early Stopping, stabilizing deep networks with Dropout and Batch Normalization, and solving binary classification problems with sigmoid outputs and binary cross-entropy.

---

## Prerequisites & Dependencies

This project is designed for use in a [**Google Colab**](https://colab.research.google.com/) environment.

To run `DL-code.py`, you need **Python 3.8+** and the following libraries:

| Library | Purpose in Script |
| :--- | :--- |
| `tensorflow` / `keras` | Building `Sequential` neural networks, defining layers (`Input`, `Dense`, `Dropout`, `BatchNormalization`), configuring callbacks (`EarlyStopping`), compiling optimizers/losses, and training/inference. |
| `pandas` | Data loading (`read_csv`), train/validation splitting (`sample`, `drop`), manual Min-Max normalization, missing-column filtering, and training history analysis. |
| `matplotlib` | Configuring plot themes (`seaborn-v0_8-whitegrid`), typography (`plt.rc`), and rendering training/validation loss and accuracy curves via `pandas.DataFrame.plot()`. |

### Installation

Install all required packages via `pip`:

```bash
pip install tensorflow pandas matplotlib
```

---

## Environment Setup & Data Extraction

At the beginning of `DL-code.py`, the standard-library `zipfile` module extracts `data.zip` into a local `data/` directory:

```python
import zipfile

with zipfile.ZipFile("data.zip", "r") as zip_ref:
    zip_ref.extractall("data")
```

Ensure `data.zip` is located in your current working directory prior to executing the script.

---

## Datasets Used

The script utilizes **two tabular datasets** extracted from `data.zip`:

| Dataset Filename | Domain / Description | Target Variable | Task Type | Modules Used |
| :--- | :--- | :--- | :--- | :--- |
| `red-wine.csv` | Physicochemical properties of red wine samples (e.g., acidity, sugar, chlorides, sulphates, alcohol). | `quality` (Continuous/Ordinal score) | Regression (`loss='mae'`) | Modules 3, 4, and 5 |
| `ion.csv` | Johns Hopkins Ionosphere radar dataset containing 34 numerical signal attributes and a categorical radar return label (`'good'` or `'bad'`). | `Class` (`0` = `'good'`, `1` = `'bad'`) | Binary Classification (`loss='binary_crossentropy'`) | Module 6 |

---

## Module-by-Module Breakdown

### 1. A Single Neuron

* **Mathematical Foundations:**
  * **Single-Input Linear Unit:** Computes $y = w \cdot x + b$ manually in Python (`w = 2.5`, `x = 5`, `b = 90`) to illustrate how a single neuron scales an input by a weight and shifts it by a bias.
  * **Multi-Input Linear Unit:** Computes $y = w_0 x_0 + w_1 x_1 + w_2 x_2 + b$ across three nutritional features (`Sugars`, `Fiber`, `Protein`).
* **Keras Implementation:**
  * Constructs a single-neuron `keras.Sequential` model using `layers.Dense(units=1, input_shape=[3])`.
  * Demonstrates the modern, recommended alternative using an explicit `keras.Input(shape=(3,))` layer followed by `layers.Dense(units=1)`.
  * Inspects layer shapes and trainable parameter counts ($3 \text{ weights} + 1 \text{ bias} = 4 \text{ parameters}$) via `model.summary()`.

---

### 2. Deep Neural Networks

* **From Linear Models to Non-Linear Depth:**
  * Contrasts a single-layer linear model (`keras.Input(shape=(2,))` $\rightarrow$ `layers.Dense(units=1)`) with a multi-layer deep neural network capable of learning non-linear relationships.
* **Hidden Layers & Activation Functions:**
  * Stacks two hidden `Dense` layers (`units=4` and `units=3`) equipped with Rectified Linear Unit (`activation='relu'`) activations, followed by a linear output layer (`layers.Dense(units=1)`) without an activation function for regression.
  * Shows both inline `input_shape=[2]` syntax and explicit `keras.Input(shape=(2,))` syntax, ending with `model.summary()`.

---

### 3. Stochastic Gradient Descent

* **Data Preparation & Leakage-Free Scaling (`red-wine.csv`):**
  * Splits the dataset into 70% training (`df_train`) and 30% validation (`df_valid`) using `red_wine.sample(frac=0.7, random_state=0)`.
  * Computes feature-wise minimums (`min_`) and maximums (`max_`) **exclusively on `df_train`**, then applies Min-Max scaling $(x - \min) / (\max - \min)$ to both `df_train` and `df_valid` to map values into $[0, 1]$.
  * Separates predictors (`X_train`, `X_valid`) from the `quality` target (`y_train`, `y_valid`).
* **Model Architecture & Training:**
  * Builds a high-capacity 3-hidden-layer MLP (`512` $\rightarrow$ `512` $\rightarrow$ `512` $\rightarrow$ `1` units) with `'relu'` activations.
  * Compiles with the **Adam** optimizer (`optimizer='adam'`) and **Mean Absolute Error** loss (`loss='mae'`).
  * Trains for `epochs=10` with `batch_size=256`, passing `validation_data=(X_valid, y_valid)`.
* **Diagnostics & Inference:**
  * Converts `history.history` into a `pandas.DataFrame` (`history_df`), plots training loss and combined training/validation loss curves, and generates sample predictions on `X_valid`.

---

### 4. Overfitting and Underfitting

* **Preventing Overfitting with Early Stopping:**
  * Reuses the normalized 70/30 `red-wine.csv` split and the $3 \times 512$ ReLU architecture.
  * Configures `callbacks.EarlyStopping` with:
    * `min_delta=0.001`: Minimum validation loss improvement required to qualify as progress.
    * `patience=20`: Number of consecutive epochs without improvement allowed before halting training.
    * `restore_best_weights=True`: Automatically rolls back model weights to the epoch that achieved the lowest `val_loss`.
* **Long-Horizon Training & Analysis:**
  * Trains for up to `epochs=500` (`batch_size=256`, `verbose=0`) with `callbacks=[early_stopping]`.
  * Extracts `minimum_validation_loss`, computes `best_epoch = history_df['val_loss'].idxmin() + 1`, prints total epochs completed before stopping, plots learning curves, and runs inference on `X_valid`.

---

### 5. Dropout and Batch Normalization

* **Visualization Styling:**
  * Configures `matplotlib` with the `'seaborn-v0_8-whitegrid'` style, `autolayout=True`, and bold axis titles/labels.
* **Regularization & Training Stabilization (`red-wine.csv`):**
  * Uses the raw (unscaled) 70/30 `red-wine.csv` split to demonstrate how **Batch Normalization** stabilizes unnormalized inputs internally.
  * Builds a wide 3-block network (`1024` units per block), where each block follows the pattern:
    $$\text{Dense}(1024, \text{relu}) \rightarrow \text{Dropout}(\text{rate}=0.3) \rightarrow \text{BatchNormalization}()$$
    ending with a single linear output unit `layers.Dense(1)`.
* **Training & Evaluation:**
  * Compiles with `optimizer='adam'` and `loss='mae'`, trains for `epochs=100` (`batch_size=256`, `verbose=0`), plots `loss` vs. `val_loss`, reports the minimum validation MAE, and outputs predictions.

---

### 6. Binary Classification

* **Target Encoding & Preprocessing (`ion.csv`):**
  * Loads `ion.csv` (`index_col=0`) and maps string labels in `'Class'` (`'good'` $\rightarrow$ `0`, `'bad'` $\rightarrow$ `1`).
  * Performs a 70/30 train-validation split (`random_state=0`) and applies training-derived Min-Max scaling to $[0, 1]$.
  * Removes constant/zero-variance columns (which produce `NaN` after division by `max_ - min_ = 0`) using `df_train.columns[df_train.notna().any()]` across both splits.
* **Classification Architecture & Loss:**
  * Builds a compact MLP (`4` $\rightarrow$ `4` $\rightarrow$ `1` units) using `'relu'` in the hidden layers and `activation='sigmoid'` in the output layer to squash outputs into probabilities $p \in [0, 1]$.
  * Compiles with `optimizer='adam'`, `loss='binary_crossentropy'`, and `metrics=['binary_accuracy']`.
* **Training, Learning Curves & Thresholding:**
  * Trains for up to `epochs=1000` (`batch_size=512`, `verbose=0`) with `EarlyStopping(patience=10, min_delta=0.001, restore_best_weights=True)`.
  * Plots loss and accuracy curves starting from epoch 5 (`history_df.loc[5:, ...]`) to skip initial transient spikes, prints best validation loss and accuracy, and thresholds predicted probabilities (`y_prob >= 0.5`) into binary integer class predictions (`y_pred`).

---

## Execution & Path Configuration Notes

* **Google Colab File Paths:** All `pd.read_csv()` calls point to `/content/data/data/<filename>.csv`. If running locally outside of Google Colab, update these paths to match your local extraction directory (e.g., `data/data/red-wine.csv` or `data/red-wine.csv`).
* **Plotting in Non-Interactive Environments:** The script calls `DataFrame.plot()` without explicit `plt.show()` statements (standard in Jupyter/Colab notebooks). If running `DL-code.py` as a standalone terminal script, append `import matplotlib.pyplot as plt; plt.show()` after plot calls to display figures.
* **Independent Sections:** Every module re-imports its required libraries and reloads its dataset independently, allowing each section to be executed standalone as a notebook cell once `data.zip` is extracted.
