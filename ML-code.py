import zipfile

with zipfile.ZipFile("data.zip", "r") as zip_ref:
    zip_ref.extractall("data")

# ============================================================
# INTRO TO MACHINE LEARNING: HOW DOES MODELS WORK
# ============================================================

# ------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ------------------------------------------------------------

import pandas as pd

from sklearn.tree import DecisionTreeRegressor


# ------------------------------------------------------------
# 2. LOAD THE DATASET
# ------------------------------------------------------------

# Read historical house sales data
# Replace the file path with the actual dataset location

home_data = pd.read_csv("/content/data/data/melb_data.csv")


# ------------------------------------------------------------
# 3. SELECT FEATURES
# ------------------------------------------------------------

# Input variables used to predict house prices

features = [
    "Rooms",
    "Bathroom",
    "Landsize",
    "Lattitude",
    "Longtitude"
]

# X contains the independent variables (features)
X = home_data[features]


# ------------------------------------------------------------
# 4. SELECT TARGET
# ------------------------------------------------------------

# Target variable: house sale price

y = home_data["Price"]


# ------------------------------------------------------------
# 5. CREATE THE DECISION TREE MODEL
# ------------------------------------------------------------

# Initialise a Decision Tree Regressor

model = DecisionTreeRegressor(
    random_state=1
)


# ------------------------------------------------------------
# 6. TRAIN / FIT THE MODEL
# ------------------------------------------------------------

# Learn patterns from the historical data

model.fit(X, y)


# ------------------------------------------------------------
# 7. GENERATE PREDICTIONS
# ------------------------------------------------------------

# Predict prices using the trained model

predictions = model.predict(X)

# Display the first five predictions
print(predictions[:5])


# ============================================================
# INTRO TO MACHINE LEARNING: BASIC DATA EXPLORATION
# ============================================================

# ------------------------------------------------------------
# 1. IMPORT LIBRARIES
# ------------------------------------------------------------

import pandas as pd


# ------------------------------------------------------------
# 2. LOAD THE DATASET
# ------------------------------------------------------------

# Store the file path
melbourne_file_path = (
    "/content/data/data/melb_data.csv"
)

# Read the CSV file into a DataFrame
melbourne_data = pd.read_csv(melbourne_file_path)


# ------------------------------------------------------------
# 3. EXPLORE THE DATASET
# ------------------------------------------------------------

# Display the first five rows
print("FIRST FIVE ROWS:")
print(melbourne_data.head())

# Display the last five rows
print("\nLAST FIVE ROWS:")
print(melbourne_data.tail())

# Display the first ten rows
print("\nFIRST TEN ROWS:")
print(melbourne_data.head(10))

# Display the dimensions (rows, columns)
print("\nDATASET DIMENSIONS:")
print(melbourne_data.shape)

# Display column names
print("\nCOLUMN NAMES:")
print(melbourne_data.columns)

# Display data types and non-null counts
print("\nDATASET INFORMATION:")
melbourne_data.info()


# ------------------------------------------------------------
# 4. SUMMARY STATISTICS
# ------------------------------------------------------------

# Descriptive statistics for numerical columns
print("\nDESCRIPTIVE STATISTICS:")
print(melbourne_data.describe())

# Mean of numerical columns
print("\nMEAN:")
print(melbourne_data.mean(numeric_only=True))

# Median of numerical columns
print("\nMEDIAN:")
print(melbourne_data.median(numeric_only=True))

# Standard deviation
print("\nSTANDARD DEVIATION:")
print(melbourne_data.std(numeric_only=True))

# Minimum values
print("\nMINIMUM:")
print(melbourne_data.min(numeric_only=True))

# Maximum values
print("\nMAXIMUM:")
print(melbourne_data.max(numeric_only=True))


# ------------------------------------------------------------
# 5. MISSING VALUES
# ------------------------------------------------------------

# Count non-missing values in each column
print("\nNON-MISSING VALUES:")
print(melbourne_data.count())

# Count missing values in each column
print("\nMISSING VALUES:")
print(melbourne_data.isnull().sum())


# ------------------------------------------------------------
# 6. ANALYSE A SPECIFIC COLUMN
# ------------------------------------------------------------

# Descriptive statistics for house prices
print("\nHOUSE PRICE STATISTICS:")
print(melbourne_data["Price"].describe())

# Average house price
print("\nAVERAGE HOUSE PRICE:")
print(melbourne_data["Price"].mean())

# Median house price
print("\nMEDIAN HOUSE PRICE:")
print(melbourne_data["Price"].median())

# Maximum house price
print("\nMAXIMUM HOUSE PRICE:")
print(melbourne_data["Price"].max())


# ============================================================
# INTRO TO MACHINE LEARNING: YOUR FIRST MACHINE LEARNING MODEL
# ============================================================

# 1. IMPORT LIBRARIES
import pandas as pd
from sklearn.tree import DecisionTreeRegressor


# 2. LOAD DATASET
melbourne_file_path = '/content/data/data/melb_data.csv'

melbourne_data = pd.read_csv(melbourne_file_path)


# 3. INSPECT AVAILABLE COLUMNS
print("Available columns:")
print(melbourne_data.columns)


# 4. HANDLE MISSING VALUES
# Remove observations containing at least one missing value.
melbourne_data = melbourne_data.dropna(axis=0)

print("\nDataset dimensions after removing missing values:")
print(melbourne_data.shape)


# 5. SELECT THE PREDICTION TARGET (y)
# Price is the variable that the model must predict.
y = melbourne_data.Price


# 6. SELECT THE FEATURES (X)
# These variables will be used to predict house prices.
melbourne_features = [
    'Rooms',
    'Bathroom',
    'Landsize',
    'Lattitude',
    'Longtitude'
]

X = melbourne_data[melbourne_features]


# 7. INSPECT FEATURES AND TARGET
print("\nFeature columns:")
print(X.columns)

print("\nFeature summary statistics:")
print(X.describe())

print("\nFirst five observations:")
print(X.head())

print("\nTarget summary statistics:")
print(y.describe())

print("\nFeature dimensions:", X.shape)
print("Target dimensions:", y.shape)


# 8. DEFINE THE MODEL
# random_state ensures reproducibility.
melbourne_model = DecisionTreeRegressor(random_state=1)


# 9. FIT THE MODEL
# Learn patterns from the features (X) and target (y).
melbourne_model.fit(X, y)


# 10. GENERATE PREDICTIONS
# Demonstrate predictions using the first five observations.
sample_houses = X.head()

predictions = melbourne_model.predict(sample_houses)


# 11. DISPLAY RESULTS
print("\nMaking predictions for the following 5 houses:")
print(sample_houses)

print("\nThe predictions are:")
print(predictions)


# ============================================================
# INTRO TO MACHINE LEARNING: MODEL VALIDATION
# ============================================================


# 1. IMPORT LIBRARIES
import pandas as pd

from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


# 2. LOAD DATASET
melbourne_file_path = '/content/data/data/melb_data.csv'

melbourne_data = pd.read_csv(melbourne_file_path)


# 3. HANDLE MISSING VALUES
filtered_melbourne_data = melbourne_data.dropna(axis=0)


# 4. SELECT TARGET (y)
y = filtered_melbourne_data.Price


# 5. SELECT FEATURES (X)
melbourne_features = [
    'Rooms',
    'Bathroom',
    'Landsize',
    'BuildingArea',
    'YearBuilt',
    'Lattitude',
    'Longtitude'
]

X = filtered_melbourne_data[melbourne_features]


# ============================================================
# PART A: IN-SAMPLE MODEL VALIDATION
# ============================================================

# 6. DEFINE MODEL
melbourne_model = DecisionTreeRegressor()

# 7. FIT MODEL USING THE ENTIRE DATASET
melbourne_model.fit(X, y)

# 8. PREDICT USING TRAINING DATA
predicted_home_prices = melbourne_model.predict(X)

# 9. CALCULATE IN-SAMPLE MAE
in_sample_mae = mean_absolute_error(
    y,
    predicted_home_prices
)

print("In-sample MAE:", in_sample_mae)


# ============================================================
# PART B: OUT-OF-SAMPLE MODEL VALIDATION
# ============================================================

# 10. SPLIT DATA INTO TRAINING AND VALIDATION SETS
train_X, val_X, train_y, val_y = train_test_split(
    X,
    y,
    random_state=0
)

# 11. DEFINE MODEL
melbourne_model = DecisionTreeRegressor()

# 12. FIT MODEL USING TRAINING DATA ONLY
melbourne_model.fit(train_X, train_y)

# 13. GENERATE VALIDATION PREDICTIONS
val_predictions = melbourne_model.predict(val_X)

# 14. CALCULATE VALIDATION MAE
val_mae = mean_absolute_error(
    val_y,
    val_predictions
)

print("Validation MAE:", val_mae)


# ============================================================
# PART C: COMPARE MODEL PERFORMANCE
# ============================================================

print("\nMODEL PERFORMANCE COMPARISON")

print("In-sample MAE:", in_sample_mae)
print("Validation MAE:", val_mae)



# ============================================================
# INTRO TO MACHINE LEARNING: UNDERFITTING AND OVERFITTING
# ============================================================


# 1. IMPORT LIBRARIES
import pandas as pd

from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split


# 2. LOAD DATASET
melbourne_file_path = '/content/data/data/melb_data.csv'

melbourne_data = pd.read_csv(melbourne_file_path)


# 3. HANDLE MISSING VALUES
filtered_melbourne_data = melbourne_data.dropna(axis=0)


# 4. SELECT TARGET (y)
y = filtered_melbourne_data.Price


# 5. SELECT FEATURES (X)
melbourne_features = [
    'Rooms',
    'Bathroom',
    'Landsize',
    'BuildingArea',
    'YearBuilt',
    'Lattitude',
    'Longtitude'
]

X = filtered_melbourne_data[melbourne_features]


# 6. SPLIT DATA INTO TRAINING AND VALIDATION SETS
train_X, val_X, train_y, val_y = train_test_split(
    X,
    y,
    random_state=0
)


# ============================================================
# 7. CREATE REUSABLE MAE FUNCTION
# ============================================================

def get_mae(max_leaf_nodes, train_X, val_X, train_y, val_y):

    # Define model
    model = DecisionTreeRegressor(
        max_leaf_nodes=max_leaf_nodes,
        random_state=0
    )

    # Train model
    model.fit(train_X, train_y)

    # Generate validation predictions
    preds_val = model.predict(val_X)

    # Calculate validation MAE
    mae = mean_absolute_error(val_y, preds_val)

    return mae


# ============================================================
# 8. COMPARE DIFFERENT TREE SIZES
# ============================================================

candidate_max_leaf_nodes = [5, 50, 500, 5000]

for max_leaf_nodes in candidate_max_leaf_nodes:

    my_mae = get_mae(
        max_leaf_nodes,
        train_X,
        val_X,
        train_y,
        val_y
    )

    print(
        "Max leaf nodes: %d \t Mean Absolute Error: %d"
        % (max_leaf_nodes, my_mae)
    )


# ============================================================
# 9. IDENTIFY THE BEST TREE SIZE AUTOMATICALLY
# ============================================================

best_mae = float('inf')
best_tree_size = None

for max_leaf_nodes in candidate_max_leaf_nodes:

    mae = get_mae(
        max_leaf_nodes,
        train_X,
        val_X,
        train_y,
        val_y
    )

    if mae < best_mae:
        best_mae = mae
        best_tree_size = max_leaf_nodes

print("\nBEST MODEL CONFIGURATION")
print("Best maximum leaf nodes:", best_tree_size)
print("Lowest validation MAE:", best_mae)


# ============================================================
# 10. TRAIN FINAL MODEL
# ============================================================

final_model = DecisionTreeRegressor(
    max_leaf_nodes=best_tree_size,
    random_state=0
)

final_model.fit(train_X, train_y)


# ============================================================
# 11. GENERATE FINAL VALIDATION PREDICTIONS
# ============================================================

final_predictions = final_model.predict(val_X)

final_mae = mean_absolute_error(
    val_y,
    final_predictions
)

print("\nFINAL MODEL VALIDATION")
print("Final validation MAE:", final_mae)



# ============================================================
# INTRO TO MACHINE LEARNING: RANDOM FORESTS
# ============================================================


# 1. IMPORT LIBRARIES
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


# 2. LOAD DATASET
melbourne_file_path = '/content/data/data/melb_data.csv'

melbourne_data = pd.read_csv(melbourne_file_path)


# 3. HANDLE MISSING VALUES
melbourne_data = melbourne_data.dropna(axis=0)


# 4. SELECT TARGET (y)
y = melbourne_data.Price


# 5. SELECT FEATURES (X)
melbourne_features = [
    'Rooms',
    'Bathroom',
    'Landsize',
    'BuildingArea',
    'YearBuilt',
    'Lattitude',
    'Longtitude'
]

X = melbourne_data[melbourne_features]


# 6. SPLIT DATA INTO TRAINING AND VALIDATION SETS
train_X, val_X, train_y, val_y = train_test_split(
    X,
    y,
    random_state=0
)


# ============================================================
# 7. DEFINE RANDOM FOREST MODEL
# ============================================================

forest_model = RandomForestRegressor(
    random_state=1
)


# ============================================================
# 8. TRAIN MODEL
# ============================================================

forest_model.fit(train_X, train_y)


# ============================================================
# 9. GENERATE VALIDATION PREDICTIONS
# ============================================================

melb_preds = forest_model.predict(val_X)


# ============================================================
# 10. EVALUATE MODEL
# ============================================================

forest_mae = mean_absolute_error(
    val_y,
    melb_preds
)

print("Random Forest MAE:", forest_mae)


# ============================================================
# 11. DISPLAY MODEL INFORMATION
# ============================================================

print("\nRandom Forest model:")
print(forest_model)

print("\nNumber of trees:")
print(forest_model.n_estimators)



# ============================================================
# INTRO TO MACHINE LEARNING: MACHINE LEARNING COMPETITIONS
# ============================================================


# 1. IMPORT LIBRARIES
import pandas as pd

from sklearn.ensemble import RandomForestRegressor


# 2. LOAD DATASETS
train_data = pd.read_csv(
    '/content/data/data/train.csv'
)

test_data = pd.read_csv(
    '/content/data/data/test.csv'
)


# 3. SELECT TARGET
y = train_data.SalePrice


# 4. SELECT FEATURES
features = [
    'LotArea',
    'YearBuilt',
    '1stFlrSF',
    '2ndFlrSF',
    'FullBath',
    'BedroomAbvGr',
    'TotRmsAbvGrd'
]

X = train_data[features]

X_test = test_data[features]


# 5. DEFINE RANDOM FOREST MODEL
model = RandomForestRegressor(
    n_estimators=100,
    random_state=1
)


# 6. TRAIN MODEL
model.fit(X, y)


# 7. GENERATE TEST PREDICTIONS
predictions = model.predict(X_test)


# 8. CREATE SUBMISSION DATAFRAME
output = pd.DataFrame({
    'Id': test_data.Id,
    'SalePrice': predictions
})


# 9. EXPORT SUBMISSION FILE
output.to_csv(
    'submission.csv',
    index=False
)


# 10. INSPECT SUBMISSION
print(output.head())

print("\nSubmission dimensions:")
print(output.shape)

print("\nSubmission saved as submission.csv")


# ============================================================
# INTERMEDIATE MACHINE LEARNING: INTRODUCTION
# ============================================================

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor


# 1. LOAD TRAINING AND TEST DATASETS
# ------------------------------------------------------------

train_data = pd.read_csv("/content/data/data/train.csv")
test_data = pd.read_csv("/content/data/data/test.csv")


# 2. SEPARATE TARGET FROM FEATURES
# ------------------------------------------------------------

y = train_data["SalePrice"]

X = train_data.drop(columns=["SalePrice"])


# 3. REMOVE ID COLUMN FROM PREDICTORS
# ------------------------------------------------------------

test_ids = test_data["Id"]

X = X.drop(columns=["Id"])
test_data = test_data.drop(columns=["Id"])


# 4. IDENTIFY CATEGORICAL AND NUMERICAL COLUMNS
# ------------------------------------------------------------

categorical_cols = X.select_dtypes(
    include=["object"]
).columns

numerical_cols = X.select_dtypes(
    exclude=["object"]
).columns


# 5. NUMERICAL PREPROCESSING
# ------------------------------------------------------------

numerical_transformer = SimpleImputer(
    strategy="median"
)


# 6. CATEGORICAL PREPROCESSING
# ------------------------------------------------------------

categorical_transformer = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)


# 7. COMBINE PREPROCESSING
# ------------------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numerical_transformer, numerical_cols),
        ("cat", categorical_transformer, categorical_cols)
    ]
)


# 8. DEFINE MODEL
# ------------------------------------------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=0
)


# 9. CREATE PIPELINE
# ------------------------------------------------------------

my_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# 10. TRAIN MODEL
# ------------------------------------------------------------

my_pipeline.fit(X, y)


# 11. GENERATE PREDICTIONS
# ------------------------------------------------------------

predictions = my_pipeline.predict(test_data)


# 12. CREATE SUBMISSION
# ------------------------------------------------------------

submission = pd.DataFrame({
    "Id": test_ids,
    "SalePrice": predictions
})

submission.to_csv("submission.csv", index=False)

print("Submission file created successfully!")
print(submission.head())


# ============================================================
# INTERMEDIATE MACHINE LEARNING: MISSING VALUES
# ============================================================

# 1. IMPORT LIBRARIES
# ------------------------------------------------------------

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.impute import SimpleImputer


# 2. LOAD AND PREPARE DATA
# ------------------------------------------------------------

# Load Melbourne Housing dataset
data = pd.read_csv(
    '/content/data/data/melb_data.csv'
)

# Define target variable
y = data['Price']

# Select numerical predictors
melb_predictors = data.drop(['Price'], axis=1)
X = melb_predictors.select_dtypes(exclude=['object'])

# Split into training and validation datasets
X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    train_size=0.8,
    test_size=0.2,
    random_state=0
)


# 3. DEFINE MODEL EVALUATION FUNCTION
# ------------------------------------------------------------

def score_dataset(X_train, X_valid, y_train, y_valid):

    # Define Random Forest model
    model = RandomForestRegressor(
        n_estimators=10,
        random_state=0
    )

    # Train model
    model.fit(X_train, y_train)

    # Generate predictions
    preds = model.predict(X_valid)

    # Calculate MAE
    return mean_absolute_error(y_valid, preds)


# 4. IDENTIFY COLUMNS WITH MISSING VALUES
# ------------------------------------------------------------

cols_with_missing = [
    col for col in X_train.columns
    if X_train[col].isnull().any()
]


# 5. APPROACH 1 - DROP COLUMNS
# ------------------------------------------------------------

# Remove columns containing missing values
reduced_X_train = X_train.drop(
    cols_with_missing,
    axis=1
)

reduced_X_valid = X_valid.drop(
    cols_with_missing,
    axis=1
)

# Evaluate model
mae_approach_1 = score_dataset(
    reduced_X_train,
    reduced_X_valid,
    y_train,
    y_valid
)


# 6. APPROACH 2 - IMPUTATION
# ------------------------------------------------------------

# Define imputer (mean strategy by default)
my_imputer = SimpleImputer()

# Fit on training data and transform
imputed_X_train = pd.DataFrame(
    my_imputer.fit_transform(X_train),
    columns=X_train.columns,
    index=X_train.index
)

# Transform validation data using training statistics
imputed_X_valid = pd.DataFrame(
    my_imputer.transform(X_valid),
    columns=X_valid.columns,
    index=X_valid.index
)

# Evaluate model
mae_approach_2 = score_dataset(
    imputed_X_train,
    imputed_X_valid,
    y_train,
    y_valid
)


# 7. APPROACH 3 - IMPUTATION + MISSING INDICATORS
# ------------------------------------------------------------

# Copy original datasets
X_train_plus = X_train.copy()
X_valid_plus = X_valid.copy()

# Create Boolean indicators for missing values
for col in cols_with_missing:

    X_train_plus[col + '_was_missing'] = (
        X_train_plus[col].isnull()
    )

    X_valid_plus[col + '_was_missing'] = (
        X_valid_plus[col].isnull()
    )

# Define imputer
my_imputer = SimpleImputer()

# Fit and transform training data
imputed_X_train_plus = pd.DataFrame(
    my_imputer.fit_transform(X_train_plus),
    columns=X_train_plus.columns,
    index=X_train_plus.index
)

# Transform validation data
imputed_X_valid_plus = pd.DataFrame(
    my_imputer.transform(X_valid_plus),
    columns=X_valid_plus.columns,
    index=X_valid_plus.index
)

# Evaluate model
mae_approach_3 = score_dataset(
    imputed_X_train_plus,
    imputed_X_valid_plus,
    y_train,
    y_valid
)


# 8. COMPARE RESULTS
# ------------------------------------------------------------

results = pd.DataFrame({
    'Approach': [
        'Drop columns',
        'Imputation',
        'Imputation + indicators'
    ],
    'MAE': [
        mae_approach_1,
        mae_approach_2,
        mae_approach_3
    ]
})

# Sort by MAE, from lowest to highest
results = results.sort_values(
    by='MAE',
    ascending=True
)

print("\nMODEL PERFORMANCE COMPARISON")
print(results)


# 9. INVESTIGATE MISSING VALUES
# ------------------------------------------------------------

# Dataset dimensions
print("\nTRAINING DATA DIMENSIONS")
print(X_train.shape)

# Missing values by column
missing_val_count_by_column = X_train.isnull().sum()

# Display columns with missing values only
print("\nMISSING VALUES BY COLUMN")
print(
    missing_val_count_by_column[
        missing_val_count_by_column > 0
    ]
)


# ============================================================
# INTERMEDIATE MACHINE LEARNING: CATEGORICAL VARIABLES
# ============================================================


# 1. IMPORT LIBRARIES
# ------------------------------------------------------------

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from sklearn.preprocessing import (
    OrdinalEncoder,
    OneHotEncoder
)


# 2. LOAD DATA
# ------------------------------------------------------------

data = pd.read_csv(
    '/content/data/data/melb_data.csv'
)

# Separate target and predictors
y = data['Price']
X = data.drop(['Price'], axis=1)

# Split into training and validation datasets
X_train_full, X_valid_full, y_train, y_valid = train_test_split(
    X,
    y,
    train_size=0.8,
    test_size=0.2,
    random_state=0
)


# 3. REMOVE COLUMNS WITH MISSING VALUES
# ------------------------------------------------------------

# Identify columns with missing values in training data
cols_with_missing = [
    col for col in X_train_full.columns
    if X_train_full[col].isnull().any()
]

# Remove the same columns from both datasets
X_train_full = X_train_full.drop(
    cols_with_missing,
    axis=1
)

X_valid_full = X_valid_full.drop(
    cols_with_missing,
    axis=1
)


# 4. SELECT CATEGORICAL AND NUMERICAL VARIABLES
# ------------------------------------------------------------

# Categorical variables with fewer than 10 unique values
low_cardinality_cols = [
    cname
    for cname in X_train_full.columns
    if (
        X_train_full[cname].nunique() < 10
        and X_train_full[cname].dtype == 'object'
    )
]

# Numerical variables
numerical_cols = [
    cname
    for cname in X_train_full.columns
    if X_train_full[cname].dtype in ['int64', 'float64']
]

# Combine selected columns
my_cols = low_cardinality_cols + numerical_cols

# Create selected datasets
X_train = X_train_full[my_cols].copy()
X_valid = X_valid_full[my_cols].copy()


# 5. IDENTIFY CATEGORICAL COLUMNS
# ------------------------------------------------------------

s = X_train.dtypes == 'object'

object_cols = list(s[s].index)

print("Categorical variables:")
print(object_cols)


# 6. DEFINE MODEL EVALUATION FUNCTION
# ------------------------------------------------------------

def score_dataset(X_train, X_valid, y_train, y_valid):

    # Define Random Forest model
    model = RandomForestRegressor(
        n_estimators=100,
        random_state=0
    )

    # Train model
    model.fit(X_train, y_train)

    # Generate predictions
    preds = model.predict(X_valid)

    # Calculate MAE
    return mean_absolute_error(y_valid, preds)


# 7. APPROACH 1 - DROP CATEGORICAL VARIABLES
# ------------------------------------------------------------

# Keep numerical columns only
drop_X_train = X_train.select_dtypes(
    exclude=['object']
)

drop_X_valid = X_valid.select_dtypes(
    exclude=['object']
)

# Evaluate model
mae_approach_1 = score_dataset(
    drop_X_train,
    drop_X_valid,
    y_train,
    y_valid
)


# 8. APPROACH 2 - ORDINAL ENCODING
# ------------------------------------------------------------

# Copy original datasets
label_X_train = X_train.copy()
label_X_valid = X_valid.copy()

# Define ordinal encoder
ordinal_encoder = OrdinalEncoder()

# Fit and transform training data
label_X_train[object_cols] = ordinal_encoder.fit_transform(
    X_train[object_cols]
)

# Transform validation data
label_X_valid[object_cols] = ordinal_encoder.transform(
    X_valid[object_cols]
)

# Evaluate model
mae_approach_2 = score_dataset(
    label_X_train,
    label_X_valid,
    y_train,
    y_valid
)


# 9. APPROACH 3 - ONE-HOT ENCODING
# ------------------------------------------------------------

# Define one-hot encoder
OH_encoder = OneHotEncoder(
    handle_unknown='ignore',
    sparse_output=False
)

# Fit and transform training categorical variables
OH_cols_train = pd.DataFrame(
    OH_encoder.fit_transform(X_train[object_cols]),
    index=X_train.index
)

# Transform validation categorical variables
OH_cols_valid = pd.DataFrame(
    OH_encoder.transform(X_valid[object_cols]),
    index=X_valid.index
)

# Remove original categorical columns
num_X_train = X_train.drop(
    object_cols,
    axis=1
)

num_X_valid = X_valid.drop(
    object_cols,
    axis=1
)

# Combine numerical and encoded categorical columns
OH_X_train = pd.concat(
    [num_X_train, OH_cols_train],
    axis=1
)

OH_X_valid = pd.concat(
    [num_X_valid, OH_cols_valid],
    axis=1
)

# Ensure all column names are strings
OH_X_train.columns = OH_X_train.columns.astype(str)
OH_X_valid.columns = OH_X_valid.columns.astype(str)

# Evaluate model
mae_approach_3 = score_dataset(
    OH_X_train,
    OH_X_valid,
    y_train,
    y_valid
)


# 10. COMPARE RESULTS
# ------------------------------------------------------------

results = pd.DataFrame({
    'Approach': [
        'Drop categorical variables',
        'Ordinal encoding',
        'One-hot encoding'
    ],
    'MAE': [
        mae_approach_1,
        mae_approach_2,
        mae_approach_3
    ]
})

# Sort from lowest to highest MAE
results = results.sort_values(
    by='MAE',
    ascending=True
)

print("\nMODEL PERFORMANCE COMPARISON")
print(results)


# ============================================================
# INTERMEDIATE MACHINE LEARNING: PIPELINES
# ============================================================


# 1. IMPORT LIBRARIES
# ------------------------------------------------------------

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error


# 2. LOAD DATA
# ------------------------------------------------------------

data = pd.read_csv(
    '/content/data/data/melb_data.csv'
)

# Separate target from predictors
y = data['Price']
X = data.drop(['Price'], axis=1)


# 3. SPLIT DATA
# ------------------------------------------------------------

X_train_full, X_valid_full, y_train, y_valid = train_test_split(
    X,
    y,
    train_size=0.8,
    test_size=0.2,
    random_state=0
)


# 4. IDENTIFY CATEGORICAL AND NUMERICAL COLUMNS
# ------------------------------------------------------------

# Categorical columns with low cardinality
categorical_cols = [
    cname for cname in X_train_full.columns
    if (
        X_train_full[cname].nunique() < 10
        and X_train_full[cname].dtype == 'object'
    )
]

# Numerical columns
numerical_cols = [
    cname for cname in X_train_full.columns
    if X_train_full[cname].dtype in ['int64', 'float64']
]

# Keep selected columns
my_cols = categorical_cols + numerical_cols

X_train = X_train_full[my_cols].copy()
X_valid = X_valid_full[my_cols].copy()


# 5. NUMERICAL PREPROCESSING
# ------------------------------------------------------------

# Replace missing numerical values with 0
numerical_transformer = SimpleImputer(
    strategy='constant'
)


# 6. CATEGORICAL PREPROCESSING
# ------------------------------------------------------------

categorical_transformer = Pipeline(
    steps=[
        (
            'imputer',
            SimpleImputer(strategy='most_frequent')
        ),
        (
            'onehot',
            OneHotEncoder(handle_unknown='ignore')
        )
    ]
)


# 7. COMBINE PREPROCESSING
# ------------------------------------------------------------

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numerical_transformer, numerical_cols),
        ('cat', categorical_transformer, categorical_cols)
    ]
)


# 8. DEFINE MODEL
# ------------------------------------------------------------

model = RandomForestRegressor(
    n_estimators=100,
    random_state=0
)


# 9. CREATE PIPELINE
# ------------------------------------------------------------

my_pipeline = Pipeline(
    steps=[
        ('preprocessor', preprocessor),
        ('model', model)
    ]
)


# 10. FIT PIPELINE
# ------------------------------------------------------------

my_pipeline.fit(X_train, y_train)


# 11. GENERATE PREDICTIONS
# ------------------------------------------------------------

preds = my_pipeline.predict(X_valid)


# 12. EVALUATE MODEL
# ------------------------------------------------------------

score = mean_absolute_error(y_valid, preds)

print('MAE:', score)


# ============================================================
# INTERMEDIATE MACHINE LEARNING: CROSS-VALIDATION
# ============================================================


# 1. IMPORT LIBRARIES
# ------------------------------------------------------------

import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.model_selection import cross_val_score


# 2. LOAD DATA
# ------------------------------------------------------------

data = pd.read_csv(
    '/content/data/data/melb_data.csv'
)


# 3. SELECT FEATURES AND TARGET
# ------------------------------------------------------------

cols_to_use = [
    'Rooms',
    'Distance',
    'Landsize',
    'BuildingArea',
    'YearBuilt'
]

# Explanatory variables
X = data[cols_to_use]

# Target variable
y = data['Price']


# 4. DEFINE PREPROCESSING AND MODEL PIPELINE
# ------------------------------------------------------------

my_pipeline = Pipeline(
    steps=[
        (
            'preprocessor',
            SimpleImputer()
        ),
        (
            'model',
            RandomForestRegressor(
                n_estimators=50,
                random_state=0
            )
        )
    ]
)


# 5. PERFORM CROSS-VALIDATION
# ------------------------------------------------------------

scores = -1 * cross_val_score(
    my_pipeline,
    X,
    y,
    cv=5,
    scoring='neg_mean_absolute_error'
)


# 6. DISPLAY INDIVIDUAL MAE SCORES
# ------------------------------------------------------------

print("MAE scores:")
print(scores)


# 7. CALCULATE AVERAGE MAE
# ------------------------------------------------------------

average_mae = scores.mean()

print("\nAverage MAE score:")
print(average_mae)


# 8. ADDITIONAL PERFORMANCE STATISTICS
# ------------------------------------------------------------

print("\nMinimum MAE:")
print(scores.min())

print("\nMaximum MAE:")
print(scores.max())

print("\nStandard deviation:")
print(scores.std())


# ============================================================
# INTERMEDIATE MACHINE LEARNING: XGBOOST
# ============================================================

# 1. IMPORT LIBRARIES
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

from xgboost import XGBRegressor


# ============================================================
# 2. LOAD AND PREPARE DATA
# ============================================================

# Read dataset
data = pd.read_csv(
    '/content/data/data/melb_data.csv'
)

# Select predictors
cols_to_use = [
    'Rooms',
    'Distance',
    'Landsize',
    'BuildingArea',
    'YearBuilt'
]

X = data[cols_to_use]

# Select target
y = data.Price

# Split into training and validation sets
X_train, X_valid, y_train, y_valid = train_test_split(
    X,
    y,
    random_state=0
)


# ============================================================
# 3. INITIALISE XGBOOST MODEL
# ============================================================

my_model = XGBRegressor(
    n_estimators=1000,
    learning_rate=0.05,
    early_stopping_rounds=5,
    n_jobs=4,
    random_state=0
)


# ============================================================
# 4. TRAIN MODEL
# ============================================================

my_model.fit(
    X_train,
    y_train,
    eval_set=[(X_valid, y_valid)],
    verbose=False
)


# ============================================================
# 5. GENERATE PREDICTIONS
# ============================================================

predictions = my_model.predict(X_valid)


# ============================================================
# 6. EVALUATE MODEL
# ============================================================

mae = mean_absolute_error(y_valid, predictions)

print("Mean Absolute Error:", mae)


# ============================================================
# 7. INSPECT OPTIMAL NUMBER OF TREES
# ============================================================

# Best boosting iteration selected through early stopping
print("Best iteration:", my_model.best_iteration)

# Number of boosting rounds used for the best iteration
print("Best number of trees:", my_model.best_iteration + 1)


# ============================================================
# INTERMEDIATE MACHINE LEARNING: DATA LEAKAGE
# ============================================================

# 1. IMPORT LIBRARIES
import pandas as pd

from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score


# ============================================================
# 2. LOAD DATA
# ============================================================

data = pd.read_csv(
    '/content/data/data/AER_credit_card_data.csv',
    true_values=['yes'],
    false_values=['no']
)


# ============================================================
# 3. SELECT TARGET AND PREDICTORS
# ============================================================

# Target variable
y = data.card

# Predictors
X = data.drop(['card'], axis=1)

# Dataset dimensions
print("Number of rows:", X.shape[0])

# First observations
print(X.head())


# ============================================================
# 4. INITIALISE RANDOM FOREST PIPELINE
# ============================================================

my_pipeline = make_pipeline(
    RandomForestClassifier(
        n_estimators=100,
        random_state=0
    )
)


# ============================================================
# 5. INITIAL MODEL EVALUATION
# ============================================================

cv_scores = cross_val_score(
    my_pipeline,
    X,
    y,
    cv=5,
    scoring='accuracy'
)

print(
    "Initial cross-validation accuracy:",
    cv_scores.mean()
)


# ============================================================
# 6. INVESTIGATE POTENTIAL TARGET LEAKAGE
# ============================================================

# Separate expenditure by target class
expenditures_cardholders = X.expenditure[y]

expenditures_noncardholders = X.expenditure[~y]

# Percentage of rejected applicants with zero expenditure
print(
    'Rejected applicants with zero expenditure: %.2f'
    % (expenditures_noncardholders == 0).mean()
)

# Percentage of accepted applicants with zero expenditure
print(
    'Accepted applicants with zero expenditure: %.2f'
    % (expenditures_cardholders == 0).mean()
)


# ============================================================
# 7. REMOVE POTENTIALLY LEAKY PREDICTORS
# ============================================================

potential_leaks = [
    'expenditure',
    'share',
    'active',
    'majorcards'
]

X2 = X.drop(
    potential_leaks,
    axis=1
)


# ============================================================
# 8. RE-EVALUATE MODEL
# ============================================================

cv_scores = cross_val_score(
    my_pipeline,
    X2,
    y,
    cv=5,
    scoring='accuracy'
)

print(
    "Cross-validation accuracy after removing potential leaks:",
    cv_scores.mean()
)


# ============================================================
# 9. COMPARE RESULTS
# ============================================================

print("\nMODEL COMPARISON")

print(
    "Initial accuracy:",
    100 * cross_val_score(
        my_pipeline,
        X,
        y,
        cv=5,
        scoring='accuracy'
    ).mean()
)

print(
    "Accuracy without potential leaks:",
    100 * cv_scores.mean()
)

# ============================================================
# TIME SERIES: LINEAR REGRESSION WITH TIME SERIES
# ============================================================

# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path
from warnings import simplefilter

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression

simplefilter("ignore")


# 2. MATPLOTLIB SETTINGS
# ============================================================

plt.style.use("seaborn-v0_8-whitegrid")

plt.rc(
    "figure",
    autolayout=True,
    figsize=(11, 4)
)

plt.rc(
    "axes",
    labelweight="bold",
    labelsize="large",
    titleweight="bold",
    titlesize=14,
    titlepad=10
)

plot_params = dict(
    color="0.75",
    style=".-",
    markeredgecolor="0.25",
    markerfacecolor="0.25",
    legend=False
)


# ============================================================
# PART 1: HARDCOVER BOOK SALES
# ============================================================

# 3. LOAD DATA
# ============================================================

df = pd.read_csv(
    "/content/data/data/book_sales.csv",
    index_col="Date",
    parse_dates=["Date"]
)

# Remove Paperback column
df = df.drop(columns=["Paperback"])

print(df.head())


# 4. CREATE TIME-STEP FEATURE
# ============================================================

df["Time"] = np.arange(len(df.index))


# 5. PLOT TIME SERIES WITH TREND
# ============================================================

fig, ax = plt.subplots()

ax.plot(
    "Time",
    "Hardcover",
    data=df,
    color="0.75"
)

sns.regplot(
    x="Time",
    y="Hardcover",
    data=df,
    ci=None,
    scatter_kws=dict(color="0.25")
)

ax.set_title("Time Plot of Hardcover Sales")

plt.show()


# 6. CREATE LAG FEATURE
# ============================================================

df["Lag_1"] = df["Hardcover"].shift(1)

# Plot lag relationship
fig, ax = plt.subplots()

sns.regplot(
    x="Lag_1",
    y="Hardcover",
    data=df,
    ci=None,
    scatter_kws=dict(color="0.25")
)

ax.set_aspect("equal")
ax.set_title("Lag Plot of Hardcover Sales")

plt.show()


# ============================================================
# PART 2: TUNNEL TRAFFIC
# ============================================================

# 7. LOAD AND PREPARE DATA
# ============================================================

data_dir = Path("/content/data/data")

tunnel = pd.read_csv(
    data_dir / "tunnel.csv",
    parse_dates=["Day"]
)

# Set date as index
tunnel = tunnel.set_index("Day")

# Convert DatetimeIndex to PeriodIndex
tunnel = tunnel.to_period()

# Copy dataset
df = tunnel.copy()

print(df.head())


# 8. CREATE TIME-STEP FEATURE
# ============================================================

df["Time"] = np.arange(len(df.index))


# 9. LINEAR REGRESSION USING TIME
# ============================================================

# Features and target
X = df.loc[:, ["Time"]]
y = df.loc[:, "NumVehicles"]

# Train model
model = LinearRegression()
model.fit(X, y)

# Generate predictions
y_pred = pd.Series(
    model.predict(X),
    index=X.index
)

print("Time-step coefficient:", model.coef_[0])
print("Time-step intercept:", model.intercept_)


# 10. PLOT TIME SERIES AND TREND
# ============================================================

ax = y.plot(**plot_params)

y_pred.plot(
    ax=ax,
    linewidth=3
)

ax.set_title("Time Plot of Tunnel Traffic")

plt.show()


# 11. CREATE LAG FEATURE
# ============================================================

df["Lag_1"] = df["NumVehicles"].shift(1)


# 12. PREPARE FEATURES AND TARGET
# ============================================================

X = df.loc[:, ["Lag_1"]]

# Remove missing lag values
X.dropna(inplace=True)

# Target
y = df.loc[:, "NumVehicles"]

# Align target and features
y, X = y.align(X, join="inner")


# 13. LINEAR REGRESSION USING LAG
# ============================================================

model = LinearRegression()

model.fit(X, y)

# Generate predictions
y_pred = pd.Series(
    model.predict(X),
    index=X.index
)

print("Lag coefficient:", model.coef_[0])
print("Lag intercept:", model.intercept_)


# 14. PLOT LAG RELATIONSHIP
# ============================================================

fig, ax = plt.subplots()

ax.plot(
    X["Lag_1"],
    y,
    ".",
    color="0.25"
)

ax.plot(
    X["Lag_1"],
    y_pred
)

ax.set_aspect("equal")
ax.set_ylabel("NumVehicles")
ax.set_xlabel("Lag_1")
ax.set_title("Lag Plot of Tunnel Traffic")

plt.show()


# 15. PLOT PREDICTIONS OVER TIME
# ============================================================

ax = y.plot(**plot_params)

y_pred.plot(ax=ax)

ax.set_title("Tunnel Traffic: Actual vs Lag Predictions")

plt.show()

# ============================================================
# TIME SERIES: TREND
# ============================================================


# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path
from warnings import simplefilter

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression
from statsmodels.tsa.deterministic import DeterministicProcess

simplefilter("ignore")


# 2. MATPLOTLIB SETTINGS
# ============================================================

plt.style.use("seaborn-v0_8-whitegrid")

plt.rc(
    "figure",
    autolayout=True,
    figsize=(11, 5)
)

plt.rc(
    "axes",
    labelweight="bold",
    labelsize="large",
    titleweight="bold",
    titlesize=14,
    titlepad=10
)

plot_params = dict(
    color="0.75",
    style=".-",
    markeredgecolor="0.25",
    markerfacecolor="0.25",
    legend=False
)


# 3. LOAD TUNNEL TRAFFIC DATA
# ============================================================

data_dir = Path("/content/data/data")

tunnel = pd.read_csv(
    data_dir / "tunnel.csv",
    parse_dates=["Day"]
)

# Set date as index
tunnel = tunnel.set_index("Day")

# Convert DatetimeIndex to PeriodIndex
tunnel = tunnel.to_period()

print(tunnel.head())


# 4. MOVING AVERAGE
# ============================================================

moving_average = tunnel.rolling(
    window=365,
    center=True,
    min_periods=183
).mean()

# Plot original series
ax = tunnel.plot(
    style=".",
    color="0.5"
)

# Plot moving average
moving_average.plot(
    ax=ax,
    linewidth=3,
    title="Tunnel Traffic - 365-Day Moving Average",
    legend=False
)

plt.show()


# 5. CREATE DETERMINISTIC FEATURES
# ============================================================

dp = DeterministicProcess(
    index=tunnel.index,
    constant=True,
    order=1,
    drop=True
)

# Generate in-sample features
X = dp.in_sample()

print(X.head())


# 6. FIT LINEAR TREND MODEL
# ============================================================

# Target variable
y = tunnel["NumVehicles"]

# Create model
model = LinearRegression(fit_intercept=False)

# Train model
model.fit(X, y)

# Generate fitted values
y_pred = pd.Series(
    model.predict(X),
    index=X.index
)

print("Linear trend coefficients:")
print(model.coef_)


# 7. PLOT LINEAR TREND
# ============================================================

ax = tunnel.plot(
    style=".",
    color="0.5",
    title="Tunnel Traffic - Linear Trend"
)

y_pred.plot(
    ax=ax,
    linewidth=3,
    label="Trend"
)

plt.show()


# 8. GENERATE 30-DAY FORECAST
# ============================================================

# Generate future features
X_fore = dp.out_of_sample(steps=30)

# Predict future values
y_fore = pd.Series(
    model.predict(X_fore),
    index=X_fore.index
)

print("30-day forecast:")
print(y_fore.head())


# 9. PLOT TREND FORECAST
# ============================================================

ax = tunnel["2005-05":].plot(
    title="Tunnel Traffic - Linear Trend Forecast",
    **plot_params
)

# Historical fitted trend
y_pred["2005-05":].plot(
    ax=ax,
    linewidth=3,
    label="Trend"
)

# Future trend forecast
y_fore.plot(
    ax=ax,
    linewidth=3,
    label="Trend Forecast",
    color="C3"
)

ax.legend()

plt.show()


# ============================================================
# 10. OPTIONAL: QUADRATIC TREND
# ============================================================

# Create quadratic time features
dp_quad = DeterministicProcess(
    index=tunnel.index,
    constant=True,
    order=2,
    drop=True
)

X_quad = dp_quad.in_sample()

# Fit quadratic trend model
model_quad = LinearRegression(fit_intercept=False)

model_quad.fit(X_quad, y)

# Generate fitted values
y_pred_quad = pd.Series(
    model_quad.predict(X_quad),
    index=X_quad.index
)

# Plot linear and quadratic trends
ax = tunnel.plot(
    style=".",
    color="0.5",
    title="Tunnel Traffic - Linear vs Quadratic Trend"
)

y_pred.plot(
    ax=ax,
    linewidth=2,
    label="Linear Trend"
)

y_pred_quad.plot(
    ax=ax,
    linewidth=2,
    label="Quadratic Trend"
)

ax.legend()

plt.show()


# 11. OPTIONAL: QUADRATIC FORECAST
# ============================================================

X_fore_quad = dp_quad.out_of_sample(steps=30)

y_fore_quad = pd.Series(
    model_quad.predict(X_fore_quad),
    index=X_fore_quad.index
)

print("Quadratic trend forecast:")
print(y_fore_quad.head())

# ============================================================
# TIME SERIES: SEASONALITY
# ============================================================


# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path
from warnings import simplefilter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.linear_model import LinearRegression

from scipy.signal import periodogram

from statsmodels.tsa.deterministic import (
    CalendarFourier,
    DeterministicProcess
)

simplefilter("ignore")


# 2. MATPLOTLIB SETTINGS
# ============================================================

plt.style.use("seaborn-v0_8-whitegrid")

plt.rc(
    "figure",
    autolayout=True,
    figsize=(11, 5)
)

plt.rc(
    "axes",
    labelweight="bold",
    labelsize="large",
    titleweight="bold",
    titlesize=16,
    titlepad=10
)

plot_params = dict(
    color="0.75",
    style=".-",
    markeredgecolor="0.25",
    markerfacecolor="0.25",
    legend=False
)


# 3. LOAD TUNNEL TRAFFIC DATA
# ============================================================

data_dir = Path("/content/data/data")

tunnel = pd.read_csv(
    data_dir / "tunnel.csv",
    parse_dates=["Day"]
)

# Set date as index and convert to daily PeriodIndex
tunnel = tunnel.set_index("Day").to_period("D")

print(tunnel.head())


# ============================================================
# PART 1: SEASONAL PLOTS
# ============================================================

# 4. DEFINE SEASONAL PLOT FUNCTION
# ============================================================

def seasonal_plot(X, y, period, freq, ax=None):

    if ax is None:
        _, ax = plt.subplots()

    palette = sns.color_palette(
        "husl",
        n_colors=X[period].nunique()
    )

    ax = sns.lineplot(
        x=freq,
        y=y,
        hue=period,
        data=X,
        errorbar=None,
        ax=ax,
        palette=palette,
        legend=False
    )

    ax.set_title(f"Seasonal Plot ({period}/{freq})")

    for line, name in zip(
        ax.lines,
        X[period].unique()
    ):

        y_ = line.get_ydata()[-1]

        ax.annotate(
            name,
            xy=(1, y_),
            xytext=(6, 0),
            color=line.get_color(),
            xycoords=ax.get_yaxis_transform(),
            textcoords="offset points",
            size=14,
            va="center"
        )

    return ax


# 5. CREATE SEASONAL VARIABLES
# ============================================================

X = tunnel.copy()

# Weekly seasonality
X["day"] = X.index.dayofweek

# ISO week number
X["week"] = (
    X.index.to_timestamp()
    .isocalendar()
    .week.astype(int)
)

# Annual seasonality
X["dayofyear"] = X.index.dayofyear
X["year"] = X.index.year


# 6. PLOT WEEKLY AND ANNUAL SEASONALITY
# ============================================================

fig, (ax0, ax1) = plt.subplots(
    2,
    1,
    figsize=(11, 6)
)

seasonal_plot(
    X,
    y="NumVehicles",
    period="week",
    freq="day",
    ax=ax0
)

seasonal_plot(
    X,
    y="NumVehicles",
    period="year",
    freq="dayofyear",
    ax=ax1
)

plt.show()


# ============================================================
# PART 2: PERIODOGRAM
# ============================================================

# 7. DEFINE PERIODOGRAM FUNCTION
# ============================================================

def plot_periodogram(ts, detrend="linear", ax=None):

    # Sampling frequency: observations per year
    fs = 365

    frequencies, spectrum = periodogram(
        ts,
        fs=fs,
        detrend=detrend,
        window="boxcar",
        scaling="spectrum"
    )

    if ax is None:
        _, ax = plt.subplots()

    ax.step(
        frequencies,
        spectrum,
        color="purple"
    )

    ax.set_xscale("log")

    ax.set_xticks(
        [1, 2, 4, 6, 12, 26, 52, 104]
    )

    ax.set_xticklabels(
        [
            "Annual (1)",
            "Semiannual (2)",
            "Quarterly (4)",
            "Bimonthly (6)",
            "Monthly (12)",
            "Biweekly (26)",
            "Weekly (52)",
            "Semiweekly (104)"
        ],
        rotation=30
    )

    ax.ticklabel_format(
        axis="y",
        style="sci",
        scilimits=(0, 0)
    )

    ax.set_ylabel("Variance")
    ax.set_title("Periodogram")

    return ax


# 8. PLOT PERIODOGRAM
# ============================================================

plot_periodogram(
    tunnel["NumVehicles"]
)

plt.show()


# ============================================================
# PART 3: FOURIER FEATURES
# ============================================================

# 9. OPTIONAL: GENERATE FOURIER FEATURES MANUALLY
# ============================================================

def fourier_features(index, freq, order):

    time = np.arange(
        len(index),
        dtype=np.float32
    )

    k = 2 * np.pi * (1 / freq) * time

    features = {}

    for i in range(1, order + 1):

        features.update({
            f"sin_{freq}_{i}": np.sin(i * k),
            f"cos_{freq}_{i}": np.cos(i * k)
        })

    return pd.DataFrame(
        features,
        index=index
    )


# Example: four annual Fourier pairs
X_fourier = fourier_features(
    tunnel.index,
    freq=365.25,
    order=4
)


# ============================================================
# PART 4: SEASONAL FORECASTING MODEL
# ============================================================

# 10. CREATE ANNUAL FOURIER FEATURES
# ============================================================

fourier = CalendarFourier(
    freq="YE",
    order=10
)


# 11. CREATE COMPLETE FEATURE SET
# ============================================================

dp = DeterministicProcess(
    index=tunnel.index,
    constant=True,
    order=1,
    seasonal=True,
    additional_terms=[fourier],
    drop=True
)

# Historical features
X = dp.in_sample()

print(X.head())


# 12. FIT LINEAR REGRESSION
# ============================================================

# Target
y = tunnel["NumVehicles"]

# Create model
model = LinearRegression(
    fit_intercept=False
)

# Train model
model.fit(X, y)

# Historical predictions
y_pred = pd.Series(
    model.predict(X),
    index=y.index
)


# 13. GENERATE 90-DAY FORECAST
# ============================================================

# Generate future features
X_fore = dp.out_of_sample(
    steps=90
)

# Predict future values
y_fore = pd.Series(
    model.predict(X_fore),
    index=X_fore.index
)

print(y_fore.head())


# 14. PLOT SEASONAL FORECAST
# ============================================================

ax = y.plot(
    color="0.25",
    style=".",
    title="Tunnel Traffic - Seasonal Forecast"
)

y_pred.plot(
    ax=ax,
    label="Seasonal"
)

y_fore.plot(
    ax=ax,
    label="Seasonal Forecast",
    color="C3"
)

ax.legend()

plt.show()

# ============================================================
# TIME SERIES: TIME SERIES AS FEATURES
# ============================================================


# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from matplotlib.offsetbox import AnchoredText
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from statsmodels.graphics.tsaplots import plot_pacf


# 2. MATPLOTLIB SETTINGS
# ============================================================

plt.style.use("seaborn-v0_8-whitegrid")

plt.rc(
    "figure",
    autolayout=True,
    figsize=(11, 4),
)

plt.rc(
    "axes",
    labelweight="bold",
    labelsize="large",
    titleweight="bold",
    titlesize=16,
    titlepad=10,
)

plot_params = dict(
    color="0.75",
    style=".-",
    markeredgecolor="0.25",
    markerfacecolor="0.25",
)


# 3. LAG PLOT FUNCTION
# ============================================================

def lagplot(x, y=None, lag=1, standardize=False, ax=None, **kwargs):

    # Shift the original series to create a lag
    x_ = x.shift(lag)

    # Standardize the lagged series if requested
    if standardize:
        x_ = (x_ - x_.mean()) / x_.std()

    # Define the series plotted on the y-axis
    if y is not None:
        y_ = (y - y.mean()) / y.std() if standardize else y
    else:
        y_ = x

    # Calculate correlation between current and lagged values
    corr = y_.corr(x_)

    if ax is None:
        fig, ax = plt.subplots()

    scatter_kws = dict(
        alpha=0.75,
        s=3,
    )

    line_kws = dict(
        color="C3",
    )

    # Plot observations and a LOWESS trend line
    ax = sns.regplot(
        x=x_,
        y=y_,
        scatter_kws=scatter_kws,
        line_kws=line_kws,
        lowess=True,
        ax=ax,
        **kwargs,
    )

    # Display correlation in the upper-left corner
    at = AnchoredText(
        f"{corr:.2f}",
        prop=dict(size="large"),
        frameon=True,
        loc="upper left",
    )

    at.patch.set_boxstyle("square, pad=0.0")
    ax.add_artist(at)

    ax.set(
        title=f"Lag {lag}",
        xlabel=x_.name,
        ylabel=y_.name,
    )

    return ax


# 4. MULTIPLE LAG PLOTS FUNCTION
# ============================================================

def plot_lags(
    x,
    y=None,
    lags=6,
    nrows=1,
    lagplot_kwargs=None,
    **kwargs,
):

    import math

    if lagplot_kwargs is None:
        lagplot_kwargs = {}

    kwargs.setdefault("nrows", nrows)
    kwargs.setdefault("ncols", math.ceil(lags / nrows))

    kwargs.setdefault(
        "figsize",
        (kwargs["ncols"] * 2, nrows * 2 + 0.5),
    )

    fig, axs = plt.subplots(
        sharex=True,
        sharey=True,
        squeeze=False,
        **kwargs,
    )

    for ax, k in zip(
        fig.get_axes(),
        range(kwargs["nrows"] * kwargs["ncols"]),
    ):

        if k + 1 <= lags:

            ax = lagplot(
                x,
                y,
                lag=k + 1,
                ax=ax,
                **lagplot_kwargs,
            )

            ax.set_title(
                f"Lag {k + 1}",
                fontdict=dict(fontsize=14),
            )

            ax.set(
                xlabel="",
                ylabel="",
            )

        else:
            ax.axis("off")

    plt.setp(
        axs[-1, :],
        xlabel=x.name,
    )

    plt.setp(
        axs[:, 0],
        ylabel=y.name if y is not None else x.name,
    )

    fig.tight_layout(
        w_pad=0.1,
        h_pad=0.1,
    )

    return fig


# 5. FUNCTION TO CREATE LAG FEATURES
# ============================================================

def make_lags(ts, lags):

    return pd.concat(
        {
            f"y_lag_{i}": ts.shift(i)
            for i in range(1, lags + 1)
        },
        axis=1,
    )


# 6. OPTIONAL: US UNEMPLOYMENT EXAMPLE
# ============================================================

# Load Federal Reserve dataset
reserve = pd.read_csv(
    "/content/data/data/reserve.csv",
    parse_dates={
        "Date": ["Year", "Month", "Day"]
    },
    index_col="Date",
)

# Extract unemployment rate
y_unemployment = (
    reserve["Unemployment Rate"]
    .dropna()
    .to_period("M")
)

# Create first and second lags
df_unemployment = pd.DataFrame({
    "y": y_unemployment,
    "y_lag_1": y_unemployment.shift(1),
    "y_lag_2": y_unemployment.shift(2),
})

print(df_unemployment.head())

# Lag plot: current unemployment against previous month
lagplot(
    y_unemployment,
    lag=1,
)

plt.show()

# Calculate autocorrelations for lags 1 to 12
autocorrelations = {
    f"Lag {lag}": y_unemployment.corr(
        y_unemployment.shift(lag)
    )
    for lag in range(1, 13)
}

print(autocorrelations)

# Partial autocorrelation plot
plot_pacf(
    y_unemployment,
    lags=12,
    method="ywm",
)

plt.show()


# 7. LOAD FLU TRENDS DATASET
# ============================================================

data_dir = Path("/content/data/data")

flu_trends = pd.read_csv(
    data_dir / "flu-trends.csv"
)

# Convert Week into a weekly PeriodIndex
flu_trends.set_index(
    pd.PeriodIndex(
        flu_trends["Week"],
        freq="W",
    ),
    inplace=True,
)

# Remove original Week column
flu_trends.drop(
    "Week",
    axis=1,
    inplace=True,
)

# Define target series
y = flu_trends["FluVisits"].copy()


# 8. VISUALIZE FLU VISITS
# ============================================================

ax = y.plot(
    title="Flu Trends",
    **plot_params,
)

ax.set(
    ylabel="Office Visits",
)

plt.show()


# 9. EXPLORE LAG RELATIONSHIPS
# ============================================================

# Plot lags 1 to 12
plot_lags(
    y,
    lags=12,
    nrows=2,
)

plt.show()

# Plot partial autocorrelations
plot_pacf(
    y,
    lags=12,
    method="ywm",
)

plt.show()


# 10. FORECAST USING TARGET LAGS ONLY
# ============================================================

# Create four lag features
X = make_lags(
    y,
    lags=4,
)

# Replace missing values created by shifting
X = X.fillna(0.0)

# Split chronologically: last 60 observations for testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=60,
    shuffle=False,
)

# Train linear regression model
model = LinearRegression()

model.fit(
    X_train,
    y_train,
)

# Predictions on training data
y_pred = pd.Series(
    model.predict(X_train),
    index=y_train.index,
)

# Forecasts on test data
y_fore = pd.Series(
    model.predict(X_test),
    index=y_test.index,
)

# Plot training data, test data, predictions and forecasts
ax = y_train.plot(**plot_params)

y_test.plot(
    ax=ax,
    **plot_params,
)

y_pred.plot(
    ax=ax,
    label="Training predictions",
)

y_fore.plot(
    ax=ax,
    color="C3",
    label="Forecast",
)

plt.legend()
plt.show()

# Compare actual and forecast values
ax = y_test.plot(
    **plot_params,
    label="Actual",
)

y_fore.plot(
    ax=ax,
    color="C3",
    label="Forecast",
)

plt.legend()
plt.show()


# 11. ADD GOOGLE SEARCH TERMS
# ============================================================

# Select flu-related search terms
search_terms = [
    "FluContagious",
    "FluCough",
    "FluFever",
    "InfluenzaA",
    "TreatFlu",
    "IHaveTheFlu",
    "OverTheCounterFlu",
    "HowLongFlu",
]

# Compare FluCough searches with flu visits
ax = flu_trends.plot(
    y=["FluCough", "FluVisits"],
    secondary_y="FluCough",
    title="FluCough Searches and Flu Visits",
)

plt.show()


# 12. CREATE LAGS FOR SEARCH TERMS
# ============================================================

# Create three lags for each search term
X0 = make_lags(
    flu_trends[search_terms],
    lags=3,
)

# Flatten MultiIndex column names
X0.columns = [
    " ".join(col).strip()
    for col in X0.columns.values
]

# Create four lags for target series
X1 = make_lags(
    flu_trends["FluVisits"],
    lags=4,
)

# Combine search-term lags and target lags
X = pd.concat(
    [X0, X1],
    axis=1,
).fillna(0.0)


# 13. FORECAST USING SEARCH TERMS AND TARGET LAGS
# ============================================================

# Chronological train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=60,
    shuffle=False,
)

# Train model
model = LinearRegression()

model.fit(
    X_train,
    y_train,
)

# Predictions on training data
y_pred = pd.Series(
    model.predict(X_train),
    index=y_train.index,
)

# Forecasts on test data
y_fore = pd.Series(
    model.predict(X_test),
    index=y_test.index,
)

# Plot actual and forecast values
ax = y_test.plot(
    **plot_params,
    label="Actual",
)

y_fore.plot(
    ax=ax,
    color="C3",
    label="Forecast",
)

plt.legend()
plt.show()

# ============================================================
# TIME SERIES: HYBRID MODELS
# ============================================================

# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path
from warnings import simplefilter

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from statsmodels.tsa.deterministic import DeterministicProcess
from xgboost import XGBRegressor


# 2. CONFIGURE PLOTS
# ============================================================

simplefilter("ignore")

plt.style.use("seaborn-v0_8-whitegrid")

plt.rc(
    "figure",
    autolayout=True,
    figsize=(11, 4),
    titlesize=18,
    titleweight="bold",
)

plt.rc(
    "axes",
    labelweight="bold",
    labelsize="large",
    titleweight="bold",
    titlesize=16,
    titlepad=10,
)


# 3. LOAD DATA
# ============================================================

data_dir = Path("/content/data/data")

industries = [
    "BuildingMaterials",
    "FoodAndBeverage",
]

retail = pd.read_csv(
    data_dir / "us-retail-sales.csv",
    usecols=["Month"] + industries,
    parse_dates=["Month"],
    index_col="Month",
).to_period("D").reindex(columns=industries)

# Create hierarchical columns
retail = pd.concat(
    {"Sales": retail},
    names=[None, "Industries"],
    axis=1,
)

# Original target
y = retail.copy()


# 4. CREATE QUADRATIC TREND FEATURES
# ============================================================

dp = DeterministicProcess(
    index=y.index,
    constant=True,
    order=2,
    drop=True,
)

X = dp.in_sample()


# 5. CHRONOLOGICAL TRAIN / TEST SPLIT
# ============================================================

idx_train, idx_test = train_test_split(
    y.index,
    test_size=12 * 4,
    shuffle=False,
)

X_train, X_test = X.loc[idx_train], X.loc[idx_test]

y_train, y_test = y.loc[idx_train], y.loc[idx_test]


# 6. TRAIN LINEAR REGRESSION
# ============================================================

model = LinearRegression(fit_intercept=False)

model.fit(X_train, y_train)

# Trend predictions
y_fit = pd.DataFrame(
    model.predict(X_train),
    index=y_train.index,
    columns=y_train.columns,
)

y_pred = pd.DataFrame(
    model.predict(X_test),
    index=y_test.index,
    columns=y_test.columns,
)


# 7. CONVERT DATA FROM WIDE TO LONG FORMAT
# ============================================================

X = retail.stack()

# Extract target
y = X.pop("Sales")

# Convert industry index into feature
X = X.reset_index("Industries")

# Encode categorical variables
for colname in X.select_dtypes(["object", "category"]):
    X[colname], _ = X[colname].factorize()

# Extract month for seasonality
X["Month"] = X.index.month


# 8. CREATE LONG-FORMAT TRAIN / TEST SPLITS
# ============================================================

X_train, X_test = X.loc[idx_train], X.loc[idx_test]

y_train, y_test = y.loc[idx_train], y.loc[idx_test]


# 9. CONVERT TREND PREDICTIONS TO LONG FORMAT
# ============================================================

y_fit = y_fit.stack().squeeze()

y_pred = y_pred.stack().squeeze()


# 10. CALCULATE RESIDUALS
# ============================================================

y_resid = y_train - y_fit


# 11. TRAIN XGBOOST ON RESIDUALS
# ============================================================

xgb = XGBRegressor()

xgb.fit(X_train, y_resid)


# 12. COMBINE TREND AND RESIDUAL PREDICTIONS
# ============================================================

# Training predictions
y_fit_boosted = xgb.predict(X_train) + y_fit

# Test predictions
y_pred_boosted = xgb.predict(X_test) + y_pred


# 13. PLOT HYBRID PREDICTIONS
# ============================================================

# Actual training observations
axs = y_train.unstack("Industries").plot(
    color="0.25",
    figsize=(11, 5),
    subplots=True,
    sharex=True,
    title=["BuildingMaterials", "FoodAndBeverage"],
)

# Actual test observations
axs = y_test.unstack("Industries").plot(
    color="0.25",
    subplots=True,
    sharex=True,
    ax=axs,
)

# Hybrid training predictions
axs = y_fit_boosted.unstack("Industries").plot(
    color="C0",
    subplots=True,
    sharex=True,
    ax=axs,
)

# Hybrid test predictions
axs = y_pred_boosted.unstack("Industries").plot(
    color="C3",
    subplots=True,
    sharex=True,
    ax=axs,
)

for ax in axs:
    ax.legend([])

plt.show()

# ============================================================
# TIME SERIES: FORECASTING WITH MACHINE LEARNING
# ============================================================


# 1. IMPORT LIBRARIES
# ============================================================

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputRegressor

from xgboost import XGBRegressor


# 2. MATPLOTLIB SETTINGS
# ============================================================

plt.style.use("seaborn-v0_8-whitegrid")

plt.rc(
    "figure",
    autolayout=True,
    figsize=(11, 4),
)

plt.rc(
    "axes",
    labelweight="bold",
    labelsize="large",
    titleweight="bold",
    titlesize=16,
    titlepad=10,
)

plot_params = dict(
    color="0.75",
    style=".-",
    markeredgecolor="0.25",
    markerfacecolor="0.25",
)


# 3. FUNCTION TO CREATE LAG FEATURES
# ============================================================

def make_lags(ts, lags, lead_time=1):

    return pd.concat(
        {
            f"y_lag_{i}": ts.shift(i)
            for i in range(lead_time, lags + lead_time)
        },
        axis=1,
    )


# 4. FUNCTION TO CREATE MULTISTEP TARGETS
# ============================================================

def make_multistep_target(ts, steps):

    return pd.concat(
        {
            f"y_step_{i + 1}": ts.shift(-i)
            for i in range(steps)
        },
        axis=1,
    )


# 5. FUNCTION TO PLOT MULTISTEP FORECASTS
# ============================================================

def plot_multistep(
    y,
    every=1,
    ax=None,
    palette_kwargs=None,
):

    palette_kwargs_ = dict(
        palette="husl",
        n_colors=16,
        desat=None,
    )

    if palette_kwargs is not None:
        palette_kwargs_.update(palette_kwargs)

    palette = sns.color_palette(**palette_kwargs_)

    if ax is None:
        fig, ax = plt.subplots()

    ax.set_prop_cycle(
        plt.cycler("color", palette)
    )

    for date, preds in y[::every].iterrows():

        # Assign dates to the forecast horizon
        preds.index = pd.period_range(
            start=date,
            periods=len(preds),
        )

        preds.plot(ax=ax)

    return ax


# 6. FUNCTION TO CALCULATE RMSE
# ============================================================

def calculate_rmse(actual, predicted):

    return np.sqrt(
        mean_squared_error(actual, predicted)
    )


# 7. LOAD FLU TRENDS DATA
# ============================================================

data_dir = Path("/content/data/data")

flu_trends = pd.read_csv(
    data_dir / "flu-trends.csv"
)

# Convert Week into a weekly PeriodIndex
flu_trends.set_index(
    pd.PeriodIndex(
        flu_trends["Week"],
        freq="W",
    ),
    inplace=True,
)

# Remove original Week column
flu_trends.drop(
    "Week",
    axis=1,
    inplace=True,
)


# 8. PREPARE THE FORECASTING DATASET
# ============================================================

# Target time series
y = flu_trends["FluVisits"].copy()

# Create four lag features
X = make_lags(
    y,
    lags=4,
    lead_time=1,
).fillna(0.0)

# Create eight forecast steps
y = make_multistep_target(
    y,
    steps=8,
).dropna()

# Align features and targets
y, X = y.align(
    X,
    join="inner",
    axis=0,
)


# 9. TRAIN/TEST SPLIT
# ============================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    shuffle=False,
)


# ============================================================
# STRATEGY 1: MULTIOUTPUT LINEAR REGRESSION
# ============================================================


# 10. TRAIN LINEAR REGRESSION
# ============================================================

model = LinearRegression()

model.fit(
    X_train,
    y_train,
)


# 11. GENERATE MULTISTEP PREDICTIONS
# ============================================================

y_fit = pd.DataFrame(
    model.predict(X_train),
    index=X_train.index,
    columns=y.columns,
)

y_pred = pd.DataFrame(
    model.predict(X_test),
    index=X_test.index,
    columns=y.columns,
)


# 12. EVALUATE LINEAR REGRESSION
# ============================================================

train_rmse = calculate_rmse(
    y_train,
    y_fit,
)

test_rmse = calculate_rmse(
    y_test,
    y_pred,
)

print("MULTIOUTPUT LINEAR REGRESSION")

print(f"Train RMSE: {train_rmse:.2f}")
print(f"Test RMSE: {test_rmse:.2f}")


# 13. PLOT LINEAR REGRESSION FORECASTS
# ============================================================

palette = dict(
    palette="husl",
    n_colors=64,
)

fig, (ax1, ax2) = plt.subplots(
    2,
    1,
    figsize=(11, 6),
)

# Training forecasts
flu_trends["FluVisits"][y_fit.index].plot(
    **plot_params,
    ax=ax1,
)

plot_multistep(
    y_fit,
    ax=ax1,
    palette_kwargs=palette,
)

ax1.legend([
    "FluVisits (train)",
    "Forecast",
])

# Test forecasts
flu_trends["FluVisits"][y_pred.index].plot(
    **plot_params,
    ax=ax2,
)

plot_multistep(
    y_pred,
    ax=ax2,
    palette_kwargs=palette,
)

ax2.legend([
    "FluVisits (test)",
    "Forecast",
])

plt.show()


# ============================================================
# STRATEGY 2: DIRECT XGBOOST
# ============================================================


# 14. CREATE MULTIOUTPUT XGBOOST MODEL
# ============================================================

model = MultiOutputRegressor(
    XGBRegressor()
)


# 15. TRAIN XGBOOST
# ============================================================

model.fit(
    X_train,
    y_train,
)


# 16. GENERATE MULTISTEP PREDICTIONS
# ============================================================

y_fit = pd.DataFrame(
    model.predict(X_train),
    index=X_train.index,
    columns=y.columns,
)

y_pred = pd.DataFrame(
    model.predict(X_test),
    index=X_test.index,
    columns=y.columns,
)


# 17. EVALUATE XGBOOST
# ============================================================

train_rmse = calculate_rmse(
    y_train,
    y_fit,
)

test_rmse = calculate_rmse(
    y_test,
    y_pred,
)

print("\nDIRECT XGBOOST")

print(f"Train RMSE: {train_rmse:.2f}")
print(f"Test RMSE: {test_rmse:.2f}")


# 18. PLOT XGBOOST FORECASTS
# ============================================================

fig, (ax1, ax2) = plt.subplots(
    2,
    1,
    figsize=(11, 6),
)

# Training forecasts
flu_trends["FluVisits"][y_fit.index].plot(
    **plot_params,
    ax=ax1,
)

plot_multistep(
    y_fit,
    ax=ax1,
    palette_kwargs=palette,
)

ax1.legend([
    "FluVisits (train)",
    "Forecast",
])

# Test forecasts
flu_trends["FluVisits"][y_pred.index].plot(
    **plot_params,
    ax=ax2,
)

plot_multistep(
    y_pred,
    ax=ax2,
    palette_kwargs=palette,
)

ax2.legend([
    "FluVisits (test)",
    "Forecast",
])

plt.show()
