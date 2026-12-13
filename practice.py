# ==========================================
# 1. IMPORT LIBRARIES
# ==========================================

import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor

from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ==========================================
# 2. LOAD DATASET
# ==========================================

data = pd.read_csv("data/ds_salaries.csv")

print("DATASET SHAPE:", data.shape)

print(data.head())

print(data.info())


# ==========================================
# 3. REMOVE UNNECESSARY COLUMNS
# ==========================================

data = data.drop("Unnamed: 0", axis=1)


# ==========================================
# 4. SELECT FEATURES AND TARGET
# ==========================================

X = data.drop(
    ["salary_in_usd", "salary", "salary_currency"],
    axis=1
)

y = data["salary_in_usd"]

print("\nFEATURES SHAPE:", X.shape)

print("\nTARGET SHAPE:", y.shape)


# ==========================================
# 5. TRAIN TEST SPLIT
# ==========================================

x_train, x_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTRAIN DATA:", x_train.shape)

print("TEST DATA:", x_test.shape)


# ==========================================
# 6. IDENTIFY NUMERICAL AND CATEGORICAL FEATURES
# ==========================================

numerical_features = x_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = x_train.select_dtypes(
    include=["object", "str", "category"]
).columns.tolist()

print("\nNUMERICAL FEATURES:", numerical_features)

print("\nCATEGORICAL FEATURES:", categorical_features)


# ==========================================
# 7. PREPROCESSING
# ==========================================

preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numerical_features),

        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)


# ==========================================
# 8. RANDOM FOREST MODEL
# ==========================================

rf_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),

        ("regressor", RandomForestRegressor(
            n_estimators=200,
            random_state=42
        ))
    ]
)

rf_model.fit(x_train, y_train)

rf_predict = rf_model.predict(x_test)


# ==========================================
# 9. GRADIENT BOOSTING MODEL
# ==========================================

gb_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),

        ("regressor", GradientBoostingRegressor(
            n_estimators=500,
            learning_rate=0.05,
            random_state=42
        ))
    ]
)

gb_model.fit(x_train, y_train)

gb_predict = gb_model.predict(x_test)


# ==========================================
# 10. RANDOM FOREST WITH LOG TRANSFORMATION
# ==========================================

log_rf_model = Pipeline(
    steps=[
        ("preprocessor", preprocessor),

        ("regressor", TransformedTargetRegressor(
            regressor=RandomForestRegressor(
                n_estimators=200,
                random_state=42
            ),

            func=np.log1p,

            inverse_func=np.expm1
        ))
    ]
)

log_rf_model.fit(x_train, y_train)

log_rf_predict = log_rf_model.predict(x_test)


# ==========================================
# 11. MODEL EVALUATION
# ==========================================

def evaluate_model(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(mean_squared_error(actual, predicted))

    r2 = r2_score(actual, predicted)

    print(f"\n{name} EVALUATION")

    print("MAE:", mae)

    print("RMSE:", rmse)

    print("R2 SCORE:", r2)

    return mae, rmse, r2


rf_results = evaluate_model(
    "RANDOM FOREST",
    y_test,
    rf_predict
)

gb_results = evaluate_model(
    "GRADIENT BOOSTING",
    y_test,
    gb_predict
)

log_rf_results = evaluate_model(
    "RANDOM FOREST WITH LOG TRANSFORMATION",
    y_test,
    log_rf_predict
)


# ==========================================
# 12. COMPARE ALL MODELS
# ==========================================

results = pd.DataFrame({

    "Model": [
        "Random Forest",
        "Gradient Boosting",
        "Random Forest with Log Transformation"
    ],

    "MAE": [
        rf_results[0],
        gb_results[0],
        log_rf_results[0]
    ],

    "RMSE": [
        rf_results[1],
        gb_results[1],
        log_rf_results[1]
    ],

    "R2 Score": [
        rf_results[2],
        gb_results[2],
        log_rf_results[2]
    ]

})

print("\nMODEL COMPARISON")

print(results)


# ==========================================
# 13. SELECT BEST MODEL
# ==========================================

models = {
    "Random Forest": rf_model,
    "Gradient Boosting": gb_model,
    "Random Forest with Log Transformation": log_rf_model
}

mae_scores = {
    "Random Forest": rf_results[0],
    "Gradient Boosting": gb_results[0],
    "Random Forest with Log Transformation": log_rf_results[0]
}

best_model_name = min(mae_scores, key=mae_scores.get)

best_model = models[best_model_name]

print("\nBEST MODEL:", best_model_name)


# ==========================================
# 14. FEATURE IMPORTANCE
# ==========================================

if best_model_name == "Random Forest with Log Transformation":

    trained_regressor = best_model.named_steps["regressor"].regressor_

else:

    trained_regressor = best_model.named_steps["regressor"]


feature_names = best_model.named_steps[
    "preprocessor"
].get_feature_names_out()

importance = trained_regressor.feature_importances_

feature_importance = pd.DataFrame({

    "Feature": feature_names,

    "Importance": importance

})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTOP 15 IMPORTANT FEATURES")

print(feature_importance.head(15))


# ==========================================
# 15. SAVE BEST MODEL
# ==========================================

joblib.dump(best_model, "best_salary_model.pkl")

print("\nBEST MODEL SAVED SUCCESSFULLY")


# ==========================================
# 16. PREDICT SALARY FOR A NEW EMPLOYEE
# ==========================================

new_employee = pd.DataFrame({

    "work_year": [2023],

    "experience_level": ["SE"],

    "employment_type": ["FT"],

    "job_title": ["Data Scientist"],

    "employee_residence": ["US"],

    "remote_ratio": [100],

    "company_location": ["US"],

    "company_size": ["L"]

})

new_salary = best_model.predict(new_employee)

print("\nNEW EMPLOYEE DETAILS")

print(new_employee)

print("\nPREDICTED SALARY IN USD:", new_salary[0])