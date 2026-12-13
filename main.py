import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.compose import ColumnTransformer

from sklearn.pipeline import Pipeline
from sklearn.compose import TransformedTargetRegressor
# from sklearn.ensemb
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import GradientBoostingRegressor

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

data = pd.read_csv("data/ds_salaries.csv")

print("data  shape :",data.shape)

print(data.head())

data.info()

data = data.drop("Unnamed: 0",axis=1)

print(data["salary_in_usd"].describe())

x = data.drop(["salary_in_usd","salary","salary_currency"],axis=1)
y = data["salary_in_usd"]

print("\n FEATURES SHAPE :",x.shape)
print("\n TARGET SHAPE :",y.shape)

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=42)

print("\n train data :",x_train.shape)
print("\n test data :",x_test.shape)
print("\n train data :",y_train.shape)
print("\n test data :",y_test.shape)

numerical_features = x_train.select_dtypes(include = ["int64","float64"]).columns.tolist()
categorical_features = x_train.select_dtypes(exclude = ["int64","float64"]).columns.tolist()

print("numerical feaures :",numerical_features)
print("categorical features :",categorical_features)

prepocessed =   ColumnTransformer(transformers=[
    ("num",StandardScaler(),numerical_features),
    ("cat",OneHotEncoder(handle_unknown="ignore"),categorical_features)
])

model = Pipeline(steps=[
    ("prepocessed",prepocessed),
    
    ("regressor", TransformedTargetRegressor(
        regressor=RandomForestRegressor(
            n_estimators=200,
            random_state=42
        ),
        func=np.log1p,
        inverse_func=np.expm1
    ))
])
 

model.fit(x_train,y_train)

y_predict = model.predict(x_test)

print(y_predict)

mae = mean_absolute_error(y_test, y_predict)

mse = mean_squared_error(y_test, y_predict)

rmse = np.sqrt(mse)

r2 = r2_score(y_test, y_predict)

print("\n RANDOM FORREST RANDOMFORREST REGRESSOR EVALUATION")

print("MAE:", mae)
print("RMSE:", rmse)
print("R2 Score:", r2)


gb_model = Pipeline(steps=[
    ("prepocessed",prepocessed),
    ("gb_model",GradientBoostingRegressor(n_estimators=500,learning_rate = 0.05,random_state = 42))
])

gb_model.fit(x_train,y_train)

gb_predict = gb_model.predict(x_test)




gb_mae = mean_absolute_error(y_test, gb_predict)

gb_mse = mean_squared_error(y_test, gb_predict)

gb_rmse = np.sqrt(mse)

gb_r2 = r2_score(y_test, gb_predict)

print("\n RANDOM FORREST GRADIENT REGRESSOR EVALUATION")

print("MAE:", gb_mae)
print("RMSE:", gb_rmse)
print("R2 Score:", gb_r2)



comparison = pd.DataFrame({
    "actual values": y_test.values,
    "predicted values": y_predict
})

comparison["errors"] = abs(
    comparison["actual values"] - comparison["predicted values"]

)
print(comparison)


print(comparison.sort_values(by="errors",ascending=False).head(10))

worst_indices = comparison.sort_values(
    by="errors",
    ascending=False
).head(10).index

print(x_test.iloc[worst_indices])