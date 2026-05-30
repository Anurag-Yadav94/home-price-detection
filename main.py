import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import  OneHotEncoder, StandardScaler
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error

MODEL_FILE = "model.pkl"
PIPELINE_FILE =  "pipeline.pkl"

def built_pipeline(num_attribs, cat_attribs):
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy='median')),
        ("scalar", StandardScaler())
    ])

    cat_pipeline = Pipeline([
        ("onehot", OneHotEncoder(handle_unknown='ignore'))
    ])

    full_pipeline = ColumnTransformer([
        ("num", num_pipeline, num_attribs),
        ("cat", cat_pipeline, cat_attribs)
    ])

    return full_pipeline

if not os.path.exists(MODEL_FILE):
    housing = pd.read_csv("housing.csv")

    housing['income_cat'] = pd.cut(housing['median_income'], bins = [0,1.5,3,4.5,6, np.inf], labels = [1,2,3,4,5])

    split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)

    for train_index , test_index  in split.split(housing, housing['income_cat']):
        strat_train_set = housing.loc[train_index]
        strat_test_set = housing.loc[test_index]

    for sett in (strat_test_set, strat_train_set):
        sett.drop("income_cat", axis = 1, inplace = True)
    
    housing = strat_train_set.copy()
    strat_test_set.to_csv("original_price.csv", index = False)
    strat_test_set["median_house_value"].to_csv("median_price.csv", index = True)
    strat_test_set.drop("median_house_value", axis= 1).to_csv("input.csv", index = False)
        
    house_label = housing["median_house_value"].copy()
    housing_features = housing.drop('median_house_value', axis =  1)

    num_attribs= housing_features.drop('ocean_proximity', axis = 1).columns.tolist()
    cat_attribs = ['ocean_proximity']

    pipeline=  built_pipeline(num_attribs, cat_attribs)
    housing_prepared =  pipeline.fit_transform(housing_features)

    model =  RandomForestRegressor(random_state=42)
    model.fit(housing_prepared, house_label)

    joblib.dump(model , MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print("Model  is Trained")

else:
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)

    input_data = pd.read_csv("input.csv")
    transformed_input = pipeline.transform(input_data)
    prdections = model.predict(transformed_input)
    input_data["median_house_value"] = prdections

    input_data.to_csv("output result", index= False)
    print("Inference completed")
