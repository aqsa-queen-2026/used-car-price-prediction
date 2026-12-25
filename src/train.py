import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# 1. data load
df = pd.read_csv("data/pakwheels_used_car_data_v02.csv")

# 2. cleaning
df["assembly"] = df["assembly"].fillna("Local")
df = df.dropna(subset=["price", "year", "engine", "fuel"])
df = df.drop(columns=["addref", "color"])
df["body"] = df["body"].fillna("Unknown")
df = df.drop_duplicates()
df = df[df["price"].between(200000, 50000000)]
df = df[df["mileage"].between(100, 500000)]
df = df[df["engine"].between(600, 6000)]
df.to_csv("data/clean_cars.csv", index=False)

# 3. train aur test data
X = df.drop(columns=["price"])
y = df["price"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

text_cols = ["city", "assembly", "body", "make", "model",
             "transmission", "fuel", "registered"]

# 4. dono models train aur compare
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, min_samples_leaf=2,
        random_state=42, n_jobs=-1),
}

for name, algorithm in models.items():
    encoder = ColumnTransformer(
        [("text", OneHotEncoder(handle_unknown="ignore"), text_cols)],
        remainder="passthrough")
    pipe = Pipeline([("encode", encoder), ("model", algorithm)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    print(name, "MAE:", round(mean_absolute_error(y_test, pred)),
          "R2:", round(r2_score(y_test, pred), 3))
    if name == "Random Forest":
        joblib.dump(pipe, "models/car_price_model.pkl", compress=3)
