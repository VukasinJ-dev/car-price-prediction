import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import KFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    FEATURES_PATH,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET,
    TEST_SIZE,
)
from src.evaluate import compute_metrics
from src.pipeline import build_preprocessor


def main() -> None:
    """Compare models with cross-validation on the training set."""
    df = pd.read_csv(FEATURES_PATH)
    X = df[CATEGORICAL_FEATURES + NUMERIC_FEATURES]
    y = df[TARGET]

    # The test set stays untouched until the final evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    models = {
        "Dummy (median)": DummyRegressor(strategy="median"),
        "Linear Regression": Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("model", LinearRegression()),
        ]),
        "Ridge": Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("model", Ridge(alpha=1.0)),
        ]),
        "Random Forest": Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("model", RandomForestRegressor(
                n_estimators=100,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )),
        ]),
        "Gradient Boosting": Pipeline(steps=[
            ("preprocessor", build_preprocessor()),
            ("model", GradientBoostingRegressor(
                n_estimators=200,
                learning_rate=0.1,
                max_depth=3,
                random_state=RANDOM_STATE,
            )),
        ]),
    }

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    results = {}
    for name, model in models.items():
        y_pred = cross_val_predict(model, X_train, y_train, cv=cv)
        results[name] = compute_metrics(y_train, y_pred)

    print(pd.DataFrame(results).T.round(2))


if __name__ == "__main__":
    main()