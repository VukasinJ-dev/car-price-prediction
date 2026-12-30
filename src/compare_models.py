import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.pipeline import Pipeline

from src.config import CV_FOLDS, RANDOM_STATE
from src.data import load_train_test
from src.evaluate import compute_metrics
from src.pipeline import build_preprocessor


def main() -> None:
    """Compare models with cross-validation on the training set."""
    X_train, _, y_train, _ = load_train_test()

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