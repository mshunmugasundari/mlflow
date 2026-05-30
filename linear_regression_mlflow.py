import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, Lasso, LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.datasets import make_regression
from sklearn.preprocessing import StandardScaler
import mlflow
import mlflow.sklearn
from mlflow.models.signature import infer_signature

# ── MLflow Setup ──────────────────────────────────────────────────────────────
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Linear_Regression_Tuning")

# ── Generate sample dataset ───────────────────────────────────────────────────
X, y = make_regression(
    n_samples=1000,
    n_features=10,
    n_informative=7,
    noise=20,
    random_state=42
)
feature_names = [f"feature_{i}" for i in range(X.shape[1])]
df = pd.DataFrame(X, columns=feature_names)
df["target"] = y

X_train, X_test, y_train, y_test = train_test_split(
    df[feature_names], df["target"], test_size=0.2, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── Hyperparameter grid ───────────────────────────────────────────────────────
param_grid = [
    {"model_type": "LinearRegression", "fit_intercept": True,  "alpha": None},
    {"model_type": "Ridge",            "fit_intercept": True,  "alpha": 0.01},
    {"model_type": "Ridge",            "fit_intercept": True,  "alpha": 0.1},
    {"model_type": "Ridge",            "fit_intercept": True,  "alpha": 1.0},
    {"model_type": "Ridge",            "fit_intercept": True,  "alpha": 10.0},
    {"model_type": "Ridge",            "fit_intercept": True,  "alpha": 100.0},
    {"model_type": "Lasso",            "fit_intercept": True,  "alpha": 0.01},
    {"model_type": "Lasso",            "fit_intercept": True,  "alpha": 0.1},
    {"model_type": "Lasso",            "fit_intercept": True,  "alpha": 1.0},
    {"model_type": "Lasso",            "fit_intercept": True,  "alpha": 10.0},
]

results = []

print("\n" + "=" * 70)
print("  Hyperparameter Tuning — Logging all runs to MLflow")
print("=" * 70)

for params in param_grid:
    model_type    = params["model_type"]
    fit_intercept = params["fit_intercept"]
    alpha         = params["alpha"]

    run_name = f"{model_type}_alpha={alpha}" if alpha is not None else "LinearRegression_baseline"

    with mlflow.start_run(run_name=run_name) as run:
        # Build model
        if model_type == "LinearRegression":
            model = LinearRegression(fit_intercept=fit_intercept)
        elif model_type == "Ridge":
            model = Ridge(alpha=alpha, fit_intercept=fit_intercept)
        elif model_type == "Lasso":
            model = Lasso(alpha=alpha, fit_intercept=fit_intercept, max_iter=10000)

        # Log params
        mlflow.log_param("model_type",    model_type)
        mlflow.log_param("fit_intercept", fit_intercept)
        mlflow.log_param("alpha",         alpha if alpha is not None else "N/A")

        # Train
        model.fit(X_train_scaled, y_train)

        # Cross-val score (cv=5)
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring="r2")
        cv_r2_mean = cv_scores.mean()
        cv_r2_std  = cv_scores.std()

        # Test metrics
        y_pred = model.predict(X_test_scaled)
        mse    = mean_squared_error(y_test, y_pred)
        rmse   = np.sqrt(mse)
        mae    = mean_absolute_error(y_test, y_pred)
        r2     = r2_score(y_test, y_pred)

        mlflow.log_metric("MSE",        mse)
        mlflow.log_metric("RMSE",       rmse)
        mlflow.log_metric("MAE",        mae)
        mlflow.log_metric("R2",         r2)
        mlflow.log_metric("CV_R2_mean", cv_r2_mean)
        mlflow.log_metric("CV_R2_std",  cv_r2_std)

        # Log model
        signature = infer_signature(X_train_scaled, model.predict(X_train_scaled))
        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
        )

        results.append({
            "run_name":    run_name,
            "run_id":      run.info.run_id,
            "model_type":  model_type,
            "alpha":       alpha,
            "R2":          r2,
            "RMSE":        rmse,
            "MAE":         mae,
            "CV_R2_mean":  cv_r2_mean,
            "CV_R2_std":   cv_r2_std,
        })

        print(f"  {run_name:<40}  R²={r2:.4f}  RMSE={rmse:.4f}  CV_R²={cv_r2_mean:.4f}±{cv_r2_std:.4f}")

# ── Summary ───────────────────────────────────────────────────────────────────
results_df = pd.DataFrame(results).sort_values("R2", ascending=False)
best = results_df.iloc[0]

print("\n" + "=" * 70)
print("  Best Run")
print("=" * 70)
print(f"  Model    : {best['model_type']}  (alpha={best['alpha']})")
print(f"  Run ID   : {best['run_id']}")
print(f"  R²       : {best['R2']:.4f}")
print(f"  RMSE     : {best['RMSE']:.4f}")
print(f"  MAE      : {best['MAE']:.4f}")
print(f"  CV R²    : {best['CV_R2_mean']:.4f} ± {best['CV_R2_std']:.4f}")
print("=" * 70)
print(f"\n  MLflow UI  : http://127.0.0.1:5000")
print(f"  Best run   : http://127.0.0.1:5000/#/experiments/2/runs/{best['run_id']}")
print("=" * 70 + "\n")

# Register best model
with mlflow.start_run(run_id=best["run_id"]):
    mlflow.register_model(
        f"runs:/{best['run_id']}/model",
        "BestRegressionModel"
    )
