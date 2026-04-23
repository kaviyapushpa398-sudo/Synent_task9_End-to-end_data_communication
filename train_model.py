"""
=============================================================
  train_model.py — Standalone Training Script
  Run this independently to train + save the model.
  Usage: python train_model.py
=============================================================
"""

import pandas as pd
import numpy as np
import pickle
import os
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


# ──────────────────────────────────────────────
#  STEP 1: Data Collection
# ──────────────────────────────────────────────

def load_dataset():
    """Load California Housing dataset."""
    print("\n" + "═"*55)
    print("  STEP 1: Data Collection")
    print("═"*55)

    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()

    df.columns = [
        "MedInc", "HouseAge", "AveRooms", "AveBedrms",
        "Population", "AveOccup", "Latitude", "Longitude", "MedHouseVal"
    ]

    print(f"  ✅ Dataset loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f"  📋 Columns: {', '.join(df.columns)}")
    print(f"\n  First 3 rows:")
    print(df.head(3).to_string(index=False))
    return df


# ──────────────────────────────────────────────
#  STEP 2: Data Cleaning
# ──────────────────────────────────────────────

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Handle missing values, duplicates, outliers."""
    print("\n" + "═"*55)
    print("  STEP 2: Data Cleaning")
    print("═"*55)

    # Missing values
    missing = df.isnull().sum()
    total_missing = missing.sum()
    print(f"  Missing values: {total_missing}")
    if total_missing > 0:
        df = df.fillna(df.median(numeric_only=True))
        print("  → Filled with column medians.")
    else:
        print("  ✅ No missing values found.")

    # Duplicates
    dupes = df.duplicated().sum()
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"  Duplicates removed: {dupes}")

    # Outlier capping (99.5th percentile)
    cap_cols = ["AveRooms", "AveBedrms", "Population", "AveOccup"]
    for col in cap_cols:
        upper = df[col].quantile(0.995)
        n_capped = (df[col] > upper).sum()
        df[col] = df[col].clip(upper=upper)
        if n_capped:
            print(f"  Capped {n_capped} outliers in '{col}' (>{upper:.2f})")

    # Convert target to USD
    df["MedHouseVal"] = df["MedHouseVal"] * 100_000

    print(f"\n  ✅ Clean dataset shape: {df.shape}")
    return df


# ──────────────────────────────────────────────
#  STEP 3: EDA Summary
# ──────────────────────────────────────────────

def eda_summary(df: pd.DataFrame):
    """Print key EDA statistics."""
    print("\n" + "═"*55)
    print("  STEP 3: Exploratory Data Analysis (Summary)")
    print("═"*55)

    target = "MedHouseVal"
    print(f"\n  Target: {target}")
    print(f"  Min    : ${df[target].min():,.0f}")
    print(f"  Max    : ${df[target].max():,.0f}")
    print(f"  Mean   : ${df[target].mean():,.0f}")
    print(f"  Median : ${df[target].median():,.0f}")
    print(f"  Std Dev: ${df[target].std():,.0f}")

    print(f"\n  Top Correlations with {target}:")
    corrs = df.corr()[target].drop(target).sort_values(ascending=False)
    for feat, val in corrs.items():
        bar = "█" * int(abs(val) * 20)
        sign = "+" if val > 0 else "-"
        print(f"  {feat:12s} {sign}{abs(val):.3f}  {bar}")


# ──────────────────────────────────────────────
#  STEP 4: Model Training & Evaluation
# ──────────────────────────────────────────────

def train_models(df: pd.DataFrame):
    """Train multiple models, evaluate, return best."""
    print("\n" + "═"*55)
    print("  STEP 4: Model Building & Evaluation")
    print("═"*55)

    FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms",
                 "Population", "AveOccup", "Latitude", "Longitude"]
    TARGET   = "MedHouseVal"

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
    print(f"\n  Train size: {len(X_train):,}   Test size: {len(X_test):,}")

    models = {
        "Linear Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LinearRegression())
        ]),
        "Gradient Boosting": Pipeline([
            ("scaler", StandardScaler()),
            ("model", GradientBoostingRegressor(n_estimators=150, learning_rate=0.1,
                                                max_depth=5, random_state=42))
        ]),
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("model", RandomForestRegressor(n_estimators=150, max_depth=15,
                                            random_state=42, n_jobs=-1))
        ]),
    }

    best_name, best_r2, best_pipeline = None, -np.inf, None

    print(f"\n  {'Model':<22} {'RMSE':>10} {'MAE':>10} {'R²':>8}")
    print("  " + "─"*52)

    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        rmse = np.sqrt(mean_squared_error(y_test, preds))
        mae  = mean_absolute_error(y_test, preds)
        r2   = r2_score(y_test, preds)

        marker = " ← best" if r2 > best_r2 else ""
        print(f"  {name:<22} ${rmse/1000:>7.1f}K  ${mae/1000:>7.1f}K  {r2:>7.4f}{marker}")

        if r2 > best_r2:
            best_r2, best_name, best_pipeline = r2, name, pipeline

    print(f"\n  🏆 Best Model: {best_name} (R² = {best_r2:.4f})")

    # 5-fold Cross Validation on best model
    print("\n  Running 5-fold Cross-Validation on best model...")
    cv_scores = cross_val_score(best_pipeline, X, y, cv=5, scoring="r2", n_jobs=-1)
    print(f"  CV R² scores: {[round(s, 4) for s in cv_scores]}")
    print(f"  Mean CV R²: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    return best_pipeline, FEATURES, best_name


# ──────────────────────────────────────────────
#  STEP 5: Save Model
# ──────────────────────────────────────────────

def save_model(pipeline, features, model_name, path="best_model.pkl"):
    """Pickle the trained model."""
    print("\n" + "═"*55)
    print("  STEP 5: Saving Model with Pickle")
    print("═"*55)

    payload = {
        "model":       pipeline,
        "features":    features,
        "model_name":  model_name,
    }

    with open(path, "wb") as f:
        pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)

    size_kb = os.path.getsize(path) / 1024
    print(f"\n  ✅ Model saved to: {path}")
    print(f"  📦 File size: {size_kb:.1f} KB")
    print(f"  🔑 Model type: {model_name}")


# ──────────────────────────────────────────────
#  STEP 6: Sample Prediction
# ──────────────────────────────────────────────

def sample_prediction(pipeline, features):
    """Demo prediction with sample input."""
    print("\n" + "═"*55)
    print("  STEP 6: Sample Prediction Demo")
    print("═"*55)

    sample = {
        "MedInc":     5.0,     # Median income ($50K)
        "HouseAge":   15,      # 15-year-old house
        "AveRooms":   6.0,     # 6 rooms
        "AveBedrms":  1.1,     # ~1 bedroom avg
        "Population": 1200,    # Block population
        "AveOccup":   2.9,     # ~3 people per home
        "Latitude":   37.8,    # San Francisco area
        "Longitude":  -122.3,
    }

    X_input = pd.DataFrame([sample])[features]
    prediction = pipeline.predict(X_input)[0]

    print("\n  Input Features:")
    for k, v in sample.items():
        print(f"    {k:<14}: {v}")

    print(f"\n  💵 Predicted House Price: ${prediction:,.0f}")
    print(f"     (${prediction/1000:.1f}K)")


# ──────────────────────────────────────────────
#  MAIN
# ──────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "█"*55)
    print("  🏠 CALIFORNIA HOUSE PRICE PREDICTOR")
    print("  End-to-End Data Science Training Pipeline")
    print("█"*55)

    df                         = load_dataset()
    df                         = clean_data(df)
    eda_summary(df)
    best_pipeline, features, model_name = train_models(df)
    save_model(best_pipeline, features, model_name)
    sample_prediction(best_pipeline, features)

    print("\n" + "═"*55)
    print("  ✅ ALL STEPS COMPLETE!")
    print("  Run:  streamlit run app.py")
    print("  to launch the interactive UI.")
    print("═"*55 + "\n")
