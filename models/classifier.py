import pandas as pd
import numpy as np
import os, sys
import warnings
warnings.filterwarnings("ignore")

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

from sklearn.linear_model    import LogisticRegression
from sklearn.ensemble        import RandomForestClassifier
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics         import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.model_selection import TimeSeriesSplit
import joblib


# =============================================================================
# FEATURE ENGINEERING
# =============================================================================

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates the feature matrix for ML training.

    FEATURE SELECTION PHILOSOPHY:
    We want features that capture different aspects of sentiment:
    1. Raw indicator values (VIX, RSI, PCR)
    2. Derived scores (normalized 0-100 versions)
    3. Composite index (FGI_Score)
    4. Momentum features (rate of change of sentiment)
    5. Regime features (is sentiment trending up or down?)

    WHY ADD MOMENTUM OF SENTIMENT?
    If FGI_Score fell from 60 → 50 → 40, that's different from
    sitting at 40 for 10 days. The direction of change matters
    as much as the level.

    Parameters:
        df : Full Fear & Greed DataFrame

    Returns:
        DataFrame with only feature columns (no labels, no leakage)
    """

    features = pd.DataFrame(index=df.index)

    # --- Group 1: Raw indicator values ---
    features["VIX"]              = df["VIX_Close"]
    features["RSI"]              = df["RSI"]
    features["PCR"]              = df["PCR"]
    features["Rolling_Return"]   = df["Rolling_20d_Return"]
    features["Volume_Ratio"]     = df["Volume_Ratio"]

    # --- Group 2: Normalized scores (0-100) ---
    features["VIX_Score"]        = df["VIX_Score"]
    features["RSI_Score"]        = df["RSI_Score"]
    features["PCR_Score"]        = df["PCR_Score"]
    features["Returns_Score"]    = df["Returns_Score"]
    features["Volume_Score"]     = df["Volume_Score"]
    features["FGI_Score"]        = df["FGI_Score"]

    # --- Group 3: Sentiment momentum ---
    # How fast is the FGI_Score changing?
    features["FGI_1d_change"]    = df["FGI_Score"].diff(1)
    features["FGI_5d_change"]    = df["FGI_Score"].diff(5)
    features["FGI_MA5"]          = df["FGI_Score"].rolling(5).mean()
    features["FGI_MA10"]         = df["FGI_Score"].rolling(10).mean()

    # Is current score above or below its 10-day average?
    # Positive = sentiment improving, Negative = deteriorating
    features["FGI_vs_MA10"]      = df["FGI_Score"] - features["FGI_MA10"]

    # --- Group 4: VIX momentum ---
    features["VIX_1d_change"]    = df["VIX_Close"].diff(1)
    features["VIX_5d_change"]    = df["VIX_Close"].diff(5)

    # --- Group 5: RSI momentum ---
    features["RSI_1d_change"]    = df["RSI"].diff(1)

    # --- Group 6: Regime detection ---
    # Is RSI in oversold/overbought territory?
    features["RSI_oversold"]     = (df["RSI"] < 35).astype(int)
    features["RSI_overbought"]   = (df["RSI"] > 65).astype(int)

    # Is VIX above its 20-day average? (elevated fear)
    vix_ma20 = df["VIX_Close"].rolling(20).mean()
    features["VIX_elevated"]     = (
        df["VIX_Close"] > vix_ma20
    ).astype(int)

    # Extreme fear zone (score < 25)
    features["Extreme_fear"]     = (df["FGI_Score"] < 25).astype(int)

    # Extreme greed zone (score > 75)
    features["Extreme_greed"]    = (df["FGI_Score"] > 75).astype(int)

    return features


# =============================================================================
# TRAINING
# =============================================================================

def train_models(df: pd.DataFrame) -> dict:
    """
    Trains and evaluates ML models on the Fear & Greed data.

    RETURNS a dictionary with:
    - trained models
    - scaler
    - feature names
    - evaluation metrics
    - feature importance
    """

    print("\n" + "="*60)
    print("  ML CLASSIFICATION — TRAINING")
    print("="*60)

    # ------------------------------------------------------------------
    # Step 1 — Build features and labels
    # ------------------------------------------------------------------
    print("\n[Step 1] Building feature matrix...")
    features = build_features(df)
    labels   = df["Target"]

    # Align and drop NaN rows
    # (NaN comes from rolling windows needing history)
    combined = pd.concat([features, labels], axis=1).dropna()
    features_clean = combined.drop(columns=["Target"])
    labels_clean   = combined["Target"]

    feature_names = list(features_clean.columns)

    print(f"  Features    : {len(feature_names)}")
    print(f"  Samples     : {len(combined)}")
    print(f"  UP days     : {labels_clean.sum()} "
          f"({100*labels_clean.mean():.1f}%)")
    print(f"  DOWN days   : {(1-labels_clean).sum()} "
          f"({100*(1-labels_clean).mean():.1f}%)")
    print(f"  Date range  : {combined.index[0].date()} → "
          f"{combined.index[-1].date()}")

    # ------------------------------------------------------------------
    # Step 2 — Time-based train/test split
    # ------------------------------------------------------------------
    print("\n[Step 2] Splitting data (time-based, no leakage)...")

    split_idx  = int(len(combined) * (1 - config.ML_TEST_SIZE))
    split_date = combined.index[split_idx]

    X_train = features_clean.iloc[:split_idx].values
    X_test  = features_clean.iloc[split_idx:].values
    y_train = labels_clean.iloc[:split_idx].values
    y_test  = labels_clean.iloc[split_idx:].values

    print(f"  Train: {split_idx} samples "
          f"({combined.index[0].date()} → {split_date.date()})")
    print(f"  Test : {len(combined)-split_idx} samples "
          f"({split_date.date()} → {combined.index[-1].date()})")

    # ------------------------------------------------------------------
    # Step 3 — Scale features
    # ------------------------------------------------------------------
    # StandardScaler: transforms each feature to mean=0, std=1
    # WHY SCALE?
    # VIX ranges 9-32, RSI ranges 0-100, FGI_change ranges -20 to +20
    # Logistic Regression is sensitive to feature scale
    # Random Forest is NOT sensitive, but scaling doesn't hurt it
    # Always scale — it's safe and required for LR

    print("\n[Step 3] Scaling features...")
    scaler   = StandardScaler()
    X_train  = scaler.fit_transform(X_train)  # fit on train only!
    X_test   = scaler.transform(X_test)       # apply same scale to test

    # CRITICAL: fit_transform on train, transform on test
    # If you fit on test data too → data leakage → inflated accuracy

    # ------------------------------------------------------------------
    # Step 4 — Train models
    # ------------------------------------------------------------------
    print("\n[Step 4] Training models...")

    models = {
        "Logistic Regression": LogisticRegression(
            C              = 0.1,        # Regularization (lower = simpler)
            max_iter       = 1000,
            random_state   = config.ML_RANDOM_SEED,
            class_weight   = "balanced"  # Handle class imbalance
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators   = 200,        # 200 decision trees
            max_depth      = 4,          # Shallow = less overfitting
            min_samples_leaf = 20,       # Each leaf needs 20+ samples
            random_state   = config.ML_RANDOM_SEED,
            class_weight   = "balanced",
            n_jobs         = -1          # Use all CPU cores
        ),
    }

    results  = {}
    for name, model in models.items():
        print(f"\n  Training {name}...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]  # Probability of UP

        acc  = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec  = recall_score(y_test, y_pred, zero_division=0)
        f1   = f1_score(y_test, y_pred, zero_division=0)
        cm   = confusion_matrix(y_test, y_pred)

        results[name] = {
            "model":      model,
            "accuracy":   acc,
            "precision":  prec,
            "recall":     rec,
            "f1":         f1,
            "conf_matrix":cm,
            "y_pred":     y_pred,
            "y_prob":     y_prob,
            "y_test":     y_test,
        }

        print(f"  ✅ {name}")
        print(f"     Accuracy  : {acc*100:.1f}%")
        print(f"     Precision : {prec*100:.1f}%")
        print(f"     Recall    : {rec*100:.1f}%")
        print(f"     F1 Score  : {f1*100:.1f}%")
        print(f"     Confusion Matrix:")
        print(f"       Pred →    DOWN    UP")
        print(f"       Actual DOWN: {cm[0][0]:4d}  {cm[0][1]:4d}")
        print(f"       Actual UP  : {cm[1][0]:4d}  {cm[1][1]:4d}")

    # ------------------------------------------------------------------
    # Step 5 — Feature importance (Random Forest)
    # ------------------------------------------------------------------
    print("\n[Step 5] Feature importance (Random Forest)...")
    rf_model    = results["Random Forest"]["model"]
    importances = rf_model.feature_importances_
    feat_imp    = pd.Series(importances, index=feature_names)
    feat_imp    = feat_imp.sort_values(ascending=False)

    print("\n  Top 10 most predictive features:")
    for feat, imp in feat_imp.head(10).items():
        bar = "█" * int(imp * 200)
        print(f"      {feat:25s}: {imp:.4f} {bar}")

    # ------------------------------------------------------------------
    # Step 6 — Cross-validation with TimeSeriesSplit
    # ------------------------------------------------------------------
    print("\n[Step 6] Time series cross-validation...")

    # TimeSeriesSplit: creates multiple train/test windows
    # Always training on past, testing on future
    tscv    = TimeSeriesSplit(n_splits=5)
    X_all   = scaler.transform(features_clean.values)
    y_all   = labels_clean.values

    for name, res in results.items():
        cv_scores = []
        for train_idx, test_idx in tscv.split(X_all):
            Xtr, Xte = X_all[train_idx], X_all[test_idx]
            ytr, yte = y_all[train_idx], y_all[test_idx]
            res["model"].fit(Xtr, ytr)
            cv_scores.append(accuracy_score(yte, res["model"].predict(Xte)))

        cv_mean = np.mean(cv_scores)
        cv_std  = np.std(cv_scores)
        print(f"  {name}: CV accuracy = "
              f"{cv_mean*100:.1f}% ± {cv_std*100:.1f}%")
        results[name]["cv_mean"] = cv_mean
        results[name]["cv_std"]  = cv_std

    # ------------------------------------------------------------------
    # Step 7 — Save best model
    # ------------------------------------------------------------------
    print("\n[Step 7] Saving models...")
    os.makedirs(os.path.join(config.BASE_DIR, "models", "saved"), exist_ok=True)

    for name, res in results.items():
        safe_name = name.lower().replace(" ", "_")
        model_path = os.path.join(
            config.BASE_DIR, "models", "saved", f"{safe_name}.pkl"
        )
        joblib.dump(res["model"], model_path)

    scaler_path = os.path.join(
        config.BASE_DIR, "models", "saved", "scaler.pkl"
    )
    joblib.dump(scaler, scaler_path)

    print(f"  ✅ Models saved to models/saved/")

    return {
        "results":       results,
        "scaler":        scaler,
        "feature_names": feature_names,
        "feat_importance": feat_imp,
        "split_date":    split_date,
        "test_size":     len(combined) - split_idx,
    }


def predict_tomorrow(df: pd.DataFrame,
                     model_name: str = "random_forest") -> dict:
    """
    Uses the trained model to predict tomorrow's market direction.

    Parameters:
        df         : Full FGI DataFrame
        model_name : "logistic_regression" or "random_forest"

    Returns:
        dict with prediction and confidence
    """

    model_path  = os.path.join(
        config.BASE_DIR, "models", "saved", f"{model_name}.pkl"
    )
    scaler_path = os.path.join(
        config.BASE_DIR, "models", "saved", "scaler.pkl"
    )

    if not os.path.exists(model_path):
        return {"error": "Model not trained yet. Run train_models() first."}

    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)

    # Get today's features
    features   = build_features(df)
    latest     = features.dropna().iloc[[-1]]    # last row as DataFrame
    X          = scaler.transform(latest.values)

    prediction = model.predict(X)[0]
    probability= model.predict_proba(X)[0]

    return {
        "date":        df.index[-1].strftime("%d %b %Y"),
        "prediction":  "UP" if prediction == 1 else "DOWN",
        "confidence":  round(max(probability) * 100, 1),
        "prob_up":     round(probability[1] * 100, 1),
        "prob_down":   round(probability[0] * 100, 1),
        "fgi_score":   df["FGI_Score"].iloc[-1],
        "fgi_label":   df["FGI_Label"].iloc[-1],
    }


# =============================================================================
# Test
# =============================================================================
if __name__ == "__main__":

    # Load full FGI index
    fgi_path = os.path.join(
        config.BASE_DIR, "data", "processed", "fear_greed_index.csv"
    )

    if not os.path.exists(fgi_path):
        print("❌ Run python models/composite.py first")
        sys.exit(1)

    df = pd.read_csv(fgi_path, index_col="Date", parse_dates=True)

    # Train
    output = train_models(df)

    # Predict tomorrow
    print("\n" + "="*60)
    print("  TOMORROW'S PREDICTION")
    print("="*60)

    for model_name in ["logistic_regression", "random_forest"]:
        pred = predict_tomorrow(df, model_name)
        if "error" not in pred:
            direction_emoji = "📈" if pred["prediction"] == "UP" else "📉"
            print(f"\n  {model_name.replace('_',' ').title()}:")
            print(f"     Date       : {pred['date']}")
            print(f"     Prediction : {direction_emoji} {pred['prediction']}")
            print(f"     Confidence : {pred['confidence']}%")
            print(f"     P(UP)      : {pred['prob_up']}%")
            print(f"     P(DOWN)    : {pred['prob_down']}%")
            print(f"     FGI Score  : {pred['fgi_score']} "
                  f"({pred['fgi_label']})")

    print(f"\n{'='*60}")
    print(f"  ⚠️  DISCLAIMER")
    print(f"{'='*60}")
    print(f"  This prediction is for EDUCATIONAL PURPOSES ONLY.")
    print(f"  Past accuracy does not guarantee future performance.")
    print(f"  Never trade based solely on model output.")
    print(f"  Expected accuracy range: 52-58% (markets are noisy).")
    print(f"{'='*60}")