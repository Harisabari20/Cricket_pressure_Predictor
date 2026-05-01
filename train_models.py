"""
Cricket Player Pressure — Model Training Script
================================================
Trains Logistic Regression, Random Forest, Gradient Boosting, and
a simple MLP (Neural Network) on the generated dataset.
Saves the best model + preprocessing pipeline for the Streamlit app.
"""

import warnings
warnings.filterwarnings("ignore")

import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (
    accuracy_score, f1_score, classification_report, confusion_matrix
)

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE = Path(__file__).parent
DATA_PATH = BASE / "data" / "cricket_pressure_dataset.csv"
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(exist_ok=True)

# ── Load data ──────────────────────────────────────────────────────────────────
print("=" * 60)
print("  CRICKET PRESSURE PREDICTOR — MODEL TRAINING")
print("=" * 60)

df = pd.read_csv(DATA_PATH)
print(f"\n📂 Dataset: {df.shape[0]} rows × {df.shape[1]} cols")
print(f"   Target distribution:\n{df['pressure_level'].value_counts().to_string()}")


# ── Feature Engineering ────────────────────────────────────────────────────────
print("\n🔧 Feature Engineering …")

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # 1. Run rate differential
    df["rr_differential"] = df["required_run_rate"] - df["current_run_rate"]

    # 2. Wickets in hand
    df["wickets_in_hand"] = 10 - df["wickets_fallen"]

    # 3. Run rate × wickets interaction (high rrr with few wickets = extreme pressure)
    df["rrr_wickets_ratio"] = df["required_run_rate"] / (df["wickets_in_hand"] + 1)

    # 4. Completion ratio (how far into innings)
    total_overs_map = {"T20": 20, "ODI": 50, "Test": 90}
    df["total_overs"] = df["format"].map(total_overs_map)
    df["completion_ratio"] = 1 - (df["overs_remaining"] / df["total_overs"])

    # 5. Balls remaining (normalised)
    df["balls_remaining"] = df["overs_remaining"] * 6

    # 6. Runs per wicket
    df["runs_per_wicket"] = df["runs_scored"] / (df["wickets_fallen"] + 1)

    # 7. Chase difficulty index
    df["chase_difficulty"] = np.where(
        df["situation"] == "Chasing",
        df["rr_differential"] * df["completion_ratio"],
        0
    )

    # 8. Death overs flag
    df["is_death_overs"] = (df["match_stage"] == "Death").astype(int)

    # 9. Powerplay flag
    df["is_powerplay"] = (df["match_stage"] == "Powerplay").astype(int)

    # 10. Away game flag
    df["is_away"] = (df["venue_type"] == "away").astype(int)

    # 11. Chasing flag
    df["is_chasing"] = (df["situation"] == "Chasing").astype(int)

    # 12. Combined pressure proxy (raw)
    df["pressure_proxy"] = (
        df["rrr_wickets_ratio"] * 5
        + df["completion_ratio"] * 15
        + df["opposition_strength"] * 2
        + df["crowd_pressure"]
        + df["is_away"] * 8
        + df["is_death_overs"] * 15
    )

    return df


df = engineer_features(df)

# ── Define features ────────────────────────────────────────────────────────────
NUMERIC_FEATURES = [
    "runs_scored", "balls_faced", "strike_rate", "wickets_fallen",
    "overs_remaining", "required_run_rate", "current_run_rate",
    "crowd_pressure", "opposition_strength",
    # engineered
    "rr_differential", "wickets_in_hand", "rrr_wickets_ratio",
    "completion_ratio", "balls_remaining", "runs_per_wicket",
    "chase_difficulty", "is_death_overs", "is_powerplay",
    "is_away", "is_chasing", "pressure_proxy",
]

CATEGORICAL_FEATURES = ["format", "match_stage", "venue_type"]

TARGET = "pressure_level"
LABEL_ORDER = ["Low", "Medium", "High"]

X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
y = df[TARGET]

# ── Preprocessing pipeline ─────────────────────────────────────────────────────
num_transformer = StandardScaler()
cat_transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)

preprocessor = ColumnTransformer([
    ("num", num_transformer, NUMERIC_FEATURES),
    ("cat", cat_transformer, CATEGORICAL_FEATURES),
])

# ── Train / test split ─────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
print(f"\n📊 Train: {len(X_train)} | Test: {len(X_test)}")

# ── Model definitions ──────────────────────────────────────────────────────────
models = {
    "Logistic Regression": Pipeline([
        ("pre", preprocessor),
        ("clf", LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
    ]),
    "Random Forest": Pipeline([
        ("pre", preprocessor),
        ("clf", RandomForestClassifier(n_estimators=100, max_depth=10,
                                        min_samples_leaf=5, random_state=42,
                                        n_jobs=1)),
    ]),
    "Gradient Boosting": Pipeline([
        ("pre", preprocessor),
        ("clf", GradientBoostingClassifier(n_estimators=200, learning_rate=0.1,
                                            max_depth=5, random_state=42)),
    ]),
   
}

# ── Train & evaluate ───────────────────────────────────────────────────────────
results = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n" + "─" * 60)
print(f"{'Model':<25} {'CV Acc':>8} {'Test Acc':>9} {'F1 (w)':>8}")
print("─" * 60)

for name, pipe in models.items():
    # Cross-validation
    cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv,
                                 scoring="accuracy", n_jobs=1)
    # Fit on full train set
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1  = f1_score(y_test, y_pred, average="weighted")
    cm  = confusion_matrix(y_test, y_pred, labels=LABEL_ORDER)
    cr  = classification_report(y_test, y_pred, target_names=LABEL_ORDER)

    results[name] = {
        "model": pipe,
        "cv_mean": cv_scores.mean(),
        "cv_std": cv_scores.std(),
        "test_acc": acc,
        "f1": f1,
        "confusion_matrix": cm,
        "classification_report": cr,
    }

    print(f"{name:<25} {cv_scores.mean():.4f}±{cv_scores.std():.3f}  {acc:.4f}   {f1:.4f}")

print("─" * 60)

# ── Detailed reports ───────────────────────────────────────────────────────────
for name, res in results.items():
    print(f"\n{'═'*55}")
    print(f"  {name}")
    print(f"{'═'*55}")
    print(res["classification_report"])
    print("Confusion Matrix (Low | Medium | High):")
    print(pd.DataFrame(res["confusion_matrix"],
                        index=LABEL_ORDER, columns=LABEL_ORDER).to_string())

# ── Select best model ──────────────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["f1"])
best_result = results[best_name]
best_model = best_result["model"]

print(f"\n🏆 Best Model: {best_name}")
print(f"   Test Accuracy : {best_result['test_acc']:.4f}")
print(f"   Weighted F1   : {best_result['f1']:.4f}")
print(f"   CV Acc        : {best_result['cv_mean']:.4f} ± {best_result['cv_std']:.4f}")

# ── Feature importance (from tree-based best model) ───────────────────────────
if hasattr(best_model.named_steps["clf"], "feature_importances_"):
    ohe = best_model.named_steps["pre"].named_transformers_["cat"]
    cat_feature_names = list(ohe.get_feature_names_out(CATEGORICAL_FEATURES))
    all_features = NUMERIC_FEATURES + cat_feature_names
    importances = best_model.named_steps["clf"].feature_importances_
    fi_df = pd.DataFrame({"feature": all_features, "importance": importances})
    fi_df = fi_df.sort_values("importance", ascending=False).head(15)
    print("\n📊 Top 15 Feature Importances:")
    print(fi_df.to_string(index=False))
    fi_df.to_csv(MODELS_DIR / "feature_importances.csv", index=False)

# ── Save artefacts ─────────────────────────────────────────────────────────────
joblib.dump(best_model, MODELS_DIR / "best_model.pkl")
joblib.dump(preprocessor, MODELS_DIR / "preprocessor.pkl")

# Save all models
for name, res in results.items():
    safe = name.lower().replace(" ", "_").replace("(", "").replace(")", "")
    joblib.dump(res["model"], MODELS_DIR / f"{safe}.pkl")

# Save metadata for Streamlit app
meta = {
    "best_model_name": best_name,
    "numeric_features": NUMERIC_FEATURES,
    "categorical_features": CATEGORICAL_FEATURES,
    "label_order": LABEL_ORDER,
    "results_summary": {
        k: {"cv_mean": round(v["cv_mean"], 4),
            "cv_std": round(v["cv_std"], 4),
            "test_acc": round(v["test_acc"], 4),
            "f1": round(v["f1"], 4)}
        for k, v in results.items()
    },
}
with open(MODELS_DIR / "meta.json", "w") as f:
    json.dump(meta, f, indent=2)

print(f"\n✅ Models saved → {MODELS_DIR}")
print("   • best_model.pkl")
print("   • meta.json")
print("   • feature_importances.csv")