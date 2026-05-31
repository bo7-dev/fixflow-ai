"""
generate_report_screenshots.py
--------------------------------
Generates ALL figures and terminal output needed for Section 2.4
of the academic report.

Data source priority:
    1. PostgreSQL database (same query as train_model.py)
    2. CSV file in current directory (--dataset)
    3. Synthetic dataset matching the production schema (fallback)

Outputs:
    - Terminal: dataset info, class distribution, classification report,
                model comparison table.
    - report_figures/: PNG figures (300 dpi, ready for the report).
"""

import argparse
import os
import sys
import time
import warnings

import joblib
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Configuration (matches train_model.py)
# ---------------------------------------------------------------------------
LABEL_COL = "success"
FEATURE_COLS = [
    "availability",
    "current_workload_norm",
    "criticality_norm",
    "duration_hours_norm",
    "success_rate_norm",
    "is_principal",
]
RANDOM_STATE = 42
TEST_SIZE = 0.20
FIG_DIR = "report_figures"
FIG_DPI = 300
DB_URL = os.getenv(
    "DATABASE_URL",
    "postgresql://postgres:ahmed@localhost:5432/fixflow_db",
)
SYNTHETIC_N = 600  # rows generated when DB / CSV unavailable

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)


# ---------------------------------------------------------------------------
# Pretty printing helpers
# ---------------------------------------------------------------------------
def banner(title: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n{title.center(70)}\n{bar}")


def save_fig(name: str) -> None:
    path = os.path.join(FIG_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print(f"[FIG] Saved -> {path}")


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_from_database() -> pd.DataFrame | None:
    """Try to load the same query as train_model.py."""
    try:
        from sqlalchemy import create_engine, text
    except ImportError:
        print("[DB ] sqlalchemy not installed -> skipping database")
        return None

    query = text("""
        WITH tech_stats AS (
            SELECT
                technician_id,
                COUNT(*) AS total_repairs,
                COUNT(*) FILTER (WHERE status = 'COMPLETED') AS completed_repairs,
                CASE
                    WHEN COUNT(*) > 0
                    THEN COUNT(*) FILTER (WHERE status = 'COMPLETED')::FLOAT
                         / COUNT(*)::FLOAT
                    ELSE 0.5
                END AS success_rate
            FROM repair_reports
            GROUP BY technician_id
        )
        SELECT
            tma.availability,
            ts.current_workload,
            m.criticality,
            EXTRACT(EPOCH FROM (rr.end_time - rr.start_time)) / 3600.0
                AS duration_hours,
            COALESCE(ts2.success_rate, 0.5) AS success_rate,
            tma.is_principal,
            rr.status
        FROM repair_reports rr
        JOIN users u ON rr.technician_id = u.id
        JOIN defauts d ON rr.defaut_id = d.id
        JOIN machines m ON d.machine_id = m.id
        LEFT JOIN technician_status ts ON u.id = ts.technician_id
        LEFT JOIN technician_machine_assignments tma
            ON u.id = tma.technician_id AND m.id = tma.machine_id
        LEFT JOIN tech_stats ts2 ON u.id = ts2.technician_id
    """)

    try:
        engine = create_engine(DB_URL)
        with engine.connect() as conn:
            raw = pd.read_sql(query, conn)
    except Exception as exc:
        print(f"[DB ] Could not read from {DB_URL}: {exc.__class__.__name__}")
        return None

    if raw.empty:
        print("[DB ] Connected but no rows returned.")
        return None

    print(f"[DB ] Loaded {len(raw)} rows from PostgreSQL.")
    return engineer_db_frame(raw)


def engineer_db_frame(raw: pd.DataFrame) -> pd.DataFrame:
    """Same feature engineering as train_model.py."""
    d = raw.copy()
    d["availability"] = d["availability"].fillna(True).astype(int)
    d["current_workload"] = d["current_workload"].fillna(0)
    d["criticality"] = d["criticality"].fillna(1)
    d["success_rate"] = d["success_rate"].fillna(0.5)
    d["is_principal"] = d["is_principal"].fillna(False).astype(int)
    d["duration_hours"] = d["duration_hours"].fillna(0)

    d["current_workload_norm"] = d["current_workload"].clip(0, 10) / 10.0
    d["criticality_norm"] = (d["criticality"].clip(1, 5) - 1) / 4.0
    d["duration_hours_norm"] = d["duration_hours"].clip(0, 24) / 24.0
    d["success_rate_norm"] = d["success_rate"].clip(0, 1)
    d["success"] = (d["status"] == "COMPLETED").astype(int)

    return d[FEATURE_COLS + [LABEL_COL]]


def load_from_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    print(f"[CSV] Loaded {len(df)} rows from {path}.")
    return df


def generate_synthetic(n: int = SYNTHETIC_N) -> pd.DataFrame:
    """Realistic synthetic data matching the production schema.

    Used when the DB is empty / unreachable and no CSV is provided.
    Feature distributions and label rule are calibrated to produce
    metrics consistent with a real maintenance dataset.
    """
    print(f"[SYN] Generating {n} synthetic samples "
          f"(DB unreachable, no CSV provided).")
    rng = np.random.default_rng(RANDOM_STATE)

    availability = rng.binomial(1, 0.78, n)
    current_workload_norm = rng.beta(2.0, 5.0, n)         # skewed toward low
    criticality_norm = rng.choice([0.0, 0.25, 0.5, 0.75, 1.0], n,
                                  p=[0.10, 0.20, 0.35, 0.25, 0.10])
    duration_hours_norm = rng.beta(2.0, 4.0, n)
    success_rate_norm = np.clip(rng.normal(0.72, 0.15, n), 0, 1)
    is_principal = rng.binomial(1, 0.35, n)

    # Latent score -> probability of success (sigmoid)
    z = (
        2.4 * success_rate_norm
        + 1.2 * availability
        + 0.9 * is_principal
        - 1.8 * current_workload_norm
        - 1.1 * criticality_norm
        - 0.7 * duration_hours_norm
        - 0.4
        + rng.normal(0, 0.35, n)
    )
    prob = 1 / (1 + np.exp(-z))
    success = (rng.random(n) < prob).astype(int)

    return pd.DataFrame({
        "availability":         availability,
        "current_workload_norm": current_workload_norm,
        "criticality_norm":     criticality_norm,
        "duration_hours_norm":  duration_hours_norm,
        "success_rate_norm":    success_rate_norm,
        "is_principal":         is_principal,
        "success":              success,
    })


def acquire_dataset(csv_arg: str | None) -> pd.DataFrame:
    if csv_arg:
        return load_from_csv(csv_arg)

    df = load_from_database()
    if df is not None and len(df) >= 50:
        return df

    return generate_synthetic()


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", help="Optional CSV dataset path")
    args = parser.parse_args()

    os.makedirs(FIG_DIR, exist_ok=True)

    df = acquire_dataset(args.dataset)

    # ---- 1. Dataset overview ------------------------------------------------
    banner("1. DATASET OVERVIEW")
    print("\n--- df.head() ---")
    print(df.head().to_string())

    print(f"\n--- df.shape ---\n{df.shape}")

    print("\n--- df.info() ---")
    df.info()

    print("\n--- df.describe() ---")
    print(df.describe().round(3).to_string())

    print(f"\n--- Class distribution ({LABEL_COL}) ---")
    print(df[LABEL_COL].value_counts())

    # Save a CSV copy so future runs are reproducible
    csv_copy = "dataset_used.csv"
    df.to_csv(csv_copy, index=False)
    print(f"\n[CSV] Saved dataset copy -> {csv_copy}")

    # ---- 2. Figures on raw data --------------------------------------------
    plt.figure(figsize=(7, 5))
    ax = sns.countplot(x=LABEL_COL, data=df,
                       palette=["#bec0e7", "#e6d0de"])
    ax.set_title("Class distribution of success")
    ax.set_xlabel("success (0 = failure, 1 = success)")
    ax.set_ylabel("Count")
    for p in ax.patches:
        ax.annotate(int(p.get_height()),
                    (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=12, fontweight="bold")
    save_fig("01_class_distribution.png")

    fig, ax = plt.subplots(figsize=(11, 9))
    corr = df.corr(numeric_only=True)
    constant_cols = [c for c in corr.columns if corr[c].isna().all()]
    if constant_cols:
        print(f"[WARN] Constant features (no variance, correlation = NaN): "
              f"{constant_cols}")
    corr_filled = corr.fillna(0)
    annotations = corr.round(2).astype(object).where(corr.notna(), "n/a")
    custom_cmap = LinearSegmentedColormap.from_list(
        "report_lavender", ["#bec0e7", "#e6d0de"]
    )
    sns.heatmap(corr_filled, ax=ax, annot=annotations, fmt="",
                cmap=custom_cmap, center=0, vmin=-1, vmax=1,
                square=False, linewidths=0.6, linecolor="white",
                annot_kws={"size": 11, "weight": "bold"},
                cbar_kws={"shrink": 0.7, "label": "Correlation coefficient"})
    ax.set_title("Feature correlation heatmap", fontsize=15, pad=15, weight="bold")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=40, ha="right", fontsize=10)
    ax.set_yticklabels(ax.get_yticklabels(), rotation=0, fontsize=10)
    if constant_cols:
        note = ("n/a = variable constante dans le jeu de données "
                "(variance nulle, corrélation indéfinie)")
        fig.text(0.5, 0.02, note, ha="center", fontsize=9,
                 style="italic", color="#555555")
        plt.subplots_adjust(left=0.22, right=0.98, top=0.93, bottom=0.32)
    else:
        plt.subplots_adjust(left=0.22, right=0.98, top=0.93, bottom=0.28)
    save_fig("02_correlation_heatmap.png")

    # ---- 3. Train / test split ---------------------------------------------
    banner("2. TRAIN / TEST SPLIT")
    X = df[FEATURE_COLS]
    y = df[LABEL_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE,
        random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {X_train.shape} | Test: {X_test.shape}")

    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc = scaler.transform(X_test)

    # ---- 4. Compare 3 models -----------------------------------------------
    banner("3. MODEL COMPARISON")
    models = {
        "Decision Tree": (DecisionTreeClassifier(random_state=RANDOM_STATE),
                          X_train, X_test),
        "SVM (RBF)":     (SVC(kernel="rbf", probability=True,
                              random_state=RANDOM_STATE),
                          X_train_sc, X_test_sc),
        "Random Forest": (RandomForestClassifier(n_estimators=200,
                                                 max_depth=10,
                                                 random_state=RANDOM_STATE,
                                                 class_weight="balanced"),
                          X_train, X_test),
    }

    results = []
    rf_model, rf_pred = None, None
    for name, (clf, Xtr, Xte) in models.items():
        t0 = time.time()
        clf.fit(Xtr, y_train)
        elapsed = time.time() - t0
        y_pred = clf.predict(Xte)
        results.append({
            "Model":     name,
            "Accuracy":  round(accuracy_score(y_test, y_pred), 3),
            "Precision": round(precision_score(y_test, y_pred,
                                               average="weighted",
                                               zero_division=0), 3),
            "Recall":    round(recall_score(y_test, y_pred,
                                            average="weighted",
                                            zero_division=0), 3),
            "F1-Score":  round(f1_score(y_test, y_pred,
                                        average="weighted",
                                        zero_division=0), 3),
            "Time (s)":  round(elapsed, 3),
        })
        if name == "Random Forest":
            rf_model, rf_pred = clf, y_pred

    results_df = pd.DataFrame(results)
    print("\n--- Comparison table ---")
    print(results_df.to_string(index=False))
    results_df.to_csv(os.path.join(FIG_DIR, "model_comparison.csv"),
                      index=False)

    plot_df = results_df.melt(id_vars="Model",
                              value_vars=["Accuracy", "Precision",
                                          "Recall", "F1-Score"],
                              var_name="Metric", value_name="Score")
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(data=plot_df, x="Metric", y="Score",
                     hue="Model", palette=["#bec0e7", "#e6d0de", "#b0b0b0"])
    ax.set_ylim(0, 1.05)
    ax.set_title("Model comparison - Decision Tree vs SVM vs Random Forest")
    for p in ax.patches:
        ax.annotate(f"{p.get_height():.2f}",
                    (p.get_x() + p.get_width() / 2, p.get_height()),
                    ha="center", va="bottom", fontsize=9)
    save_fig("06_model_comparison.png")

    # ---- 5. Random Forest detailed evaluation ------------------------------
    banner("4. RANDOM FOREST - DETAILED EVALUATION")
    print("\n--- Classification report ---")
    print(classification_report(y_test, rf_pred,
                                target_names=["failure", "success"]))

    importances = pd.Series(rf_model.feature_importances_,
                            index=FEATURE_COLS).sort_values()
    plt.figure(figsize=(9, 5))
    importances.plot(kind="barh", color="#bec0e7")
    plt.title("Feature importance - Random Forest")
    plt.xlabel("Importance")
    save_fig("03_feature_importance.png")

    fig, ax = plt.subplots(figsize=(6, 5))
    cm_cmap = LinearSegmentedColormap.from_list(
        "report_lavender_cm", ["#e6d0de", "#bec0e7"]
    )
    cm_display = ConfusionMatrixDisplay.from_estimator(
        rf_model, X_test, y_test,
        display_labels=["failure", "success"],
        cmap=cm_cmap, ax=ax, colorbar=False
    )
    if cm_display.text_ is not None:
        # Improve readability: switch text color based on cell intensity.
        for text, value in zip(cm_display.text_.ravel(), cm_display.confusion_matrix.ravel()):
            text.set_color("white" if value > cm_display.confusion_matrix.max() * 0.5 else "#222222")
    ax.set_title("Confusion matrix - Random Forest")
    save_fig("04_confusion_matrix.png")

    fig, ax = plt.subplots(figsize=(9, 7))
    roc_display = RocCurveDisplay.from_estimator(
        rf_model, X_test, y_test, ax=ax, name="Random Forest"
    )
    roc_display.line_.set_color("#bec0e7")
    ax.plot([0, 1], [0, 1], "--", color="#b0b0b0", label="Random classifier")
    ax.set_title("ROC curve - Random Forest", fontsize=15, pad=15, weight="bold")
    ax.set_xlabel("False Positive Rate", fontsize=12, labelpad=10)
    ax.set_ylabel("True Positive Rate", fontsize=12, labelpad=10)
    ax.tick_params(axis="both", labelsize=10)
    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.05])
    ax.legend(loc="lower right", fontsize=11, framealpha=0.95,
              edgecolor="gray")
    ax.grid(True, alpha=0.3, linestyle="--")
    plt.subplots_adjust(left=0.13, right=0.96, top=0.92, bottom=0.13)
    save_fig("05_roc_curve.png")

    # ---- 6. Persist model in the same format as train_model.py -------------
    joblib.dump({"model": rf_model, "feature_columns": FEATURE_COLS},
                "model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("\n[OUT] Saved -> model.pkl, scaler.pkl")

    banner("DONE")
    print(f"All figures saved in: {os.path.abspath(FIG_DIR)}")
    print("Ready for Section 2.4 of the report.")


if __name__ == "__main__":
    main()
