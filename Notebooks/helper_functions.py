import hashlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import MaxNLocator, PercentFormatter
from pandas.api.types import is_string_dtype
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid, ParameterSampler
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# General utilities


def print_metric(label, value):
    """Print a left-aligned label and a right-aligned value."""
    print(f"{label:<44}{value:>30}")


def calculate_hash(file_path):
    """Return the SHA-256 hash of a file as a hexadecimal string."""
    with open(file_path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def utc_to_helsinki(df, col):
    """Return a timestamp column converted from UTC to Finnish local time."""
    utc_times = pd.to_datetime(df[col], utc=True)
    return utc_times.dt.tz_convert("Europe/Helsinki")


# Data inspection and route filtering


def create_info(df):
    """Return column types, unique counts and data completeness statistics.

    Count blank strings as missing in string columns. Omit columns whose
    values cannot be processed because of a TypeError.
    """
    unique_list = []
    for col in df.columns:
        try:
            uvals = df[col].unique()
            if is_string_dtype(df[col]):
                missing = df[col].isnull() | df[col].str.strip().eq("")
            else:
                missing = df[col].isnull()
            col_info = [
                col,
                len(uvals),
                (~missing).sum(),
                missing.sum(),
                df.dtypes[col],
            ]
            if len(uvals) < 10:  # Show only short lists of unique values.
                col_info.append(uvals)
            else:
                col_info.append("")
            unique_list.append(col_info)
        except TypeError:
            pass

    return pd.DataFrame(
        unique_list,
        columns=[
            "Column",
            "Unique count",
            "Filled #",
            "Missing #",
            "Type",
            "Unique values",
        ],
    )


def filter_tpe_hki(df):
    """ Take a dataframe made from Digitraffic's Train type json archive,
    extract the time tables and filter them to match only trains that depart
    from Tampere and arrive to Helsinki.
    """
    timetable_rows = (df.explode("timeTableRows", ignore_index=True))
    event_details = pd.json_normalize(timetable_rows["timeTableRows"])
    event_details = event_details.add_prefix("row_")
    timetable_df = pd.concat([timetable_rows.drop(columns="timeTableRows"), event_details], axis=1)

    # Find all trains departing from Tampere and fetch their rows
    tpe_departures = timetable_df[(timetable_df["row_stationShortCode"] == "TPE")
        & (timetable_df["row_type"] == "DEPARTURE")]
    train_numbers = tpe_departures.trainNumber.to_list()
    # previously we filtered all other rows than tampere departures, so we wouldn't be able to 
    # find helsinki arrivals unless we fetch all the rows for the trains departing from TRE
    tpe_outbound_all_rows_df = timetable_df[timetable_df['trainNumber'].isin(train_numbers)]

    # Find all the trains that depart from Tampere and arrive to Helsinki
    tpe_hki_arrivals_df = tpe_outbound_all_rows_df[
        (tpe_outbound_all_rows_df["row_stationShortCode"] == "HKI")
        & (tpe_outbound_all_rows_df["row_type"] == "ARRIVAL")
    ]
    tpe_hki_trains = tpe_hki_arrivals_df.trainNumber.to_list()
    # Filter the TPE outbound trains to include only the ones that arrive HKI
    tpe_hki_departures_df = tpe_departures[tpe_departures['trainNumber'].isin(tpe_hki_trains)]

    return tpe_hki_arrivals_df, tpe_hki_departures_df


# Model builders


def build_xgb(**params):
    return XGBClassifier(**params)


def build_logistic(**params):
    return make_pipeline(
        SimpleImputer(strategy="constant", fill_value=0, add_indicator=True),
        StandardScaler(),
        LogisticRegression(**params, max_iter=2000),
    )


def build_mlp(**params):
    return make_pipeline(
        SimpleImputer(strategy="constant", fill_value=0, add_indicator=True),
        StandardScaler(),
        MLPClassifier(**params),
    )


def build_catboost(**params):
    return CatBoostClassifier(
        **params,
        verbose=False,
        allow_writing_files=False,
        custom_metric=["AUC"],
    )


def build_lgbm(**params):
    return LGBMClassifier(**params, verbosity=-1)


def build_forest(**params):
    return RandomForestClassifier(**params, n_jobs=-1)


# Model training


def train_model(model_builder, X_train, y_train, X_val, y_val, param_grid, progress, random_state):
    """Train and select the model with the lowest validation log loss.

    Evaluate up to 200 hyperparameter combinations using randomized
    parameter sampling. Fit each candidate on the training data and
    return the best-performing fitted model.
    """
    best_loss = float("inf")
    best_model = None

    n_iter = min(200, len(ParameterGrid(param_grid)))

    for params in ParameterSampler(
        param_grid, n_iter=n_iter, random_state=random_state
    ):
        model = model_builder(**params)
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(X_val)

        if not isinstance(probabilities, np.ndarray):
            raise TypeError("Expected an array")

        late_probability = probabilities[:, 1]
        loss = log_loss(y_val, late_probability)
        if loss < best_loss:
            best_loss = loss
            best_model = model

        progress.set_postfix(best_loss=f"{best_loss:.5f}")

    if best_model is None:
        raise ValueError("No best model was selected")

    return best_model


# Risk categories and summaries


def create_risk_ranges(elevated_risk_threshold, high_risk_threshold):
    """Return probability range labels and colours for each risk category.

    Use two categories when the higher risk threshold is missing.
    """
    risk_ranges = [f"Below {elevated_risk_threshold:.1%}"]

    risk_colors = {
        "Lower risk": "#89bd9c",
        "Elevated risk": "#f5bd4f",
    }

    if pd.notna(high_risk_threshold):
        risk_ranges.extend(
            [
                f"{elevated_risk_threshold:.1%} to below {high_risk_threshold:.1%}",
                f"{high_risk_threshold:.1%} and above",
            ],
        )
        risk_colors["Higher risk"] = "#d96b19"
    else:
        risk_ranges.append(f"{elevated_risk_threshold:.1%} and above")
    return risk_ranges, risk_colors


def create_labeled_results(
    df, prediction, elevated_risk_threshold, high_risk_threshold
):
    """Assign risk categories based on predicted delay probabilities.

    Modify and return the supplied DataFrame with prediction, risk label
    and colour columns. A probability equal to a cutoff enters the higher
    category. A missing upper cutoff leaves two categories.
    """
    df["prediction"] = prediction

    if df.empty:
        raise ValueError("The dataset is empty.")

    if not df["prediction"].between(0, 1).fillna(False).all():
        raise ValueError("Predictions must be valid probabilities.")

    bins = [-np.inf, elevated_risk_threshold, np.inf]
    labels = ["Lower risk", "Elevated risk"]

    if pd.notna(high_risk_threshold):
        bins.insert(-1, high_risk_threshold)
        labels.append("Higher risk")

    df["risk_label"] = pd.cut(
        df["prediction"],
        bins=bins,
        labels=labels,
        right=False,
    )
    _, risk_colors = create_risk_ranges(elevated_risk_threshold, high_risk_threshold)
    df["label_color"] = df["risk_label"].map(risk_colors)
    return df


def create_labeled_summary(df, elevated_risk_threshold, high_risk_threshold):
    """Return journey counts, shares and delay rates for each risk category.

    Include empty categories and compare the mean predicted probability
    with the observed late arrival rate.
    """
    risk_summary = df.groupby("risk_label", observed=False).agg(
        journeys=("is_late", "size"),
        mean_prediction=("prediction", "mean"),
        observed_late_rate=("is_late", "mean"),
    )
    risk_ranges, _ = create_risk_ranges(elevated_risk_threshold, high_risk_threshold)
    risk_summary["journey_share"] = risk_summary["journeys"] / len(df)
    risk_summary.insert(0, "probability_range", risk_ranges)
    return risk_summary


# Model evaluation metrics


def score_probabilities(y, p, threshold=0.5):
    """Return probability and ranking metrics, classification scores and counts.

    Predictions at or above the threshold trigger a delay alert.
    """
    p = np.asarray(p)
    predicted = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    return {
        "log_loss": log_loss(y, p, labels=[0, 1]),
        "brier": brier_score_loss(y, p),
        "f1": f1_score(y, predicted, zero_division=0),
        "PR_AUC_AP": average_precision_score(y, p),
        "ROC_AUC": roc_auc_score(y, p) if np.unique(y).size == 2 else np.nan,
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "false_alarms": fp,
        "missed_late": fn,
        "correct_late": tp,
    }


def compare_forecasts(y_true, y_final, predictions, model_name):
    """Return model and baseline metrics ranked by increasing log loss.

    The baseline predicts the late arrival rate in the combined training
    and validation labels for every journey.
    """
    forecasts = {
        "Constant baseline": np.full(len(y_true), y_final.mean(), dtype=float),
    }

    forecasts[model_name] = predictions
    results = []
    for name, probabilities in forecasts.items():
        scores = np.asarray(probabilities)
        results.append(
            {
                "Model": name,
                "Log loss": log_loss(y_true, scores),
                "Average precision (%)": average_precision_score(y_true, scores) * 100,
                "ROC-AUC": roc_auc_score(y_true, scores),
            },
        )
    return pd.DataFrame(results).sort_values(
        by=["Log loss", "Average precision (%)", "ROC-AUC"],
        ascending=[True, False, False],
        ignore_index=True,
    )


# Visualizations


def visualize_risk_bands(y_true, risk_summary, risk_colors, risk_ranges):
    """Plot journey counts and predicted versus observed delay rates by risk band."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), constrained_layout=True)
    positions = np.arange(len(risk_colors))
    count_bars = axes[0].bar(
        positions,
        risk_summary["journeys"],
        color=risk_colors.values(),
    )
    axes[0].bar_label(count_bars, padding=3)
    axes[0].set(title="Journeys receiving each label", ylabel="Journeys")
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].margins(y=0.15)

    rate_bars = axes[1].bar(
        positions,
        risk_summary["observed_late_rate"],
        color=risk_colors.values(),
        label="Observed late rate",
    )

    axes[1].plot(
        positions,
        risk_summary["mean_prediction"],
        color="#243446",
        marker="o",
        linestyle="--",
        label="Mean predicted probability",
    )

    overall_late_rate = float(np.asarray(y_true).mean())
    axes[1].axhline(
        overall_late_rate,
        color="#64748b",
        linestyle=":",
        label=f"Overall late rate ({overall_late_rate:.1%})",
    )
    for bar, count in zip(rate_bars, risk_summary["journeys"]):
        if count == 0:
            axes[1].text(
                bar.get_x() + bar.get_width() / 2,
                0.02,
                "No journeys",
                ha="center",
            )
    axes[1].set(
        title="Predicted risk and actual outcomes",
        ylabel="Late probability / rate",
        ylim=(0, 1),
    )
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend()

    for axis in axes:
        axis.set_xticks(
            positions,
            labels=[
                f"{label}\n{span}"
                for label, span in zip(risk_summary.index, risk_ranges)
            ],
        )
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
    fig.suptitle("Predicted delay risk and observed late arrivals by risk category")
    plt.show()


def visualize_threshold_results(
    y, forecasts, elevated_risk_threshold, high_risk_threshold
):
    """Plot how the alert threshold affects precision, recall, F1 and alert counts.

    Mark the operating thresholds, maximum F1 and approximate precision-recall
    break-even point.
    """
    threshold_values = np.round(np.arange(0.05, 1.001, 0.005), 3)
    threshold_rows = []
    for cutoff in threshold_values:
        scores = score_probabilities(y, forecasts, threshold=cutoff)
        threshold_rows.append(
            {
                "threshold": cutoff,
                "precision": scores["precision"],
                "recall": scores["recall"],
                "alerts": scores["correct_late"] + scores["false_alarms"],
                "correct_late": scores["correct_late"],
                "false_alarms": scores["false_alarms"],
                "missed_late": scores["missed_late"],
                "f1": scores["f1"],
            },
        )
    threshold_results = pd.DataFrame(threshold_rows)
    best_f1_idx = threshold_results["f1"].argmax()
    best_f1 = threshold_results["f1"].iloc[best_f1_idx]
    f1_threshold = threshold_results["threshold"].iloc[best_f1_idx]

    valid_thresholds = threshold_results[threshold_results["correct_late"] > 0]
    precision_recall_gaps = (
        valid_thresholds["precision"] - valid_thresholds["recall"]
    ).abs()
    break_even = valid_thresholds.iloc[precision_recall_gaps.argmin()]
    break_even_threshold = break_even["threshold"]

    fig, axes = plt.subplots(2, 1, figsize=(12, 12), constrained_layout=True)
    threshold_axis = threshold_results["threshold"]

    axes[0].plot(
        threshold_axis,
        threshold_results["precision"],
        marker="o",
        markersize=4,
        label="Precision",
        color="tab:blue",
    )
    axes[0].plot(
        threshold_axis,
        threshold_results["f1"],
        label="F1",
        color="tab:purple",
    )
    axes[0].plot(
        threshold_axis,
        threshold_results["recall"],
        marker="o",
        markersize=4,
        label="Recall",
        color="tab:green",
    )
    axes[0].scatter(
        break_even_threshold,
        (break_even["precision"] + break_even["recall"]) / 2,
        color="black",
        s=70,
        zorder=5,
    )
    axes[0].set(
        title="Precision, recall and F1",
        xlabel="Probability threshold",
        ylabel="Rate",
        ylim=(0, 1),
    )
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))

    axes[1].plot(
        threshold_axis,
        threshold_results["correct_late"],
        label="Caught late",
        color="tab:green",
        linewidth=2,
    )
    axes[1].plot(
        threshold_axis,
        threshold_results["missed_late"],
        label="Missed late",
        color="tab:orange",
        linewidth=2,
    )
    axes[1].plot(
        threshold_axis,
        threshold_results["false_alarms"],
        label="False alarms",
        color="tab:blue",
        linewidth=2,
    )
    axes[1].set(
        title="Detected late arrivals, missed delays and false alarms",
        xlabel="Probability threshold",
        ylabel="Journeys",
        ylim=(0, None),
    )
    axes[1].yaxis.set_major_locator(MaxNLocator(integer=True))

    for axis in axes:
        axis.axvline(
            f1_threshold,
            color="tab:purple",
            linestyle="--",
            label=f"Max F1: {best_f1:.1%} at {f1_threshold:.1%} threshold",
        )

        axis.axvline(
            break_even_threshold,
            color="black",
            linestyle="--",
            label=f"PRBEP ({break_even_threshold:.1%})",
        )
        axis.axvline(
            elevated_risk_threshold,
            color="tab:orange",
            linestyle=":",
            linewidth=2,
            label=f"Elevated risk threshold ({elevated_risk_threshold:.1%})",
        )
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.set_xlim(threshold_axis.min(), threshold_axis.max())
        axis.grid(alpha=0.2)
        if pd.notna(high_risk_threshold):
            axis.axvline(
                high_risk_threshold,
                color="tab:red",
                linestyle=":",
                linewidth=2,
                label=f"Higher risk threshold ({high_risk_threshold:.1%})",
            )
        axis.legend()

    fig.suptitle("The effect of the threshold on missed delays and false alarms")
    plt.show()
