"""
File: run_dualxgb_multimodal_ablation.py
Last edited: 2026-03-26
Description: Run isolated passive-feature ablations for the dual-XGBoost stack. This keeps the main TCN and legacy GRU paths untouched and writes all outputs to a dedicated results directory
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.scripts.dualxgb_ablation_utils import (
    MULTIMODAL_PASSIVE_BASE_FEATURES,
    apply_participant_zscores,
    build_event_feature_columns,
    build_passive_feature_variants,
    combine_prediction_frames,
    compute_regression_metrics,
    inverse_mae_alpha,
    load_dual_xgb_session_data,
    participant_type_from_id,
    reconcile_labels_with_inventory,
    run_lopo_xgb,
    run_train_test_xgb,
    summarize_fold_combined,
    summarize_participants,
)


PASSIVE_FEATURE_ARTIFACT = "models/passive_predictor_dualxgb_features.txt"


def artifact_uses_zscores(feature_artifact_path: str) -> bool:
    if not os.path.exists(feature_artifact_path):
        return True
    with open(feature_artifact_path, encoding="utf-8") as handle:
        return any(line.strip().startswith("z_") for line in handle)


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def format_float(value: float) -> str:
    if pd.isna(value):
        return ""
    return f"{value:.3f}"


def markdown_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_No rows_"
    render_df = df.copy()
    headers = list(render_df.columns)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in render_df.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def summarize_view_counts(df: pd.DataFrame) -> dict[str, int]:
    participant_types = df["participant_type"].astype(str).map(participant_type_from_id)
    return {
        "participant_count": int(df["participant_id"].nunique()),
        "session_count": int(len(df)),
        "real_participant_count": int(df.loc[participant_types == "real", "participant_id"].nunique()),
        "synthetic_participant_count": int(df.loc[participant_types == "synthetic", "participant_id"].nunique()),
        "real_session_count": int((participant_types == "real").sum()),
        "synthetic_session_count": int((participant_types == "synthetic").sum()),
    }


def save_feature_list(path: Path, feature_cols: list[str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(feature_cols))
        handle.write("\n")


def build_view_specs(passive_df: pd.DataFrame, event_df: pd.DataFrame) -> list[dict]:
    passive_real = passive_df[passive_df["participant_type"] == "real"].copy()
    passive_synth = passive_df[passive_df["participant_type"] == "synthetic"].copy()
    event_real = event_df[event_df["participant_type"] == "real"].copy()
    event_synth = event_df[event_df["participant_type"] == "synthetic"].copy()

    return [
        {
            "key": "all_lopo",
            "label": "All-data LOPO",
            "kind": "lopo",
            "passive_train": passive_df,
            "passive_test": passive_df,
            "event_train": event_df,
            "event_test": event_df,
        },
        {
            "key": "real_lopo",
            "label": "Real-only LOPO",
            "kind": "lopo",
            "passive_train": passive_real,
            "passive_test": passive_real,
            "event_train": event_real,
            "event_test": event_real,
        },
        {
            "key": "train_real_test_synth",
            "label": "Train real, test synthetic",
            "kind": "train_test",
            "passive_train": passive_real,
            "passive_test": passive_synth,
            "event_train": event_real,
            "event_test": event_synth,
        },
    ]


def run_event_view(view: dict, event_feature_cols: list[str]) -> tuple[float, pd.DataFrame, pd.DataFrame]:
    if view["kind"] == "lopo":
        event_mae, event_predictions, event_fold_metrics, _ = run_lopo_xgb(
            view["event_test"],
            event_feature_cols,
        )
        return event_mae, event_predictions, event_fold_metrics

    return run_train_test_xgb(
        view["event_train"],
        view["event_test"],
        event_feature_cols,
    )


def merge_fold_metrics(
    passive_fold_metrics: pd.DataFrame,
    event_fold_metrics: pd.DataFrame,
    combined_predictions: pd.DataFrame,
    permutation_df: pd.DataFrame,
) -> pd.DataFrame:
    combined_fold = summarize_fold_combined(combined_predictions)
    if not passive_fold_metrics.empty:
        combined_fold = combined_fold.merge(
            passive_fold_metrics[["fold", "participant_id", "participant_type", "session_count", "mae"]].rename(
                columns={"mae": "passive_mae_cv"}
            ),
            on=["fold", "participant_id", "participant_type", "session_count"],
            how="left",
        )
    if not event_fold_metrics.empty:
        combined_fold = combined_fold.merge(
            event_fold_metrics[["fold", "participant_id", "participant_type", "session_count", "mae"]].rename(
                columns={"mae": "event_mae_cv"}
            ),
            on=["fold", "participant_id", "participant_type", "session_count"],
            how="left",
        )
    if not permutation_df.empty:
        combined_fold = combined_fold.merge(
            permutation_df[
                [
                    "fold",
                    "participant_id",
                    "participant_type",
                    "session_count",
                    "multimodal_feature_count",
                    "baseline_mae",
                    "mae_delta_after_permutation",
                ]
            ],
            on=["fold", "participant_id", "participant_type", "session_count"],
            how="left",
        )
    return combined_fold.sort_values(["fold", "participant_id"]).reset_index(drop=True)


def compare_direction(better_value: float, worse_value: float, threshold: float = 0.5) -> str:
    delta = worse_value - better_value
    if delta > threshold:
        return f"better by {delta:.2f} MAE"
    if delta < -threshold:
        return f"worse by {abs(delta):.2f} MAE"
    return f"roughly equal ({delta:.2f} MAE difference)"


def build_report(
    summary_df: pd.DataFrame,
    permutation_df: pd.DataFrame,
    inventory_df: pd.DataFrame,
    notes: list[str],
    labels_used_path: Path,
) -> str:
    report_summary = summary_df[
        [
            "run_id",
            "passive_variant",
            "evaluation_view",
            "participant_count",
            "session_count",
            "real_session_count",
            "synthetic_session_count",
            "passive_feature_count",
            "passive_mae",
            "event_mae",
            "combined_mae",
            "rmse",
            "r2",
            "blend_alpha",
        ]
    ].copy()
    for column in ["passive_mae", "event_mae", "combined_mae", "rmse", "r2", "blend_alpha"]:
        report_summary[column] = report_summary[column].map(format_float)

    key = summary_df.set_index(["passive_variant", "evaluation_view"])
    all_full = key.loc[("full_passive", "all_lopo")]
    all_nomm = key.loc[("no_multimodal_passive", "all_lopo")]
    all_mm_only = key.loc[("multimodal_only_passive", "all_lopo")]
    real_full = key.loc[("full_passive", "real_lopo")]
    real_nomm = key.loc[("no_multimodal_passive", "real_lopo")]
    real_mm_only = key.loc[("multimodal_only_passive", "real_lopo")]

    passive_all_cmp = compare_direction(all_full["passive_mae"], all_nomm["passive_mae"])
    passive_real_cmp = compare_direction(real_full["passive_mae"], real_nomm["passive_mae"])
    combined_all_cmp = compare_direction(all_full["combined_mae"], all_nomm["combined_mae"])
    combined_real_cmp = compare_direction(real_full["combined_mae"], real_nomm["combined_mae"])

    passive_gain_all = all_nomm["passive_mae"] - all_full["passive_mae"]
    passive_gain_real = real_nomm["passive_mae"] - real_full["passive_mae"]
    combined_gain_all = all_nomm["combined_mae"] - all_full["combined_mae"]
    combined_gain_real = real_nomm["combined_mae"] - real_full["combined_mae"]

    if real_full["combined_mae"] + 0.5 < real_nomm["combined_mae"]:
        late_fusion_call = "supports late fusion"
    elif real_full["combined_mae"] > real_nomm["combined_mae"] + 0.5:
        late_fusion_call = "weakens late fusion"
    else:
        late_fusion_call = "does not materially strengthen the late-fusion case yet"

    multimodal_only_call = compare_direction(all_mm_only["passive_mae"], all_full["passive_mae"])

    perm_lines = []
    if not permutation_df.empty:
        perm_summary = (
            permutation_df.groupby("run_id", as_index=False)
            .agg(
                folds=("fold", "size"),
                mean_delta=("mae_delta_after_permutation", "mean"),
                max_delta=("mae_delta_after_permutation", "max"),
            )
            .sort_values("run_id")
        )
        for column in ["mean_delta", "max_delta"]:
            perm_summary[column] = perm_summary[column].map(format_float)
        perm_lines.append("## Multimodal Block Permutation")
        perm_lines.append(markdown_table(perm_summary))

    note_lines = [f"- {note}" for note in notes] if notes else ["- No dataset reconciliation notes."]
    note_lines.append(f"- Reconciled labels used for this run: `{labels_used_path.as_posix()}`")

    inventory_counts = inventory_df["label_status"].value_counts(dropna=False).to_dict()

    return "\n".join(
        [
            "# Dual-XGBoost Multimodal Passive Ablation",
            "",
            "## Dataset Notes",
            *note_lines,
            f"- Inventory status counts: {inventory_counts}",
            "",
            "## Summary",
            markdown_table(report_summary),
            "",
            "## Required Answers",
            (
                "1. Does including multimodal/full-context passive features improve the passive dual-XGBoost model? "
                f"All-data LOPO: {passive_all_cmp}. Real-only LOPO: {passive_real_cmp}."
            ),
            (
                "2. Does it improve the combined blended model? "
                f"All-data LOPO: {combined_all_cmp}. Real-only LOPO: {combined_real_cmp}."
            ),
            (
                "3. Is the effect larger on real-only LOPO than on all-data LOPO? "
                f"Passive gain all-data={passive_gain_all:.2f}, passive gain real-only={passive_gain_real:.2f}; "
                f"combined gain all-data={combined_gain_all:.2f}, combined gain real-only={combined_gain_real:.2f}."
            ),
            (
                "4. Are multimodal/full-context passive features useful on their own, or only in combination with raw sensor features? "
                f"Multimodal-only passive all-data is {multimodal_only_call} versus full passive; "
                f"real-only multimodal-only passive MAE is {real_mm_only['passive_mae']:.2f} versus {real_full['passive_mae']:.2f} for full."
            ),
            (
                "5. Based on this ablation, is it worth investing in a late-fusion multimodal TCN next? "
                f"This result set {late_fusion_call}."
            ),
            "",
            *perm_lines,
            "",
            "## Interpretation",
            (
                "Full passive versus no-multimodal passive is the decision point for whether the current CLIP/CLAP-derived "
                "context block is helping. Multimodal-only is included to show whether the context block carries signal by itself "
                "or mostly complements raw sensor aggregates."
            ),
            (
                "The passive branch uses the same dual-XGBoost family and event branch contract as the existing baseline, "
                "with passive z-score columns included because the saved dual-XGBoost feature artifact currently includes them."
            ),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated dual-XGBoost passive multimodal ablations.")
    parser.add_argument("--data_dir", default="./output", help="Extracted session output directory")
    parser.add_argument("--labels_csv", default="./labels.csv", help="Path to labels.csv")
    parser.add_argument("--testdata_dir", default="./testdata", help="Path to raw testdata directory")
    parser.add_argument(
        "--results_dir",
        default="./results/dualxgb_multimodal_ablation",
        help="Directory for ablation outputs",
    )
    parser.add_argument(
        "--feature_artifact",
        default=PASSIVE_FEATURE_ARTIFACT,
        help="Existing dual-XGBoost passive feature artifact for z-score detection",
    )
    args = parser.parse_args()

    results_dir = Path(args.results_dir)
    feature_list_dir = results_dir / "feature_lists"
    ensure_dir(results_dir)
    ensure_dir(feature_list_dir)

    reconciled_labels_df, inventory_df, notes = reconcile_labels_with_inventory(args.labels_csv, args.testdata_dir)
    labels_used_path = results_dir / "labels_reconciled.csv"
    reconciled_labels_df.to_csv(labels_used_path, index=False)
    inventory_df.to_csv(results_dir / "testdata_inventory.csv", index=False)

    passive_df, passive_feature_cols, event_df = load_dual_xgb_session_data(args.data_dir, reconciled_labels_df)
    passive_sessions = set(passive_df["session_id"].tolist())
    if not reconciled_labels_df.empty:
        missing_outputs = sorted(set(reconciled_labels_df["session_id"]) - passive_sessions)
        for session_id in missing_outputs:
            notes.append(f"Excluded labeled session without extracted context output: {session_id}")
    if passive_df.empty:
        raise RuntimeError("No passive session aggregates could be constructed from the current dataset.")

    include_zscores = artifact_uses_zscores(args.feature_artifact)
    if include_zscores:
        passive_df = apply_participant_zscores(passive_df, passive_feature_cols)

    passive_df["participant_type"] = passive_df["participant_id"].map(participant_type_from_id)
    event_df["participant_type"] = event_df["participant_id"].map(participant_type_from_id)

    with (results_dir / "dataset_notes.txt").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(notes) + ("\n" if notes else ""))

    passive_variants = build_passive_feature_variants(passive_df, passive_feature_cols, include_zscores)
    event_feature_cols = build_event_feature_columns(event_df)

    all_summary_rows: list[dict] = []
    all_fold_rows: list[pd.DataFrame] = []
    all_participant_rows: list[pd.DataFrame] = []
    all_prediction_rows: list[pd.DataFrame] = []
    all_permutation_rows: list[pd.DataFrame] = []

    for view in build_view_specs(passive_df, event_df):
        event_mae, event_predictions, event_fold_metrics = run_event_view(view, event_feature_cols)
        view_counts = summarize_view_counts(view["passive_test"])

        for passive_variant_key, variant in passive_variants.items():
            if not variant["feature_cols"]:
                continue

            run_id = f"dualxgb_{passive_variant_key}_{view['key']}"
            feature_list_path = feature_list_dir / f"{run_id}_passive_features.txt"
            save_feature_list(feature_list_path, variant["feature_cols"])

            permutation_df = pd.DataFrame()
            if view["kind"] == "lopo":
                passive_mae, passive_predictions, passive_fold_metrics, permutation_df = run_lopo_xgb(
                    view["passive_test"],
                    variant["feature_cols"],
                    permutation_block_cols=(
                        variant["multimodal_feature_cols"] if passive_variant_key == "full_passive" else None
                    ),
                )
            else:
                passive_mae, passive_predictions, passive_fold_metrics = run_train_test_xgb(
                    view["passive_train"],
                    view["passive_test"],
                    variant["feature_cols"],
                )

            alpha = inverse_mae_alpha(passive_mae, event_mae)
            combined_predictions = combine_prediction_frames(passive_predictions, event_predictions, alpha)
            combined_metrics = compute_regression_metrics(
                combined_predictions["actual"].to_numpy(dtype=float),
                combined_predictions["combined_predicted"].to_numpy(dtype=float),
            )
            participant_metrics = summarize_participants(combined_predictions)
            fold_metrics = merge_fold_metrics(
                passive_fold_metrics,
                event_fold_metrics,
                combined_predictions,
                permutation_df,
            )

            combined_predictions.insert(0, "run_id", run_id)
            combined_predictions.insert(1, "passive_variant", passive_variant_key)
            combined_predictions.insert(2, "evaluation_view", view["key"])
            participant_metrics.insert(0, "run_id", run_id)
            participant_metrics.insert(1, "passive_variant", passive_variant_key)
            participant_metrics.insert(2, "evaluation_view", view["key"])
            fold_metrics.insert(0, "run_id", run_id)
            fold_metrics.insert(1, "passive_variant", passive_variant_key)
            fold_metrics.insert(2, "evaluation_view", view["key"])

            if not permutation_df.empty:
                permutation_df = permutation_df.copy()
                permutation_df.insert(0, "run_id", run_id)
                permutation_df.insert(1, "passive_variant", passive_variant_key)
                permutation_df.insert(2, "evaluation_view", view["key"])
                all_permutation_rows.append(permutation_df)

            train_counts = summarize_view_counts(view["passive_train"])
            test_counts = summarize_view_counts(view["passive_test"])
            all_summary_rows.append(
                {
                    "run_id": run_id,
                    "passive_variant": passive_variant_key,
                    "passive_variant_label": variant["label"],
                    "evaluation_view": view["key"],
                    "evaluation_view_label": view["label"],
                    "participant_count": view_counts["participant_count"],
                    "session_count": view_counts["session_count"],
                    "real_participant_count": view_counts["real_participant_count"],
                    "synthetic_participant_count": view_counts["synthetic_participant_count"],
                    "real_session_count": view_counts["real_session_count"],
                    "synthetic_session_count": view_counts["synthetic_session_count"],
                    "train_participant_count": train_counts["participant_count"],
                    "train_session_count": train_counts["session_count"],
                    "test_participant_count": test_counts["participant_count"],
                    "test_session_count": test_counts["session_count"],
                    "passive_feature_count": len(variant["feature_cols"]),
                    "multimodal_feature_count": len(variant["multimodal_feature_cols"]),
                    "base_multimodal_feature_count": len(MULTIMODAL_PASSIVE_BASE_FEATURES),
                    "passive_mae": passive_mae,
                    "event_mae": event_mae,
                    "combined_mae": combined_metrics["mae"],
                    "rmse": combined_metrics["rmse"],
                    "r2": combined_metrics["r2"],
                    "blend_alpha": alpha,
                    "feature_list_path": str(feature_list_path.as_posix()),
                }
            )
            all_fold_rows.append(fold_metrics)
            all_participant_rows.append(participant_metrics)
            all_prediction_rows.append(combined_predictions)

    summary_df = pd.DataFrame(all_summary_rows).sort_values(["evaluation_view", "passive_variant"]).reset_index(drop=True)
    fold_df = pd.concat(all_fold_rows, ignore_index=True) if all_fold_rows else pd.DataFrame()
    participant_df = pd.concat(all_participant_rows, ignore_index=True) if all_participant_rows else pd.DataFrame()
    prediction_df = pd.concat(all_prediction_rows, ignore_index=True) if all_prediction_rows else pd.DataFrame()
    permutation_df = pd.concat(all_permutation_rows, ignore_index=True) if all_permutation_rows else pd.DataFrame()

    summary_df.to_csv(results_dir / "experiment_summary.csv", index=False)
    fold_df.to_csv(results_dir / "fold_level_metrics.csv", index=False)
    participant_df.to_csv(results_dir / "participant_level_metrics.csv", index=False)
    prediction_df.to_csv(results_dir / "passive_predictions.csv", index=False)
    permutation_df.to_csv(results_dir / "multimodal_permutation.csv", index=False)

    report = build_report(summary_df, permutation_df, inventory_df, notes, labels_used_path)
    report_path = results_dir / "dualxgb_multimodal_ablation.md"
    with report_path.open("w", encoding="utf-8") as handle:
        handle.write(report)
        handle.write("\n")

    print(f"Saved summary to {results_dir / 'experiment_summary.csv'}")
    print(f"Saved fold metrics to {results_dir / 'fold_level_metrics.csv'}")
    print(f"Saved participant metrics to {results_dir / 'participant_level_metrics.csv'}")
    print(f"Saved predictions to {results_dir / 'passive_predictions.csv'}")
    print(f"Saved report to {report_path}")


if __name__ == "__main__":
    main()

