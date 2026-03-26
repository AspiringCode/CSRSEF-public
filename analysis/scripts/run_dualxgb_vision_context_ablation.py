"""
File: run_dualxgb_vision_context_ablation.py
Last edited: 2026-03-26
Description: Run an isolated dual-XGBoost ablation for the post-audio-disable vision context
"""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.scripts.dualxgb_ablation_utils import (
    apply_participant_zscores,
    build_event_feature_columns,
    combine_prediction_frames,
    compute_regression_metrics,
    inverse_mae_alpha,
    participant_type_from_id,
    reconcile_labels_with_inventory,
    run_lopo_xgb,
    run_train_test_xgb,
    summarize_fold_combined,
    summarize_participants,
)
from analysis.scripts.vision_context_ablation_utils import (
    AUDIO_LEFTOVER_BASE_FEATURES,
    STRICT_VISION_CONTEXT_BASE_FEATURES,
    VISION_CONTEXT_BASE_FEATURES,
    build_vision_feature_variants,
    discover_refresh_sessions,
    load_dual_xgb_data_with_embeddings,
    refresh_full_context_outputs,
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
    lines = [
        "| " + " | ".join(df.columns) + " |",
        "| " + " | ".join(["---"] * len(df.columns)) + " |",
    ]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(str(value) for value in row) + " |")
    return "\n".join(lines)


def summarize_view_counts(df: pd.DataFrame) -> dict[str, int]:
    participant_types = df["participant_type"].astype(str).map(participant_type_from_id)
    return {
        "participant_count": int(df["participant_id"].nunique()),
        "session_count": int(len(df)),
        "real_session_count": int((participant_types == "real").sum()),
        "synthetic_session_count": int((participant_types == "synthetic").sum()),
    }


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
    return combined_fold.sort_values(["fold", "participant_id"]).reset_index(drop=True)


def save_feature_list(path: Path, feature_cols: list[str]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        handle.write("\n".join(feature_cols))
        handle.write("\n")


def refreshed_schema_summary(experiment_output_dir: Path, refresh_df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    rows: list[dict] = []
    notes: list[str] = []
    for row in refresh_df[refresh_df["refresh_full_context"]].to_dict("records"):
        session_id = row["session_id"]
        context_path = experiment_output_dir / session_id / "context_30s.csv"
        has_vision_embedding = False
        has_embedding = False
        if context_path.exists():
            with context_path.open("r", newline="", encoding="utf-8") as handle:
                reader = csv.reader(handle)
                header = next(reader)
            has_vision_embedding = "vision_embedding_summary" in header
            has_embedding = "embedding_summary" in header
        schema_status = "no_context_output"
        if has_vision_embedding:
            schema_status = "vision_context_ready"
        elif has_embedding:
            schema_status = "embedding_only_or_stale"
        rows.append(
            {
                "session_id": session_id,
                "refresh_status": row.get("refresh_status", ""),
                "schema_status": schema_status,
                "has_embedding_summary": has_embedding,
                "has_vision_embedding_summary": has_vision_embedding,
            }
        )
        if schema_status != "vision_context_ready":
            notes.append(f"{session_id}: refreshed context_30s.csv schema status = {schema_status}.")
    return pd.DataFrame(rows), notes


def compare_direction(full_value: float, other_value: float, threshold: float = 0.5) -> str:
    delta = other_value - full_value
    if delta > threshold:
        return f"full_passive is better by {delta:.2f} MAE"
    if delta < -threshold:
        return f"full_passive is worse by {abs(delta):.2f} MAE"
    return f"roughly equal ({delta:.2f} MAE difference)"


def build_report(
    summary_df: pd.DataFrame,
    labels_used_path: Path,
    experiment_output_dir: Path,
    refresh_df: pd.DataFrame,
    refreshed_schema_df: pd.DataFrame,
    notes: list[str],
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
    all_no_vision = key.loc[("no_vision_context_passive", "all_lopo")]
    all_vision_only = key.loc[("vision_context_only_passive", "all_lopo")]
    real_full = key.loc[("full_passive", "real_lopo")]
    real_no_vision = key.loc[("no_vision_context_passive", "real_lopo")]
    real_vision_only = key.loc[("vision_context_only_passive", "real_lopo")]

    all_passive_cmp = compare_direction(all_full["passive_mae"], all_no_vision["passive_mae"])
    real_passive_cmp = compare_direction(real_full["passive_mae"], real_no_vision["passive_mae"])
    all_combined_cmp = compare_direction(all_full["combined_mae"], all_no_vision["combined_mae"])
    real_combined_cmp = compare_direction(real_full["combined_mae"], real_no_vision["combined_mae"])

    passive_gain_all = all_no_vision["passive_mae"] - all_full["passive_mae"]
    passive_gain_real = real_no_vision["passive_mae"] - real_full["passive_mae"]
    combined_gain_all = all_no_vision["combined_mae"] - all_full["combined_mae"]
    combined_gain_real = real_no_vision["combined_mae"] - real_full["combined_mae"]

    if real_full["combined_mae"] + 0.5 < real_no_vision["combined_mae"]:
        fusion_call = "strengthens the case for a future vision-aware fusion model"
    elif real_full["combined_mae"] > real_no_vision["combined_mae"] + 0.5:
        fusion_call = "weakens the case for a future vision-aware fusion model"
    else:
        fusion_call = "does not materially strengthen the case for vision-aware fusion yet"

    note_lines = [f"- {note}" for note in notes] if notes else ["- No extra notes."]
    ready_count = int((refreshed_schema_df["schema_status"] == "vision_context_ready").sum()) if not refreshed_schema_df.empty else 0
    refresh_count = int(len(refreshed_schema_df))
    note_lines.extend(
        [
            f"- Reconciled labels used for this run: `{labels_used_path.as_posix()}`",
            f"- Experiment passive data tree: `{experiment_output_dir.as_posix()}`",
            f"- Refreshed real sessions with confirmed vision-context schema: {ready_count} / {refresh_count}",
            f"- Vision-context group base fields: {VISION_CONTEXT_BASE_FEATURES}",
            f"- Audio-leftover fields excluded from no-vision and vision-only variants: {AUDIO_LEFTOVER_BASE_FEATURES}",
            f"- Strict vision-only base fields: {STRICT_VISION_CONTEXT_BASE_FEATURES}",
        ]
    )

    refresh_table = refreshed_schema_df.copy()
    if not refresh_table.empty:
        refresh_table["has_embedding_summary"] = refresh_table["has_embedding_summary"].astype(str)
        refresh_table["has_vision_embedding_summary"] = refresh_table["has_vision_embedding_summary"].astype(str)

    return "\n".join(
        [
            "# Dual-XGBoost Vision Context Ablation",
            "",
            "## Dataset Notes",
            *note_lines,
            "",
            "## Refreshed Full Sessions",
            markdown_table(refresh_table),
            "",
            "## Summary",
            markdown_table(report_summary),
            "",
            "## Required Answers",
            (
                "1. After microphone/audio-derived context is disabled, does the remaining CLIP-derived vision-context block "
                f"improve the passive dual-XGBoost model? All-data LOPO: {all_passive_cmp}. Real-only LOPO: {real_passive_cmp}."
            ),
            (
                "2. Does it improve the combined blended model? "
                f"All-data LOPO: {all_combined_cmp}. Real-only LOPO: {real_combined_cmp}."
            ),
            (
                "3. Is the effect larger on real-only LOPO than on all-data LOPO? "
                f"Passive gain all-data={passive_gain_all:.2f}, passive gain real-only={passive_gain_real:.2f}; "
                f"combined gain all-data={combined_gain_all:.2f}, combined gain real-only={combined_gain_real:.2f}."
            ),
            (
                "4. Are the remaining vision-context features useful on their own, or only in combination with raw sensor features? "
                f"Vision-context-only passive MAE is {all_vision_only['passive_mae']:.2f} on all-data LOPO and "
                f"{real_vision_only['passive_mae']:.2f} on real-only LOPO, versus {all_full['passive_mae']:.2f} and "
                f"{real_full['passive_mae']:.2f} for full_passive."
            ),
            (
                "5. Does this new ablation strengthen the case for eventually trying a vision-aware fusion model, or not? "
                f"This result set {fusion_call}."
            ),
            "",
            "## Interpretation",
            (
                "The earlier multimodal ablation was run on pre-change full-session outputs. This package first refreshes the "
                "video-capable labeled sessions through the updated context encoder into a separate experiment-only passive data tree."
            ),
            (
                "The event files are copied unchanged from the baseline output tree so only the passive branch changes here. "
                "Embedding summaries are expanded into numeric passive features for the ablation, and vision_embedding_summary is "
                "not duplicated when it is redundant with embedding_summary."
            ),
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the isolated dual-XGBoost vision-context ablation.")
    parser.add_argument("--data_dir", default="./output", help="Baseline extracted session output directory")
    parser.add_argument("--labels_csv", default="./labels.csv", help="Path to labels.csv")
    parser.add_argument("--testdata_dir", default="./testdata", help="Path to raw testdata directory")
    parser.add_argument(
        "--results_dir",
        default="./results/dualxgb_vision_context_ablation",
        help="Directory for experiment outputs",
    )
    parser.add_argument(
        "--feature_artifact",
        default=PASSIVE_FEATURE_ARTIFACT,
        help="Existing dual-XGBoost passive feature artifact for z-score detection",
    )
    parser.add_argument("--device", default="cpu", help="Device for context refresh")
    args = parser.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    results_dir = Path(args.results_dir)
    feature_list_dir = results_dir / "feature_lists"
    experiment_output_dir = results_dir / "experiment_output"
    ensure_dir(results_dir)
    ensure_dir(feature_list_dir)
    ensure_dir(experiment_output_dir)

    reconciled_labels_df, inventory_df, notes = reconcile_labels_with_inventory(args.labels_csv, args.testdata_dir)
    labels_used_path = results_dir / "labels_reconciled.csv"
    reconciled_labels_df.to_csv(labels_used_path, index=False)
    inventory_df.to_csv(results_dir / "testdata_inventory.csv", index=False)

    refresh_df = discover_refresh_sessions(reconciled_labels_df, args.testdata_dir)
    refreshed_status_df, refresh_notes = refresh_full_context_outputs(
        reconciled_labels_df,
        refresh_df,
        source_output_dir=args.data_dir,
        target_output_dir=str(experiment_output_dir),
        testdata_dir=args.testdata_dir,
        device=args.device,
    )
    notes.extend(refresh_notes)
    refreshed_status_df.to_csv(results_dir / "refresh_status.csv", index=False)

    refreshed_schema_df, schema_notes = refreshed_schema_summary(experiment_output_dir, refreshed_status_df)
    notes.extend(schema_notes)
    refreshed_schema_df.to_csv(results_dir / "refreshed_schema.csv", index=False)
    if refreshed_schema_df.empty or not refreshed_schema_df["has_vision_embedding_summary"].any():
        raise RuntimeError("The refreshed experiment output tree does not contain any vision_embedding_summary columns.")

    passive_df, passive_feature_cols, event_df, passive_notes = load_dual_xgb_data_with_embeddings(
        str(experiment_output_dir),
        reconciled_labels_df,
    )
    notes.extend(passive_notes)
    if passive_df.empty:
        raise RuntimeError("No passive session aggregates could be constructed from the vision-context experiment output tree.")

    include_zscores = artifact_uses_zscores(args.feature_artifact)
    if include_zscores:
        passive_df = apply_participant_zscores(passive_df, passive_feature_cols)
    passive_df["participant_type"] = passive_df["participant_id"].map(participant_type_from_id)
    event_df["participant_type"] = event_df["participant_id"].map(participant_type_from_id)

    passive_variants = build_vision_feature_variants(passive_df, passive_feature_cols, include_zscores)
    event_feature_cols = build_event_feature_columns(event_df)

    all_summary_rows: list[dict] = []
    all_fold_rows: list[pd.DataFrame] = []
    all_participant_rows: list[pd.DataFrame] = []
    all_prediction_rows: list[pd.DataFrame] = []

    for view in build_view_specs(passive_df, event_df):
        event_mae, event_predictions, event_fold_metrics = run_event_view(view, event_feature_cols)
        view_counts = summarize_view_counts(view["passive_test"])

        for passive_variant_key, variant in passive_variants.items():
            if not variant["feature_cols"]:
                continue

            run_id = f"dualxgb_{passive_variant_key}_{view['key']}"
            feature_list_path = feature_list_dir / f"{run_id}_passive_features.txt"
            save_feature_list(feature_list_path, variant["feature_cols"])

            if view["kind"] == "lopo":
                passive_mae, passive_predictions, passive_fold_metrics, _ = run_lopo_xgb(
                    view["passive_test"],
                    variant["feature_cols"],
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
            fold_metrics = merge_fold_metrics(passive_fold_metrics, event_fold_metrics, combined_predictions)

            combined_predictions.insert(0, "run_id", run_id)
            combined_predictions.insert(1, "passive_variant", passive_variant_key)
            combined_predictions.insert(2, "evaluation_view", view["key"])
            participant_metrics.insert(0, "run_id", run_id)
            participant_metrics.insert(1, "passive_variant", passive_variant_key)
            participant_metrics.insert(2, "evaluation_view", view["key"])
            fold_metrics.insert(0, "run_id", run_id)
            fold_metrics.insert(1, "passive_variant", passive_variant_key)
            fold_metrics.insert(2, "evaluation_view", view["key"])

            all_summary_rows.append(
                {
                    "run_id": run_id,
                    "passive_variant": passive_variant_key,
                    "passive_variant_label": variant["label"],
                    "group_note": variant["group_note"],
                    "evaluation_view": view["key"],
                    "evaluation_view_label": view["label"],
                    "participant_count": view_counts["participant_count"],
                    "session_count": view_counts["session_count"],
                    "real_session_count": view_counts["real_session_count"],
                    "synthetic_session_count": view_counts["synthetic_session_count"],
                    "passive_feature_count": len(variant["feature_cols"]),
                    "vision_feature_count": len(variant["vision_feature_cols"]),
                    "audio_leftover_feature_count": len(variant["audio_leftover_feature_cols"]),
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

    summary_df.to_csv(results_dir / "experiment_summary.csv", index=False)
    fold_df.to_csv(results_dir / "fold_level_metrics.csv", index=False)
    participant_df.to_csv(results_dir / "participant_level_metrics.csv", index=False)
    prediction_df.to_csv(results_dir / "passive_predictions.csv", index=False)
    with (results_dir / "dataset_notes.txt").open("w", encoding="utf-8") as handle:
        handle.write("\n".join(notes) + ("\n" if notes else ""))

    report = build_report(
        summary_df,
        labels_used_path,
        experiment_output_dir,
        refreshed_status_df,
        refreshed_schema_df,
        notes,
    )
    report_path = results_dir / "dualxgb_vision_context_ablation.md"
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

