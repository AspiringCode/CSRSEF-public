"""
Run HeuristicPredictor (H1-H7) on all sessions from labels.csv.
Reads the extracted context_60s.csv features and maps them to the
feature names expected by HeuristicPredictor.
"""

import os
import sys
import pandas as pd

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from analysis.cognitive_predictor import HeuristicPredictor


def map_raw_to_heuristic_features(row: dict) -> dict:
    """
    Map the features from extract_raw_features.py to the names
    expected by HeuristicPredictor.predict().
    """
    features = {}

    # H1/H2: locomotion_conf is already named correctly
    features["locomotion_conf"] = row.get("locomotion_conf", 0.0)

    # H1: mean_p_speech — estimate from mic data
    features["mean_p_speech"] = row.get("est_speech_frac", 0.0)

    # H2: gait_stability_var is already named correctly
    features["gait_stability_var"] = row.get("gait_stability_var", 0.0)

    # H3: prompted task — not applicable for passive collection
    features["is_prompted_task"] = False

    # H4: quality proxies
    features["env_entropy"] = 0.0   # No context model ran
    features["act_entropy"] = 0.0
    features["audio_clipped"] = False
    features["camera_blocked"] = False
    features["imu_dropout"] = False
    features["physio_artifact"] = False

    # H5: habituation_index — no light cue data available
    # (leave unset so it uses None default)

    # H6: blink rate — no eye tracking data
    # Default 15.0 (normal) means it won't fire
    features["mean_blink_rate"] = 15.0  # No data, use normal default

    # H7: noise/outdoor
    features["noise_loud_pct"] = 0.0  # Can't determine without audio classification
    features["mean_p_indoor"] = 0.5   # Unknown

    return features


def main():
    output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "output")
    labels_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "labels.csv")

    output_dir = os.path.normpath(output_dir)
    labels_path = os.path.normpath(labels_path)

    labels = pd.read_csv(labels_path)
    predictor = HeuristicPredictor()

    print("=" * 80)
    print("HEURISTIC PREDICTOR (H1-H7) RESULTS")
    print("=" * 80)
    print()

    for _, row in labels.iterrows():
        sid = row["session_id"]
        actual_score = row["expresso_score_0_100"]

        ctx_path = os.path.join(output_dir, sid, "context_60s.csv")
        if not os.path.exists(ctx_path):
            print(f"[{sid}] SKIP — no context_60s.csv")
            continue

        ctx_df = pd.read_csv(ctx_path)
        raw_features = ctx_df.iloc[0].to_dict()
        heuristic_features = map_raw_to_heuristic_features(raw_features)

        result = predictor.predict(heuristic_features)

        print(f"Session: {sid}")
        print(f"  Actual MoCA Score:      {actual_score}")
        print(f"  Heuristic Score:        {result.expresso_score}")
        print(f"  Confidence:             {result.confidence}")
        print(f"  Heuristics Fired:       {result.heuristics_fired if result.heuristics_fired else 'None'}")
        print(f"  Explanation:            {result.explanation}")
        print(f"  Quality Flags:          {result.quality_flags}")
        print()

        # Show key input features
        print(f"  Key Feature Values:")
        print(f"    locomotion_conf:      {heuristic_features['locomotion_conf']:.3f}")
        print(f"    mean_p_speech:        {heuristic_features['mean_p_speech']:.3f}")
        print(f"    gait_stability_var:   {heuristic_features['gait_stability_var']:.3f}")
        print()
        print("-" * 80)
        print()


if __name__ == "__main__":
    main()
