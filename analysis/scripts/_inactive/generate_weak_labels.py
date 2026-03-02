"""
Generate weak labels from Phase 1.1 context outputs.
Can be used to bootstrap Phase 3 training.
"""
import pandas as pd
import argparse
import os

def generate_weak_labels(context_csv_path, output_path):
    print(f"Generating weak labels from: {context_csv_path}")
    df = pd.read_csv(context_csv_path)
    
    # We expect columns like 'locomotion_conf', 'speech_frac', 'act_var'
    # from context_10s.csv (Phase 1.1)
    
    labels = []
    
    for _, row in df.iterrows():
        # Heuristics
        loco_conf = row.get('locomotion_conf', 0)
        speech = row.get('speech_frac', 0)
        var = row.get('act_var', 0)
        
        label = "unknown"
        
        # 1. Locomotion
        if loco_conf > 0.3:
            label = "locomotion"
        # 2. Social
        elif speech > 0.3:
            label = "social_interaction"
        # 3. Desk/Still
        elif var < 0.05 and speech < 0.1:
            label = "stationary_quiet"
        # 4. Hand Activity/Desk
        elif var > 0.1 and loco_conf < 0.1:
            label = "hand_activity"
            
        labels.append(label)
        
    df['weak_label'] = labels
    df.to_csv(output_path, index=False)
    print(f"Saved: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", required=True, help="Path to context_10s.csv")
    parser.add_argument("--output_csv", required=True, help="Path to output weak_labels.csv")
    args = parser.parse_args()
    
    generate_weak_labels(args.input_csv, args.output_csv)
