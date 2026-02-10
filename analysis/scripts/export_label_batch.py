"""
Helper to export a batch of windows for manual labeling.
"""
import argparse
import os
import shutil
import pandas as pd

def export_batch(session_dir, context_csv, output_dir, k=100):
    os.makedirs(output_dir, exist_ok=True)
    df = pd.read_csv(context_csv)
    
    # Sample K rows (e.g. uncertain ones)
    sample = df.sample(min(k, len(df)))
    
    html = ["<html><body><h1>Labeling Batch</h1><form>"]
    
    for _, row in sample.iterrows():
        ts = int(row['t_start_ms'])
        
        # Copy frame if exists
        src_img = os.path.join(session_dir, "debug", f"frame_{ts}.jpg")
        dst_img = os.path.join(output_dir, f"frame_{ts}.jpg")
        if os.path.exists(src_img):
            shutil.copy(src_img, dst_img)
            html.append(f"<div><img src='frame_{ts}.jpg' width=200/><br/>")
            html.append(f"Time: {ts} | Pred: {row.get('env_label')} / {row.get('activity_bucket')}<br/>")
            html.append(f"Label: <input type='text' name='label_{ts}'/></div><hr/>")
            
    html.append("<input type='submit'></form></body></html>")
    
    with open(os.path.join(output_dir, "labeling.html"), "w") as f:
        f.write("\n".join(html))
        
    print(f"Exported labeling interface to {output_dir}/labeling.html")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session_dir", required=True)
    parser.add_argument("--context_csv", required=True)
    parser.add_argument("--output_dir", required=True)
    args = parser.parse_args()
    
    export_batch(args.session_dir, args.context_csv, args.output_dir)
