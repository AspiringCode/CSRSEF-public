"""
File: __main__.py
Last edited: 2026-03-26
Description: Command-line entry point for the context_encoder module.
"""

import argparse
import sys
from .pipeline import ContextPipeline
from .config import DEFAULT_CONFIG

def main():
    parser = argparse.ArgumentParser(description="Context Encoder for CSRSEF Glasses")
    parser.add_argument("--session_dir", type=str, required=True, help="Path to raw session directory")
    parser.add_argument("--output_dir", type=str, default=None, help="Output directory (default: inside session_dir)")
    parser.add_argument("--device", type=str, default="cpu", help="Device (cpu or cuda)")
    
    args = parser.parse_args()
    
    if not args.output_dir:
        args.output_dir = args.session_dir # Default to writing in-place
        
    print(f"Starting Context Encoder...")
    print(f"Session: {args.session_dir}")
    print(f"Output: {args.output_dir}")
    
    try:
        pipeline = ContextPipeline(output_dir=args.output_dir, device=args.device)
        pipeline.process_session(args.session_dir)
        print("Done.")
    except Exception as e:
        print(f"CRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()

