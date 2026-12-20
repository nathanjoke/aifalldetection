"""
AI Fall Detection System - launcher

    python run.py                          # web dashboard (backend :8000 + frontend :5173)
    python run.py --source demo            # synthetic fall demo, live window
    python run.py --source 0               # webcam
    python run.py --source video.mp4       # your own video
"""

import argparse
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(
        description="AI Fall Detection System. With no --source, opens the web dashboard."
    )
    parser.add_argument("--source", type=str, default=None,
                        help="Run the pipeline directly: 'demo', a webcam index ('0'), or a video file")
    parser.add_argument("--save", type=str, default="fall_detection_output.mp4",
                        help="Where to save the annotated output video ('' to skip)")
    parser.add_argument("--no-show", action="store_true", help="Do not open the live OpenCV window")
    parser.add_argument("--conf", type=float, default=0.35, help="Pose detection confidence threshold")
    parser.add_argument("--device", type=str, default=None, help="'cpu' or 'cuda' (default: auto)")
    parser.add_argument("--no-ml", action="store_true", help="Use the state machine only, without the MLP")
    args = parser.parse_args()

    if args.source is None:
        web_launcher = os.path.join(HERE, "web", "run.py")
        try:
            sys.exit(subprocess.call([sys.executable, web_launcher]))
        except KeyboardInterrupt:
            sys.exit(0)

    sys.path.insert(0, HERE)
    from fall_detection_all_in_one import run_pipeline

    run_pipeline(
        source=args.source,
        save_path=args.save or None,
        show=not args.no_show,
        conf=args.conf,
        device=args.device,
        use_ml=not args.no_ml,
    )


if __name__ == "__main__":
    main()
