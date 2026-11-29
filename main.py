#!/usr/bin/env python3
"""Start Purrari Face-Based Emotion Detection.

    python3 main.py                       # load the weights found in models/
    python3 main.py --weights my_best.pt  # load other weights
    python3 main.py --camera 1            # use the second camera in the Live tab
"""

import argparse

from purrari import __version__, config


def main() -> None:
    parser = argparse.ArgumentParser(description=config.APP_NAME)
    parser.add_argument("--weights", help="model weights to load (default: the file in models/)")
    parser.add_argument("--camera", help="camera number, or a video file or stream address, for the Live tab")
    parser.add_argument("--version", action="version", version=f"{config.APP_NAME} {__version__}")
    args = parser.parse_args()

    from purrari.app import PurrariApp  # imported late so --help and --version are instant

    camera = int(args.camera) if args.camera and args.camera.isdigit() else args.camera
    PurrariApp(weights=args.weights, camera=camera).mainloop()


if __name__ == "__main__":
    main()
