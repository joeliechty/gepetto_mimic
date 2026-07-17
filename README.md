# Gepetto Mimic

Library for mimicking hand poses from videos using the underactuated tendon-driven Gepetto hand.

## Requirements
* Python 3.10
* Intel RealSense Camera (or similar depth-capable hardware)
* A downloaded YOLO11 hand-pose `.pt` model

## Installation

We recommend installing this package in editable mode (`-e`) so that any modifications you make to the source code are immediately reflected without needing to reinstall. 

From the root directory of this repository, run:

```bash
pip install -e .