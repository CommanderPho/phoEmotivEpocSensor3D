"""Standalone demo for Headset3DDebugWidget + live LSL Motion and eQuality.

Requires:
  - visualization extras: ``uv sync --all-extras``
  - live LSL streams:
      - ``Epoc X Motion`` (Q0–Q3 orientation)
      - ``Epoc X eQuality`` (14× contact-quality channels)
    e.g. from emotiv-lsl or emotiv-rs-recorder

Run from the package root:

  uv run python EXAMPLES/example_headset_3d_debug_lsl.py
"""
from __future__ import annotations

import sys

from qtpy import QtWidgets

from phoemotivepocsensor3d import Headset3DDebugWidget


def main() -> int:
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    win = QtWidgets.QMainWindow()
    win.setWindowTitle('Epoc X Headset3DDebugWidget (Motion + Quality)')
    widget = Headset3DDebugWidget()
    win.setCentralWidget(widget)
    win.resize(720, 780)
    win.show()
    widget.start_lsl(stream_name='Epoc X Motion', timeout_s=3.0)
    widget.start_quality_lsl(stream_name='Epoc X eQuality', timeout_s=3.0)
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
