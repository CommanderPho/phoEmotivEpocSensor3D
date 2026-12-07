"""Standalone demo for Headset3DDebugWidget + live LSL Epoc X Motion.

Requires:
  - visualization extras: ``uv sync --all-extras``
  - a live LSL stream named ``Epoc X Motion`` (e.g. from emotiv-lsl)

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
    win.setWindowTitle('Epoc X Headset3DDebugWidget')
    widget = Headset3DDebugWidget()
    win.setCentralWidget(widget)
    win.resize(640, 720)
    win.show()
    widget.start_lsl(stream_name='Epoc X Motion', timeout_s=3.0)
    return app.exec()


if __name__ == '__main__':
    raise SystemExit(main())
