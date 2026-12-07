"""Live Epoc X headset 3D orientation debug widget driven by MOTION quaternions (Q0–Q3).

Orientation math matches reverse-engineered EmotivPRO / Cortex ``mot`` conventions:
unit quaternion ``(w,x,y,z)=(Q0,Q1,Q2,Q3)``, optional zero via ``q_rel = q_ref^{-1} ⊗ q``.
"""
from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

logger = logging.getLogger(__name__)

DEFAULT_MESH_PATH = Path(__file__).resolve().parent / 'Resources' / 'meshes' / 'CompleteEmotivEpocEEG.glb'
DEFAULT_LSL_STREAM_NAME = 'Epoc X Motion'
MOTION_QUAT_CHANNELS = ('Q0', 'Q1', 'Q2', 'Q3')
MOTION_CHANNEL_NAMES = ('Q0', 'Q1', 'Q2', 'Q3', 'AccX', 'AccY', 'AccZ', 'MagX', 'MagY', 'MagZ')

# World-frame reference axes used while calibrating mesh authoring frame.
# Align headset: right-ear → Right (+X), nose → Forward (+Y), crown → Up (+Z).
REF_AXIS_SPECS: Tuple[Tuple[str, Tuple[float, float, float], str], ...] = (
    ('Right', (1.0, 0.0, 0.0), '#e74c3c'),
    ('Forward', (0.0, 1.0, 0.0), '#2ecc71'),
    ('Up', (0.0, 0.0, 1.0), '#3498db'),
)

# Authoring-frame ↔ IMU-frame correction. Tune without changing quaternion math.
# MESH_BASE_ROTATION = np.eye(4, dtype=float)
MESH_BASE_ROTATION = np.array([
    [1, -1.2246468e-16, -1.2246468e-16, 0],
    [-1.2246468e-16, -1, 1.4997598e-32, 0],
    [-1.2246468e-16, 0, -1, 0],
    [0, 0, 0, 1]
], dtype=float)


try:
    import qtpy
    import vtkmodules.qt as _vtk_qt
    if getattr(_vtk_qt, 'PyQtImpl', None) is None and getattr(qtpy, 'API_NAME', None):
        _vtk_qt.PyQtImpl = qtpy.API_NAME
    import pyvista as pv
    from pyvistaqt import QtInteractor
    PYVISTA_AVAILABLE = True
except ImportError:
    pv = None  # type: ignore[assignment,misc]
    QtInteractor = None  # type: ignore[assignment,misc]
    PYVISTA_AVAILABLE = False

try:
    from phopymnehelper.motion_data import MotionData as _MotionData
except Exception:  # pragma: no cover
    _MotionData = None  # type: ignore[assignment,misc]

try:
    import pylsl
    PYLSL_AVAILABLE = True
except ImportError:
    pylsl = None  # type: ignore[assignment]
    PYLSL_AVAILABLE = False


def quat_conj(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float).ravel()[:4]
    return np.array([w, -x, -y, -z], dtype=float)


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = np.asarray(a, dtype=float).ravel()[:4]
    bw, bx, by, bz = np.asarray(b, dtype=float).ravel()[:4]
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dtype=float)


def quaternion_to_rot_matrix(q: Sequence[float]) -> np.ndarray:
    if _MotionData is not None:
        return np.asarray(_MotionData.quaternion_to_rot_matrix(q), dtype=float)
    w, x, y, z = np.asarray(q, dtype=float).ravel()[:4]
    return np.array([
        [1 - 2 * (y ** 2 + z ** 2), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x ** 2 + z ** 2), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x ** 2 + y ** 2)],
    ], dtype=float)


def normalize_quat(q: Sequence[float]) -> np.ndarray:
    q = np.asarray(q, dtype=float).ravel()[:4].copy()
    n = float(np.linalg.norm(q))
    if n <= 0.0 or not np.isfinite(n):
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
    return q / n


def euler_zyx_deg_to_rot_matrix(yaw_deg: float, pitch_deg: float, roll_deg: float) -> np.ndarray:
    """Intrinsic ZYX (yaw→pitch→roll) rotation matrix."""
    yaw, pitch, roll = np.deg2rad([yaw_deg, pitch_deg, roll_deg])
    cz, sz = np.cos(yaw), np.sin(yaw)
    cy, sy = np.cos(pitch), np.sin(pitch)
    cx, sx = np.cos(roll), np.sin(roll)
    rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=float)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=float)
    return rz @ ry @ rx


def rot_matrix_to_euler_zyx_deg(rot: np.ndarray) -> Tuple[float, float, float]:
    """Extract intrinsic ZYX Euler degrees from a 3×3 rotation matrix."""
    r = np.asarray(rot, dtype=float).reshape(3, 3)
    sy = float(-r[2, 0])
    sy = float(np.clip(sy, -1.0, 1.0))
    pitch = float(np.arcsin(sy))
    if abs(sy) < 0.999999:
        yaw = float(np.arctan2(r[1, 0], r[0, 0]))
        roll = float(np.arctan2(r[2, 1], r[2, 2]))
    else:
        yaw = float(np.arctan2(-r[0, 1], r[1, 1]))
        roll = 0.0
    return float(np.rad2deg(yaw)), float(np.rad2deg(pitch)), float(np.rad2deg(roll))


def default_epoc_mesh_path() -> Path:
    return DEFAULT_MESH_PATH


def _unwrap_leaf(block):
    while isinstance(block, pv.MultiBlock):
        if block.n_blocks == 0:
            return None
        block = block[0]
    return block


def _iter_leaf_meshes(mesh):
    if isinstance(mesh, pv.MultiBlock):
        for i in range(mesh.n_blocks):
            child = mesh[i]
            if child is None:
                continue
            yield from _iter_leaf_meshes(child)
        return
    leaf = _unwrap_leaf(mesh)
    if leaf is not None and hasattr(leaf, 'points') and leaf.n_points > 0:
        yield leaf


def _validate_mesh_file_header(path: Path) -> None:
    """Reject common mis-exports before VTK's opaque GLTF parse errors."""
    header = path.read_bytes()[:16]
    if header.startswith(b'glTF') or header.startswith(b'{'):
        return
    if header.startswith(b'Nomad Sculpt'):
        raise RuntimeError(
            f'{path.name} is a Nomad Sculpt native (.nom) file renamed/saved as .glb. '
            f'In Nomad: File → Export → glTF Binary (.glb), then replace this path. '
            f'Restore the tracked asset with: uv run dvc checkout '
            f'src/phoemotivepocsensor3d/Resources/meshes/CompleteEmotivEpocEEG.glb.dvc --force'
        )
    raise RuntimeError(
        f'{path.name} is not a glTF/GLB file (header={header[:12]!r}). '
        f'Export a real .glb or restore via DVC checkout of CompleteEmotivEpocEEG.glb.dvc'
    )


def load_headset_polydata(model_path: Optional[Union[str, Path]] = None) -> 'pv.PolyData':
    if not PYVISTA_AVAILABLE:
        raise RuntimeError('pyvista is required to load the headset mesh')
    path = Path(model_path).expanduser().resolve() if model_path is not None else default_epoc_mesh_path()
    if not path.exists():
        raise FileNotFoundError(f'Model file not found: {path}')
    _validate_mesh_file_header(path)
    raw = pv.read(str(path))
    leaves = list(_iter_leaf_meshes(raw))
    if not leaves:
        raise RuntimeError(f'No mesh geometry found in: {path}')
    if len(leaves) == 1:
        combined = leaves[0].copy(deep=True)
    else:
        combined = leaves[0].copy(deep=True)
        for leaf in leaves[1:]:
            combined = combined.merge(leaf)
    try:
        combined = combined.compute_normals(point_normals=True, cell_normals=False, consistent_normals=True)
    except Exception:
        pass
    return combined


def _sample_to_quat(sample: Union[Mapping[str, float], Sequence[float], np.ndarray]) -> np.ndarray:
    if isinstance(sample, Mapping):
        missing = [name for name in MOTION_QUAT_CHANNELS if name not in sample]
        if missing:
            raise KeyError(f'Motion sample missing quaternion channels: {missing}')
        return normalize_quat([sample['Q0'], sample['Q1'], sample['Q2'], sample['Q3']])
    arr = np.asarray(sample, dtype=float).ravel()
    if arr.size < 4:
        raise ValueError(f'Motion sample needs at least 4 values (Q0–Q3), got {arr.size}')
    return normalize_quat(arr[:4])


class Headset3DDebugWidget(QtWidgets.QWidget):
    """Qt/PyVista Epoc X headset preview oriented from MOTION stream quaternions."""

    orientationChanged = QtCore.Signal(object)  # np.ndarray [w,x,y,z] relative quat
    meshBaseChanged = QtCore.Signal(object)  # np.ndarray 4x4 MESH_BASE_ROTATION

    _DEFAULT_WIDTH = 520
    _DEFAULT_HEIGHT = 640
    _LSL_POLL_MS = 33
    _CALIB_STEP_DEG = 5.0

    def __init__(self, model_path: Optional[Union[str, Path]] = None, mesh_opacity: float = 0.95, mesh_base_rotation: Optional[np.ndarray] = None, parent=None):
        super().__init__(parent)
        self._model_path = Path(model_path).expanduser().resolve() if model_path is not None else default_epoc_mesh_path()
        self._mesh_opacity = float(mesh_opacity)
        self._mesh_base = np.asarray(mesh_base_rotation if mesh_base_rotation is not None else MESH_BASE_ROTATION, dtype=float).reshape(4, 4).copy()
        self._q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self._q_ref = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self._last_sample_mono: Optional[float] = None
        self._headset_mesh = None
        self._mesh_actor = None
        self._plotter = None
        self._init_error: Optional[str] = None
        self._lsl_inlet = None
        self._lsl_quat_indices: Optional[Dict[str, int]] = None
        self._lsl_stream_name = DEFAULT_LSL_STREAM_NAME
        self._lsl_timer = QtCore.QTimer(self)
        self._lsl_timer.setInterval(self._LSL_POLL_MS)
        self._lsl_timer.timeout.connect(self._poll_lsl)
        self._calibrate_mode = False
        self._calib_yaw, self._calib_pitch, self._calib_roll = rot_matrix_to_euler_zyx_deg(self._mesh_base[:3, :3])
        self._ref_actors: List = []
        self._ref_label_actors: List = []
        self._updating_calib_spins = False

        self._root = QtWidgets.QVBoxLayout(self)
        self._root.setContentsMargins(4, 4, 4, 4)
        self._root.setSpacing(4)

        controls = QtWidgets.QHBoxLayout()
        self._btn_zero = QtWidgets.QPushButton('Zero')
        self._btn_clear_zero = QtWidgets.QPushButton('Clear Zero')
        self._btn_lsl = QtWidgets.QPushButton('Connect LSL')
        self._btn_calibrate = QtWidgets.QPushButton('Calibrate to Mesh')
        self._btn_calibrate.setCheckable(True)
        self._btn_zero.clicked.connect(self.zero_orientation)
        self._btn_clear_zero.clicked.connect(self.clear_zero)
        self._btn_lsl.clicked.connect(self._toggle_lsl)
        self._btn_calibrate.toggled.connect(self._on_calibrate_toggled)
        controls.addWidget(self._btn_zero)
        controls.addWidget(self._btn_clear_zero)
        controls.addWidget(self._btn_lsl)
        controls.addWidget(self._btn_calibrate)
        controls.addStretch(1)
        self._root.addLayout(controls)

        self._calib_panel = self._build_calibrate_panel()
        self._calib_panel.setVisible(False)
        self._root.addWidget(self._calib_panel)

        self._status = QtWidgets.QLabel('Idle — push MOTION samples or Connect LSL')
        self._status.setWordWrap(True)
        self._root.addWidget(self._status)

        self._placeholder = QtWidgets.QLabel('Initializing 3D headset view…')
        self._placeholder.setAlignment(QtCore.Qt.AlignCenter)
        self._root.addWidget(self._placeholder, stretch=1)

        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self.setMinimumSize(320, 320)
        QtCore.QTimer.singleShot(0, self._ensure_plotter)


    def sizeHint(self) -> QtCore.QSize:  # noqa: N802
        return QtCore.QSize(self._DEFAULT_WIDTH, self._DEFAULT_HEIGHT)


    def _build_calibrate_panel(self) -> QtWidgets.QWidget:
        panel = QtWidgets.QGroupBox('Calibrate to mesh (LSL disconnected — align headset to Right / Forward / Up)')
        layout = QtWidgets.QVBoxLayout(panel)
        hint = QtWidgets.QLabel('Rotate the mesh until right-ear→Right (red), nose→Forward (green), crown→Up (blue). Then Copy / Apply.')
        hint.setWordWrap(True)
        layout.addWidget(hint)

        spin_row = QtWidgets.QHBoxLayout()
        self._spin_yaw = QtWidgets.QDoubleSpinBox()
        self._spin_pitch = QtWidgets.QDoubleSpinBox()
        self._spin_roll = QtWidgets.QDoubleSpinBox()
        for spin, label in ((self._spin_yaw, 'Yaw Z'), (self._spin_pitch, 'Pitch Y'), (self._spin_roll, 'Roll X')):
            spin.setRange(-180.0, 180.0)
            spin.setSingleStep(self._CALIB_STEP_DEG)
            spin.setDecimals(1)
            spin.setSuffix('°')
            spin.valueChanged.connect(self._on_calib_spin_changed)
            spin_row.addWidget(QtWidgets.QLabel(label))
            spin_row.addWidget(spin)
        layout.addLayout(spin_row)

        nudge = QtWidgets.QHBoxLayout()
        for axis, sign, text in (
            ('yaw', -1, 'Yaw−'), ('yaw', 1, 'Yaw+'),
            ('pitch', -1, 'Pitch−'), ('pitch', 1, 'Pitch+'),
            ('roll', -1, 'Roll−'), ('roll', 1, 'Roll+'),
        ):
            btn = QtWidgets.QPushButton(text)
            btn.clicked.connect(lambda _checked=False, a=axis, s=sign: self._nudge_calib_axis(a, s))
            nudge.addWidget(btn)
        layout.addLayout(nudge)

        actions = QtWidgets.QHBoxLayout()
        self._btn_calib_reset = QtWidgets.QPushButton('Reset Base')
        self._btn_calib_copy = QtWidgets.QPushButton('Copy Matrix')
        self._btn_calib_done = QtWidgets.QPushButton('Done')
        self._btn_calib_reset.clicked.connect(self.reset_mesh_base)
        self._btn_calib_copy.clicked.connect(self.copy_mesh_base_to_clipboard)
        self._btn_calib_done.clicked.connect(lambda: self._btn_calibrate.setChecked(False))
        actions.addWidget(self._btn_calib_reset)
        actions.addWidget(self._btn_calib_copy)
        actions.addWidget(self._btn_calib_done)
        actions.addStretch(1)
        layout.addLayout(actions)
        return panel


    def current_quaternion(self) -> np.ndarray:
        return self._q.copy()


    def relative_quaternion(self) -> np.ndarray:
        return normalize_quat(quat_mul(quat_conj(self._q_ref), self._q))


    def mesh_base_rotation(self) -> np.ndarray:
        return self._mesh_base.copy()


    def set_mesh_base_rotation(self, matrix: np.ndarray) -> None:
        self._mesh_base = np.asarray(matrix, dtype=float).reshape(4, 4).copy()
        self._calib_yaw, self._calib_pitch, self._calib_roll = rot_matrix_to_euler_zyx_deg(self._mesh_base[:3, :3])
        self._sync_calib_spins()
        self._apply_orientation()
        self._update_status()
        self.meshBaseChanged.emit(self.mesh_base_rotation())


    def reset_mesh_base(self) -> None:
        self.set_mesh_base_rotation(np.eye(4, dtype=float))


    def copy_mesh_base_to_clipboard(self) -> None:
        rows = ',\n'.join('    [' + ', '.join(f'{v:.8g}' for v in row) + ']' for row in self._mesh_base)
        text = f'MESH_BASE_ROTATION = np.array([\n{rows}\n], dtype=float)'
        clipboard = QtGui.QGuiApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self._status.setText(f'Copied MESH_BASE_ROTATION to clipboard ({text.count(chr(10))+1} lines)')
        logger.info('MESH_BASE_ROTATION:\n%s', text)


    def enter_calibrate_mode(self) -> None:
        if self._calibrate_mode:
            return
        self._ensure_plotter()
        if self._plotter is None:
            return
        self.stop_lsl()
        self.clear_zero()
        self._q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self._calibrate_mode = True
        self._calib_yaw, self._calib_pitch, self._calib_roll = rot_matrix_to_euler_zyx_deg(self._mesh_base[:3, :3])
        self._sync_calib_spins()
        self._calib_panel.setVisible(True)
        self._btn_lsl.setEnabled(False)
        self._btn_zero.setEnabled(False)
        self._btn_clear_zero.setEnabled(False)
        if not self._btn_calibrate.isChecked():
            self._btn_calibrate.blockSignals(True)
            self._btn_calibrate.setChecked(True)
            self._btn_calibrate.blockSignals(False)
        self._btn_calibrate.setText('Exit Calibrate')
        self._show_reference_axes()
        self._apply_orientation()
        self._update_status()


    def exit_calibrate_mode(self) -> None:
        if not self._calibrate_mode:
            return
        self._calibrate_mode = False
        self._calib_panel.setVisible(False)
        self._btn_lsl.setEnabled(True)
        self._btn_zero.setEnabled(True)
        self._btn_clear_zero.setEnabled(True)
        if self._btn_calibrate.isChecked():
            self._btn_calibrate.blockSignals(True)
            self._btn_calibrate.setChecked(False)
            self._btn_calibrate.blockSignals(False)
        self._btn_calibrate.setText('Calibrate to Mesh')
        self._hide_reference_axes()
        self._apply_orientation()
        self._update_status()


    def set_quaternion(self, q0: float, q1: float, q2: float, q3: float) -> None:
        self.set_motion_sample((q0, q1, q2, q3))


    def set_motion_sample(self, sample: Union[Mapping[str, float], Sequence[float], np.ndarray]) -> None:
        if self._calibrate_mode:
            return
        self._ensure_plotter()
        self._q = _sample_to_quat(sample)
        self._last_sample_mono = time.monotonic()
        self._apply_orientation()
        self._update_status()
        self.orientationChanged.emit(self.relative_quaternion())


    def zero_orientation(self) -> None:
        if self._calibrate_mode:
            return
        self._q_ref = self._q.copy()
        self._apply_orientation()
        self._update_status()
        self.orientationChanged.emit(self.relative_quaternion())


    def clear_zero(self) -> None:
        self._q_ref = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self._apply_orientation()
        self._update_status()
        self.orientationChanged.emit(self.relative_quaternion())


    def start_lsl(self, stream_name: str = DEFAULT_LSL_STREAM_NAME, timeout_s: float = 3.0) -> bool:
        if self._calibrate_mode:
            self._status.setText('Exit calibrate mode before connecting LSL')
            return False
        self.stop_lsl()
        if not PYLSL_AVAILABLE:
            self._status.setText('pylsl is not installed')
            return False
        self._lsl_stream_name = str(stream_name)
        try:
            streams = pylsl.resolve_byprop('name', self._lsl_stream_name, timeout=float(timeout_s))
            if not streams:
                streams = pylsl.resolve_streams(wait_time=min(1.0, float(timeout_s)))
                streams = [s for s in streams if s.name() == self._lsl_stream_name]
            if not streams:
                self._status.setText(f'No LSL stream named "{self._lsl_stream_name}"')
                self._btn_lsl.setText('Connect LSL')
                return False
            info = streams[0]
            inlet = pylsl.StreamInlet(info, max_buflen=1, processing_flags=pylsl.proc_clocksync)
            quat_indices = self._resolve_quat_channel_indices(info)
            if quat_indices is None:
                self._status.setText(f'Stream "{info.name()}" has no Q0–Q3 channels')
                return False
            self._lsl_inlet = inlet
            self._lsl_quat_indices = quat_indices
            self._lsl_timer.start()
            self._btn_lsl.setText('Disconnect LSL')
            self._status.setText(f'Connected: {info.name()} ({info.type()}) @ {info.nominal_srate():g} Hz')
            return True
        except Exception as exc:
            logger.exception('Failed to start LSL motion inlet')
            self._status.setText(f'LSL connect failed: {exc}')
            self._btn_lsl.setText('Connect LSL')
            self.stop_lsl()
            return False


    def stop_lsl(self) -> None:
        self._lsl_timer.stop()
        self._lsl_inlet = None
        self._lsl_quat_indices = None
        self._btn_lsl.setText('Connect LSL')


    def closeEvent(self, event) -> None:  # noqa: N802
        self.exit_calibrate_mode()
        self.stop_lsl()
        if self._plotter is not None:
            try:
                self._plotter.close()
            except Exception:
                pass
            self._plotter = None
        super().closeEvent(event)


    def _toggle_lsl(self) -> None:
        if self._calibrate_mode:
            self._status.setText('Exit calibrate mode before connecting LSL')
            return
        if self._lsl_inlet is not None:
            self.stop_lsl()
            self._update_status()
            return
        self.start_lsl(stream_name=self._lsl_stream_name)


    def _on_calibrate_toggled(self, checked: bool) -> None:
        if checked:
            self.enter_calibrate_mode()
        else:
            self.exit_calibrate_mode()


    def _sync_calib_spins(self) -> None:
        self._updating_calib_spins = True
        try:
            self._spin_yaw.setValue(self._calib_yaw)
            self._spin_pitch.setValue(self._calib_pitch)
            self._spin_roll.setValue(self._calib_roll)
        finally:
            self._updating_calib_spins = False


    def _on_calib_spin_changed(self, _value: float = 0.0) -> None:
        if self._updating_calib_spins or not self._calibrate_mode:
            return
        self._calib_yaw = float(self._spin_yaw.value())
        self._calib_pitch = float(self._spin_pitch.value())
        self._calib_roll = float(self._spin_roll.value())
        self._rebuild_mesh_base_from_calib_euler()


    def _nudge_calib_axis(self, axis: str, sign: int) -> None:
        step = self._CALIB_STEP_DEG * float(sign)
        if axis == 'yaw':
            self._calib_yaw = ((self._calib_yaw + step + 180.0) % 360.0) - 180.0
        elif axis == 'pitch':
            self._calib_pitch = float(np.clip(self._calib_pitch + step, -180.0, 180.0))
        else:
            self._calib_roll = ((self._calib_roll + step + 180.0) % 360.0) - 180.0
        self._sync_calib_spins()
        self._rebuild_mesh_base_from_calib_euler()


    def _rebuild_mesh_base_from_calib_euler(self) -> None:
        r = euler_zyx_deg_to_rot_matrix(self._calib_yaw, self._calib_pitch, self._calib_roll)
        self._mesh_base = np.eye(4, dtype=float)
        self._mesh_base[:3, :3] = r
        self._apply_orientation()
        self._update_status()
        self.meshBaseChanged.emit(self.mesh_base_rotation())


    def _axis_length(self) -> float:
        if self._headset_mesh is None:
            return 0.12
        try:
            xmin, xmax, ymin, ymax, zmin, zmax = self._headset_mesh.bounds
            diag = float(np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin]))
            return max(0.05, 0.55 * diag)
        except Exception:
            return 0.12


    def _show_reference_axes(self) -> None:
        self._hide_reference_axes()
        if self._plotter is None or not PYVISTA_AVAILABLE:
            return
        length = self._axis_length()
        origin = np.zeros(3, dtype=float)
        tip_positions = []
        tip_labels = []
        for name, direction, color in REF_AXIS_SPECS:
            direction = np.asarray(direction, dtype=float)
            arrow = pv.Arrow(start=origin, direction=direction, tip_length=0.2, tip_radius=0.06, shaft_radius=0.02, scale=length)
            actor = self._plotter.add_mesh(arrow, color=color, name=f'ref_axis_{name}', reset_camera=False)
            self._ref_actors.append(actor)
            tip_positions.append(origin + direction * length * 1.05)
            tip_labels.append(name)
        try:
            labels = self._plotter.add_point_labels(np.asarray(tip_positions), tip_labels, font_size=14, text_color='white', point_size=0, shape_opacity=0.0, always_visible=True, name='ref_axis_labels')
            self._ref_label_actors.append(labels)
        except Exception as exc:
            logger.warning('Could not add reference axis labels: %s', exc)
        self._plotter.render()


    def _hide_reference_axes(self) -> None:
        if self._plotter is None:
            self._ref_actors = []
            self._ref_label_actors = []
            return
        for actor in self._ref_actors + self._ref_label_actors:
            try:
                self._plotter.remove_actor(actor)
            except Exception:
                pass
        for name, _direction, _color in REF_AXIS_SPECS:
            try:
                self._plotter.remove_actor(f'ref_axis_{name}')
            except Exception:
                pass
        try:
            self._plotter.remove_actor('ref_axis_labels')
        except Exception:
            pass
        self._ref_actors = []
        self._ref_label_actors = []
        self._plotter.render()


    def _resolve_quat_channel_indices(self, info) -> Optional[Dict[str, int]]:
        ch = info.desc().child('channels').child('channel')
        name_to_ix: Dict[str, int] = {}
        for ix in range(info.channel_count()):
            label = (ch.child_value('label') or ch.child_value('name') or '').strip()
            if label:
                name_to_ix[label] = ix
            ch = ch.next_sibling()
        if all(name in name_to_ix for name in MOTION_QUAT_CHANNELS):
            return {name: name_to_ix[name] for name in MOTION_QUAT_CHANNELS}
        # Cortex / CSV-style uppercase Acc/Mag sometimes paired with Q*
        upper = {k.upper(): v for k, v in name_to_ix.items()}
        if all(name in upper for name in MOTION_QUAT_CHANNELS):
            return {name: upper[name] for name in MOTION_QUAT_CHANNELS}
        if info.channel_count() >= 4:
            return {name: ix for ix, name in enumerate(MOTION_QUAT_CHANNELS)}
        return None


    def _poll_lsl(self) -> None:
        if self._lsl_inlet is None or self._lsl_quat_indices is None:
            return
        try:
            sample, _ts = self._lsl_inlet.pull_sample(timeout=0.0)
            latest = sample
            while True:
                sample, _ts = self._lsl_inlet.pull_sample(timeout=0.0)
                if sample is None:
                    break
                latest = sample
            if latest is None:
                self._update_status()
                return
            q = [float(latest[self._lsl_quat_indices[name]]) for name in MOTION_QUAT_CHANNELS]
            self.set_motion_sample(q)
        except Exception as exc:
            logger.warning('LSL poll error: %s', exc)
            self._status.setText(f'LSL poll error: {exc}')


    def _ensure_plotter(self) -> None:
        if self._plotter is not None or self._init_error is not None:
            return
        if not PYVISTA_AVAILABLE:
            self._init_error = 'pyvista and pyvistaqt are required (install with visualization extra)'
            self._placeholder.setText(self._init_error)
            return
        try:
            self._headset_mesh = load_headset_polydata(self._model_path)
        except Exception as exc:
            self._init_error = f'Failed to load headset mesh: {exc}'
            logger.warning(self._init_error)
            self._placeholder.setText(self._init_error)
            return
        if os.environ.get('QT_QPA_PLATFORM', '').strip().lower() == 'offscreen' or not issubclass(QtInteractor, QtWidgets.QWidget):
            self._init_error = '3D OpenGL interactor disabled in current Qt environment'
            self._placeholder.setText(self._init_error)
            return
        try:
            plotter = QtInteractor(self)
        except Exception as exc:
            self._init_error = f'Failed to initialize 3D interactor: {exc}'
            logger.warning(self._init_error)
            self._placeholder.setText(self._init_error)
            return
        self._root.removeWidget(self._placeholder)
        self._placeholder.hide()
        self._plotter = plotter
        self._root.addWidget(self._plotter.interactor, stretch=1)
        self._plotter.set_background('#1e1e1e')
        try:
            self._plotter.show_axes()
        except Exception:
            pass
        self._mesh_actor = self._plotter.add_mesh(self._headset_mesh, color='#c8c8c8', opacity=self._mesh_opacity, show_edges=False, smooth_shading=True)
        self._apply_orientation()
        try:
            self._plotter.reset_camera()
        except Exception:
            pass
        self._plotter.render()


    def _rotation_user_matrix(self, rot_matrix: np.ndarray) -> np.ndarray:
        t_q = np.eye(4, dtype=float)
        t_q[:3, :3] = np.asarray(rot_matrix, dtype=float)
        return t_q @ self._mesh_base


    def _apply_orientation(self) -> None:
        if self._mesh_actor is None:
            return
        if self._calibrate_mode:
            q_rel = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        else:
            q_rel = self.relative_quaternion()
        user_matrix = self._rotation_user_matrix(quaternion_to_rot_matrix(q_rel))
        try:
            self._mesh_actor.user_matrix = user_matrix
        except Exception:
            try:
                self._mesh_actor.SetUserMatrix(user_matrix)
            except Exception as exc:
                logger.warning('Could not set mesh user matrix: %s', exc)
                return
        if self._plotter is not None:
            self._plotter.render()


    def _update_status(self) -> None:
        if self._calibrate_mode:
            self._status.setText(
                f'CALIBRATE | yaw={self._calib_yaw:+.1f}° pitch={self._calib_pitch:+.1f}° roll={self._calib_roll:+.1f}° | '
                f'align mesh to Right(+X) Forward(+Y) Up(+Z)'
            )
            return
        q = self.relative_quaternion()
        age = ''
        if self._last_sample_mono is not None:
            age = f' | age {time.monotonic() - self._last_sample_mono:.2f}s'
        zeroed = not np.allclose(self._q_ref, [1.0, 0.0, 0.0, 0.0])
        zero_txt = 'zeroed' if zeroed else 'abs'
        lsl_txt = f'LSL:{self._lsl_stream_name}' if self._lsl_inlet is not None else 'manual/push'
        self._status.setText(f'{lsl_txt} | {zero_txt} | q=[{q[0]:+.3f},{q[1]:+.3f},{q[2]:+.3f},{q[3]:+.3f}]{age}')
