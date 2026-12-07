"""Live Epoc X headset 3D debug widget: MOTION orientation + eQuality electrode colors.

Orientation math matches reverse-engineered EmotivPRO / Cortex ``mot`` conventions:
unit quaternion ``(w,x,y,z)=(Q0,Q1,Q2,Q3)``, optional zero via ``q_rel = q_ref^{-1} ⊗ q``.

Sensor quality uses LSL ``Epoc X eQuality`` (14× ``qAF3``…``qAF4``) with EmotivPRO CQ tiers.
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
DEFAULT_QUALITY_LSL_STREAM_NAME = 'Epoc X eQuality'
MOTION_QUAT_CHANNELS = ('Q0', 'Q1', 'Q2', 'Q3')
MOTION_CHANNEL_NAMES = ('Q0', 'Q1', 'Q2', 'Q3', 'AccX', 'AccY', 'AccZ', 'MagX', 'MagY', 'MagZ')

# Canonical 14-channel CQ / EEG 10–20 order (matches emotiv-lsl / emotiv-rs-recorder).
QUALITY_CHANNEL_NAMES: Tuple[str, ...] = (
    'AF3', 'F7', 'F3', 'FC5', 'T7', 'P7', 'O1', 'O2', 'P8', 'T8', 'FC6', 'F4', 'F8', 'AF4',
)

# Electrode / body part names from the CompleteEmotivEpocEEG.glb MultiBlock layout.
ELECTRODE_NAMES: Tuple[str, ...] = (
    'AF3', 'AF4', 'AuxCMS', 'AuxDRL', 'CMS', 'DRL', 'F3', 'F4', 'F7', 'F8',
    'FC5', 'FC6', 'O1', 'O2', 'P7', 'P8', 'T7', 'T8',
)
ELECTRODE_NAMES_DICT: Dict[int, str] = {
    0: 'AF3',
    1: 'AF4',
    2: 'Arm_R_Body',
    3: 'ArmL_Body',
    4: 'AuxCMS',
    5: 'AuxDRL',
    6: 'CMS',
    7: 'DRL',
    8: 'F3',
    9: 'F4',
    10: 'F7',
    11: 'F8',
    12: 'FC5',
    13: 'FC6',
    14: 'Headset_Back_Body',
    15: 'O1',
    16: 'O2',
    17: 'P7',
    18: 'P8',
    19: 'T7',
    20: 'T8',
}
ELECTRODE_NAME_TO_POSITION_CENTER: Dict[str, List[float]] = {
    'AF3': [-0.02849366665483203, -0.0731334302412427, -0.06309279727001485],
    'AF4': [0.02849366665483203, -0.07313343024976739, -0.06309279727001485],
    'Arm_R_Body': [0.05551410322883508, -0.027015664734477904, -0.03079282724493873],
    'ArmL_Body': [-0.05551410425847653, -0.027015660031019486, -0.030792982403052636],
    'AuxCMS': [-0.06634027689047482, -0.0030793339151980194, 0.012765326982607012],
    'AuxDRL': [0.06634027689047482, -0.0030793339151980194, 0.01276943341869375],
    'CMS': [-0.06563927965347782, -0.006030545767433053, -0.029458098261013078],
    'DRL': [0.06563927965347782, -0.006030545767433053, -0.029458098261013078],
    'F3': [-0.02363707810785255, -0.05494754518077494, -0.0826450100923021],
    'F4': [0.0236370781035902, -0.05494754518077494, -0.0826450100923021],
    'F7': [-0.04149985112566543, -0.0717646495774555, -0.019034005747378804],
    'F8': [0.04149985112566543, -0.0717646495774555, -0.019034005747378804],
    'FC5': [-0.05378159934215332, -0.04925838264772732, -0.050193148788608866],
    'FC6': [0.05378159934215332, -0.04925838264772732, -0.05019314879279459],
    'Headset_Back_Body': [0.0041755319549092755, 0.07179735000299484, -0.013438814943172376],
    'O1': [-0.023960385178350026, 0.08606975499185385, -0.014604999520661032],
    'O2': [0.023960385178350026, 0.08606975499185385, -0.014604999520661032],
    'P7': [-0.05509887202880335, 0.036132210952347504, -0.009576722499429188],
    'P8': [0.05509887202880335, 0.036132210952347504, -0.009576722499429188],
    'T7': [-0.06534174108801341, -0.02824034937506554, -0.013662302267152341],
    'T8': [0.06534174108801341, -0.02824034937506554, -0.013662302267152341],
}
BODY_PART_NAMES = frozenset({'Arm_R_Body', 'ArmL_Body', 'Headset_Back_Body'})

# EmotivPRO-style CQ score tiers (works for continuous scores and discrete {0,1,2,4}).
CQ_TIER_COLORS: Dict[str, str] = {
    'unknown': '#000000',
    'red': '#d32f2f',
    'orange': '#f57c00',
    'green': '#43a047',
}
DEFAULT_ELECTRODE_COLOR = '#ffff00'
BODY_MESH_COLOR = '#c8c8c8'
ELECTRODE_LABEL_FONT_SIZE = 9
ELECTRODE_LABEL_TEXT_COLOR = '#f0f0f0'
# Push labels slightly outward from the pad so the colored contact stays visible.
ELECTRODE_LABEL_RADIAL_FRAC = 0.065  # fraction of headset diagonal
ELECTRODE_LABEL_RADIAL_MIN = 0.008

try:
    from pypho_timeline.rendering.helpers.eeg_quality_colors import (  # type: ignore
        quality_value_to_continuous_qcolor as _timeline_cq_continuous_qcolor,
        quality_value_to_qcolor as _timeline_cq_discrete_qcolor,
    )
    _HAS_TIMELINE_CQ_COLORS = True
except Exception:  # pragma: no cover
    _timeline_cq_continuous_qcolor = None  # type: ignore[assignment]
    _timeline_cq_discrete_qcolor = None  # type: ignore[assignment]
    _HAS_TIMELINE_CQ_COLORS = False

# World-frame reference axes used while calibrating mesh authoring frame.
# Align headset: right-ear → Right (+X), nose → Forward (+Y), crown → Up (+Z).
REF_AXIS_SPECS: Tuple[Tuple[str, Tuple[float, float, float], str], ...] = (
    ('Right', (1.0, 0.0, 0.0), '#e74c3c'),
    ('Forward', (0.0, 1.0, 0.0), '#2ecc71'),
    ('Up', (0.0, 0.0, 1.0), '#3498db'),
)

# Authoring-frame ↔ IMU-frame correction. Tune without changing quaternion math.
MESH_BASE_ROTATION = np.array([
    [1, -1.2246468e-16, -1.2246468e-16, 0],
    [-1.2246468e-16, -1, 1.4997598e-32, 0],
    [-1.2246468e-16, 0, -1, 0],
    [0, 0, 0, 1]
], dtype=float)

DEFAULT_CAMERA_POS = [
    (0.43777926837279874, 0.26995096452573575, -0.34661171636659727),
    (0.0, 0.02532198280096054, -0.03493778593838215),
    (-0.4055826038530254, -0.3500002111406305, -0.8443948150322302),
]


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


def cq_score_to_color(score: float, color_mode: str = 'discrete') -> str:
    """Map continuous CQ score or discrete grade {0,1,2,4} to hex color."""
    mode = 'continuous' if str(color_mode).lower() == 'continuous' else 'discrete'
    if score is None or not np.isfinite(float(score)):
        return DEFAULT_ELECTRODE_COLOR if mode == 'continuous' else CQ_TIER_COLORS['unknown']
    if _HAS_TIMELINE_CQ_COLORS:
        qcolor = _timeline_cq_continuous_qcolor(score) if mode == 'continuous' else _timeline_cq_discrete_qcolor(score)
        return qcolor.name()
    val = float(score)
    if mode == 'continuous':
        # Local fallback: piecewise red→green ramp over 0..4.
        t = float(np.clip(val / 4.0, 0.0, 1.0))
        r = int(round(255 * (1.0 - t)))
        g = int(round(255 * t))
        return f'#{r:02x}{g:02x}00'
    if val < 1.0:
        return CQ_TIER_COLORS['unknown']
    if val < 2.0:
        return CQ_TIER_COLORS['red']
    if val < 3.0:
        return CQ_TIER_COLORS['orange']
    return CQ_TIER_COLORS['green']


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


def _get_parts_root(mesh):
    """Return the MultiBlock whose children are the per-part Node_* blocks."""
    root = mesh
    while isinstance(root, pv.MultiBlock) and root.n_blocks == 1 and isinstance(root[0], pv.MultiBlock):
        root = root[0]
    return root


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


def load_headset_parts(model_path: Optional[Union[str, Path]] = None) -> Tuple[Dict[str, 'pv.PolyData'], List['pv.PolyData'], object]:
    """Load GLB as named electrode meshes + body meshes (EEGVisualizer MultiBlock split).

    Returns ``(electrodes, body_meshes, raw_root)`` where ``electrodes`` maps electrode
    name → PolyData (mesh part or sphere fallback).
    """
    if not PYVISTA_AVAILABLE:
        raise RuntimeError('pyvista is required to load the headset mesh')
    path = Path(model_path).expanduser().resolve() if model_path is not None else default_epoc_mesh_path()
    if not path.exists():
        raise FileNotFoundError(f'Model file not found: {path}')
    _validate_mesh_file_header(path)
    raw = pv.read(str(path))
    parts_root = _get_parts_root(raw)
    name_to_index = {name: idx for idx, name in ELECTRODE_NAMES_DICT.items()}

    def _part_by_index(idx: int):
        if not isinstance(parts_root, pv.MultiBlock) or idx < 0 or idx >= parts_root.n_blocks:
            return None
        leaf = _unwrap_leaf(parts_root[idx])
        if leaf is None or not hasattr(leaf, 'points') or leaf.n_points <= 0:
            return None
        try:
            return leaf.copy(deep=True).compute_normals(point_normals=True, cell_normals=False, consistent_normals=True)
        except Exception:
            return leaf.copy(deep=True)

    electrodes: Dict[str, 'pv.PolyData'] = {}
    for name in ELECTRODE_NAMES:
        idx = name_to_index.get(name)
        part = _part_by_index(idx) if idx is not None else None
        if part is not None:
            electrodes[name] = part
        elif name in ELECTRODE_NAME_TO_POSITION_CENTER:
            sphere = pv.Sphere(radius=0.005, center=ELECTRODE_NAME_TO_POSITION_CENTER[name])
            electrodes[name] = sphere
        ## END elif name in ELECTRODE_NAME_TO_POSITION_CENTER...
    ## END for name in ELECTRODE_NAMES...

    body_meshes: List = []
    for idx, part_name in ELECTRODE_NAMES_DICT.items():
        if part_name in electrodes:
            continue
        part = _part_by_index(idx)
        if part is not None:
            body_meshes.append(part)
    ## END for idx, part_name in ELECTRODE_NAMES_DICT.items()...

    if not electrodes and not body_meshes:
        leaves = list(_iter_leaf_meshes(raw))
        if not leaves:
            raise RuntimeError(f'No mesh geometry found in: {path}')
        combined = leaves[0].copy(deep=True)
        for leaf in leaves[1:]:
            combined = combined.merge(leaf)
        ## END for leaf in leaves[1:]...
        try:
            combined = combined.compute_normals(point_normals=True, cell_normals=False, consistent_normals=True)
        except Exception:
            pass
        body_meshes = [combined]

    return electrodes, body_meshes, raw


def load_headset_polydata(model_path: Optional[Union[str, Path]] = None) -> 'pv.PolyData':
    """Legacy helper: merge all parts into one PolyData (orientation-only consumers)."""
    electrodes, body_meshes, _raw = load_headset_parts(model_path)
    leaves = list(electrodes.values()) + list(body_meshes)
    if not leaves:
        raise RuntimeError('No mesh geometry found')
    combined = leaves[0].copy(deep=True)
    for leaf in leaves[1:]:
        combined = combined.merge(leaf)
    ## END for leaf in leaves[1:]...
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


def _normalize_quality_name(label: str) -> Optional[str]:
    lab = (label or '').strip()
    if not lab:
        return None
    if lab.startswith('q') and lab[1:] in QUALITY_CHANNEL_NAMES:
        return lab[1:]
    if lab.startswith('Q') and lab[1:] in QUALITY_CHANNEL_NAMES:
        return lab[1:]
    if lab in QUALITY_CHANNEL_NAMES:
        return lab
    upper_map = {n.upper(): n for n in QUALITY_CHANNEL_NAMES}
    if lab.upper() in upper_map:
        return upper_map[lab.upper()]
    if lab.upper().startswith('Q') and lab.upper()[1:] in upper_map:
        return upper_map[lab.upper()[1:]]
    return None


def _sample_to_quality_dict(sample: Union[Mapping[str, float], Sequence[float], np.ndarray]) -> Dict[str, float]:
    if isinstance(sample, Mapping):
        out: Dict[str, float] = {}
        for key, val in sample.items():
            name = _normalize_quality_name(str(key))
            if name is not None:
                out[name] = float(val)
        ## END for key, val in sample.items()...
        if not out:
            raise KeyError('Quality sample mapping has no recognized electrode labels')
        return out
    arr = np.asarray(sample, dtype=float).ravel()
    if arr.size < len(QUALITY_CHANNEL_NAMES):
        raise ValueError(f'Quality sample needs {len(QUALITY_CHANNEL_NAMES)} values, got {arr.size}')
    return {name: float(arr[i]) for i, name in enumerate(QUALITY_CHANNEL_NAMES)}


def _numpy_to_vtk_matrix4x4(user_matrix: np.ndarray):
    from vtkmodules.vtkCommonMath import vtkMatrix4x4

    m = np.asarray(user_matrix, dtype=float).reshape(4, 4)
    vm = vtkMatrix4x4()
    for i in range(4):
        for j in range(4):
            vm.SetElement(i, j, float(m[i, j]))
        ## END for j in range(4)...
    ## END for i in range(4)...
    return vm


def _set_actor_user_matrix(actor, user_matrix: np.ndarray) -> None:
    # PyVista actors accept ndarray via ``user_matrix``; raw VTK Prop3D needs vtkMatrix4x4.
    try:
        actor.user_matrix = user_matrix
        return
    except Exception:
        pass
    try:
        actor.SetUserMatrix(_numpy_to_vtk_matrix4x4(user_matrix))
    except Exception as exc:
        logger.warning('Could not set mesh user matrix: %s', exc)


def _set_actor_color(actor, color: str) -> None:
    try:
        prop = getattr(actor, 'prop', None)
        if prop is not None:
            prop.color = color
            return
    except Exception:
        pass
    try:
        actor.GetProperty().SetColor(QtGui.QColor(color).redF(), QtGui.QColor(color).greenF(), QtGui.QColor(color).blueF())
    except Exception:
        try:
            rgb = QtGui.QColor(color)
            actor.GetProperty().SetColor(rgb.red() / 255.0, rgb.green() / 255.0, rgb.blue() / 255.0)
        except Exception as exc:
            logger.warning('Could not set electrode color: %s', exc)


class Headset3DDebugWidget(QtWidgets.QWidget):
    """Qt/PyVista Epoc X headset preview: MOTION orientation + eQuality electrode colors."""

    orientationChanged = QtCore.Signal(object)  # np.ndarray [w,x,y,z] relative quat
    meshBaseChanged = QtCore.Signal(object)  # np.ndarray 4x4 MESH_BASE_ROTATION
    qualityChanged = QtCore.Signal(object)  # Dict[str, float] electrode → CQ score

    _DEFAULT_WIDTH = 520
    _DEFAULT_HEIGHT = 640
    _LSL_POLL_MS = 33
    _QUALITY_POLL_MS = 150
    _CALIB_STEP_DEG = 5.0
    _ELECTRODE_LABEL_ACTOR_NAME = 'electrode_labels'

    def __init__(self, model_path: Optional[Union[str, Path]] = None, mesh_opacity: float = 0.95, mesh_base_rotation: Optional[np.ndarray] = None, parent=None, *, show_controls: bool = True, enable_internal_lsl: bool = True, color_mode: str = 'discrete', show_electrode_labels: bool = True):
        super().__init__(parent)
        self._model_path = Path(model_path).expanduser().resolve() if model_path is not None else default_epoc_mesh_path()
        self._mesh_opacity = float(mesh_opacity)
        self._show_controls = bool(show_controls)
        self._enable_internal_lsl = bool(enable_internal_lsl)
        self._show_electrode_labels = bool(show_electrode_labels)
        self._color_mode: str = 'continuous' if str(color_mode).lower() == 'continuous' else 'discrete'
        self._mesh_base = np.asarray(mesh_base_rotation if mesh_base_rotation is not None else MESH_BASE_ROTATION, dtype=float).reshape(4, 4).copy()
        self._q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self._q_ref = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self._last_sample_mono: Optional[float] = None
        self._last_quality_mono: Optional[float] = None
        self._quality_scores: Dict[str, float] = {name: float('nan') for name in QUALITY_CHANNEL_NAMES}
        self._electrode_meshes: Dict[str, object] = {}
        self._body_meshes: List = []
        self._electrode_actors: Dict[str, object] = {}
        self._body_actors: List = []
        self._all_mesh_actors: List = []
        self._electrode_label_names: List[str] = []
        self._electrode_label_base_pts: Optional[np.ndarray] = None  # (N,3) mesh-local
        self._electrode_label_actors: List = []  # vtkBillboardTextActor3D
        self._label_overlay_renderer = None  # layer-1 renderer so labels draw above mesh depth
        self._headset_mesh = None  # bounds proxy (merged or first body)
        self._mesh_actor = None  # legacy alias: first oriented actor
        self._plotter = None
        self._init_error: Optional[str] = None
        self._lsl_inlet = None
        self._lsl_quat_indices: Optional[Dict[str, int]] = None
        self._lsl_stream_name = DEFAULT_LSL_STREAM_NAME
        self._motion_updates_enabled = True
        self._lsl_timer = QtCore.QTimer(self)
        self._lsl_timer.setInterval(self._LSL_POLL_MS)
        self._lsl_timer.timeout.connect(self._poll_lsl)
        self._quality_inlet = None
        self._quality_channel_indices: Optional[Dict[str, int]] = None
        self._quality_stream_name = DEFAULT_QUALITY_LSL_STREAM_NAME
        self._quality_timer = QtCore.QTimer(self)
        self._quality_timer.setInterval(self._QUALITY_POLL_MS)
        self._quality_timer.timeout.connect(self._poll_quality_lsl)
        self._calibrate_mode = False
        self._calib_yaw, self._calib_pitch, self._calib_roll = rot_matrix_to_euler_zyx_deg(self._mesh_base[:3, :3])
        self._ref_actors: List = []
        self._ref_label_actors: List = []
        self._updating_calib_spins = False

        self._root = QtWidgets.QVBoxLayout(self)
        self._root.setContentsMargins(4, 4, 4, 4)
        self._root.setSpacing(4)

        self._controls_host = QtWidgets.QWidget(self)
        controls = QtWidgets.QHBoxLayout(self._controls_host)
        controls.setContentsMargins(0, 0, 0, 0)
        self._btn_zero = QtWidgets.QPushButton('Zero')
        self._btn_clear_zero = QtWidgets.QPushButton('Clear Zero')
        self._btn_lsl = QtWidgets.QPushButton('Connect Motion')
        self._btn_motion_updates = QtWidgets.QPushButton('Motion Updates')
        self._btn_motion_updates.setCheckable(True)
        self._btn_motion_updates.setChecked(True)
        self._btn_quality = QtWidgets.QPushButton('Connect Quality')
        self._btn_calibrate = QtWidgets.QPushButton('Calibrate to Mesh')
        self._btn_calibrate.setCheckable(True)
        self._btn_zero.clicked.connect(self.zero_orientation)
        self._btn_clear_zero.clicked.connect(self.clear_zero)
        self._btn_lsl.clicked.connect(self._toggle_lsl)
        self._btn_motion_updates.toggled.connect(self._on_motion_updates_toggled)
        self._btn_quality.clicked.connect(self._toggle_quality_lsl)
        self._btn_calibrate.toggled.connect(self._on_calibrate_toggled)
        controls.addWidget(self._btn_zero)
        controls.addWidget(self._btn_clear_zero)
        controls.addWidget(self._btn_lsl)
        controls.addWidget(self._btn_motion_updates)
        controls.addWidget(self._btn_quality)
        controls.addWidget(self._btn_calibrate)
        controls.addStretch(1)
        self._root.addWidget(self._controls_host)

        self._calib_panel = self._build_calibrate_panel()
        self._calib_panel.setVisible(False)
        self._root.addWidget(self._calib_panel)

        self._status = QtWidgets.QLabel('Idle — push MOTION / quality samples or Connect Motion / Quality')
        self._status.setWordWrap(True)
        self._root.addWidget(self._status)

        self._placeholder = QtWidgets.QLabel('Initializing 3D headset view…')
        self._placeholder.setAlignment(QtCore.Qt.AlignCenter)
        self._root.addWidget(self._placeholder, stretch=1)

        self._controls_host.setVisible(self._show_controls)
        self._status.setVisible(self._show_controls)
        if not self._enable_internal_lsl:
            self._btn_lsl.setEnabled(False)
            self._btn_quality.setEnabled(False)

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
        ## END for spin, label in ...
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
        ## END for axis, sign, text in ...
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


    def quality_scores(self) -> Dict[str, float]:
        return dict(self._quality_scores)


    def quality_values(self) -> Dict[str, float]:
        """Alias of ``quality_scores`` matching EmotivEpocXElectrodeQualityWidget."""
        return self.quality_scores()


    def color_mode(self) -> str:
        return self._color_mode


    def set_color_mode(self, color_mode: str) -> None:
        mode = 'continuous' if str(color_mode).lower() == 'continuous' else 'discrete'
        if mode == self._color_mode:
            return
        self._color_mode = mode
        self._apply_quality_colors()


    def motion_updates_enabled(self) -> bool:
        return bool(self._motion_updates_enabled)


    def set_motion_updates_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        self._motion_updates_enabled = enabled
        if self._btn_motion_updates.isChecked() != enabled:
            self._btn_motion_updates.blockSignals(True)
            self._btn_motion_updates.setChecked(enabled)
            self._btn_motion_updates.blockSignals(False)
        self._update_status()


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
        self.stop_quality_lsl()
        self.clear_zero()
        self._q = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        self._calibrate_mode = True
        self._calib_yaw, self._calib_pitch, self._calib_roll = rot_matrix_to_euler_zyx_deg(self._mesh_base[:3, :3])
        self._sync_calib_spins()
        self._calib_panel.setVisible(True)
        self._btn_lsl.setEnabled(False)
        self._btn_quality.setEnabled(False)
        self._btn_motion_updates.setEnabled(False)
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
        self._btn_quality.setEnabled(True)
        self._btn_motion_updates.setEnabled(True)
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


    def set_quality_sample(self, sample: Union[Mapping[str, float], Sequence[float], np.ndarray]) -> None:
        self._ensure_plotter()
        scores = _sample_to_quality_dict(sample)
        for name, val in scores.items():
            self._quality_scores[name] = float(val)
        ## END for name, val in scores.items()...
        self._last_quality_mono = time.monotonic()
        self._apply_quality_colors()
        self._update_status()
        self.qualityChanged.emit(self.quality_scores())


    def set_quality_values(self, values: Mapping[str, float]) -> None:
        """Alias of ``set_quality_sample`` matching EmotivEpocXElectrodeQualityWidget."""
        self.set_quality_sample(values)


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
        if not self._enable_internal_lsl:
            self._status.setText('Internal Motion LSL disabled (push-only embed mode)')
            return False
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
                self._btn_lsl.setText('Connect Motion')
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
            self._btn_lsl.setText('Disconnect Motion')
            self._status.setText(f'Connected Motion: {info.name()} ({info.type()}) @ {info.nominal_srate():g} Hz')
            return True
        except Exception as exc:
            logger.exception('Failed to start LSL motion inlet')
            self._status.setText(f'Motion LSL connect failed: {exc}')
            self._btn_lsl.setText('Connect Motion')
            self.stop_lsl()
            return False


    def stop_lsl(self) -> None:
        self._lsl_timer.stop()
        self._lsl_inlet = None
        self._lsl_quat_indices = None
        self._btn_lsl.setText('Connect Motion')


    def start_quality_lsl(self, stream_name: str = DEFAULT_QUALITY_LSL_STREAM_NAME, timeout_s: float = 3.0) -> bool:
        if not self._enable_internal_lsl:
            self._status.setText('Internal Quality LSL disabled (push-only embed mode)')
            return False
        if self._calibrate_mode:
            self._status.setText('Exit calibrate mode before connecting quality LSL')
            return False
        self.stop_quality_lsl()
        if not PYLSL_AVAILABLE:
            self._status.setText('pylsl is not installed')
            return False
        self._quality_stream_name = str(stream_name)
        try:
            streams = pylsl.resolve_byprop('name', self._quality_stream_name, timeout=float(timeout_s))
            if not streams:
                streams = pylsl.resolve_streams(wait_time=min(1.0, float(timeout_s)))
                streams = [s for s in streams if s.name() == self._quality_stream_name]
            if not streams:
                self._status.setText(f'No LSL stream named "{self._quality_stream_name}"')
                self._btn_quality.setText('Connect Quality')
                return False
            info = streams[0]
            inlet = pylsl.StreamInlet(info, max_buflen=1, processing_flags=pylsl.proc_clocksync)
            channel_indices = self._resolve_quality_channel_indices(info)
            if channel_indices is None:
                self._status.setText(f'Stream "{info.name()}" has no CQ electrode channels')
                return False
            self._quality_inlet = inlet
            self._quality_channel_indices = channel_indices
            self._quality_timer.start()
            self._btn_quality.setText('Disconnect Quality')
            self._status.setText(f'Connected Quality: {info.name()} ({info.type()}) @ {info.nominal_srate():g} Hz')
            return True
        except Exception as exc:
            logger.exception('Failed to start LSL quality inlet')
            self._status.setText(f'Quality LSL connect failed: {exc}')
            self._btn_quality.setText('Connect Quality')
            self.stop_quality_lsl()
            return False


    def stop_quality_lsl(self) -> None:
        self._quality_timer.stop()
        self._quality_inlet = None
        self._quality_channel_indices = None
        self._btn_quality.setText('Connect Quality')


    def closeEvent(self, event) -> None:  # noqa: N802
        self.exit_calibrate_mode()
        self.stop_lsl()
        self.stop_quality_lsl()
        self._teardown_label_overlay_renderer()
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


    def _toggle_quality_lsl(self) -> None:
        if self._calibrate_mode:
            self._status.setText('Exit calibrate mode before connecting quality LSL')
            return
        if self._quality_inlet is not None:
            self.stop_quality_lsl()
            self._update_status()
            return
        self.start_quality_lsl(stream_name=self._quality_stream_name)


    def _on_motion_updates_toggled(self, checked: bool) -> None:
        self._motion_updates_enabled = bool(checked)
        self._update_status()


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


    def _headset_diag(self) -> float:
        if self._headset_mesh is None:
            return 0.15
        try:
            xmin, xmax, ymin, ymax, zmin, zmax = self._headset_mesh.bounds
            return max(1e-6, float(np.linalg.norm([xmax - xmin, ymax - ymin, zmax - zmin])))
        except Exception:
            return 0.15


    def _electrode_center(self, name: str, mesh) -> np.ndarray:
        try:
            return np.asarray(mesh.center, dtype=float).ravel()[:3]
        except Exception:
            pass
        fallback = ELECTRODE_NAME_TO_POSITION_CENTER.get(name)
        if fallback is not None:
            return np.asarray(fallback, dtype=float).ravel()[:3]
        return np.zeros(3, dtype=float)


    def _compute_electrode_label_base_positions(self) -> Tuple[List[str], np.ndarray]:
        """Mesh-local label anchors: pad center + small radial offset (away from headset centroid)."""
        names: List[str] = []
        centers: List[np.ndarray] = []
        for name in QUALITY_CHANNEL_NAMES:
            mesh = self._electrode_meshes.get(name)
            if mesh is None:
                continue
            names.append(name)
            centers.append(self._electrode_center(name, mesh))
        ## END for name in QUALITY_CHANNEL_NAMES...

        if not names:
            return [], np.zeros((0, 3), dtype=float)
        center_arr = np.asarray(centers, dtype=float).reshape(-1, 3)
        headset_centroid = center_arr.mean(axis=0)
        radial = center_arr - headset_centroid
        norms = np.linalg.norm(radial, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        unit = radial / norms
        offset = max(ELECTRODE_LABEL_RADIAL_MIN, ELECTRODE_LABEL_RADIAL_FRAC * self._headset_diag())
        label_pts = center_arr + unit * offset
        return names, label_pts


    def _ensure_label_overlay_renderer(self):
        """Layer-1 transparent overlay sharing the plotter camera (labels always on top of mesh)."""
        if self._label_overlay_renderer is not None:
            return self._label_overlay_renderer
        if self._plotter is None:
            return None
        try:
            from vtkmodules.vtkRenderingCore import vtkRenderer
        except Exception as exc:
            logger.warning('vtkRenderer unavailable for label overlay: %s', exc)
            return None
        try:
            main = self._plotter.renderer
            rw = self._plotter.render_window
            main.SetLayer(0)
            rw.SetNumberOfLayers(max(2, int(rw.GetNumberOfLayers())))
            overlay = vtkRenderer()
            overlay.SetLayer(1)
            overlay.SetActiveCamera(main.GetActiveCamera())
            # Keep mesh pixels from layer 0; this layer starts with a fresh depth buffer so
            # labels are never occluded by headset/electrode geometry.
            overlay.SetErase(False)
            overlay.InteractiveOff()
            rw.AddRenderer(overlay)
            self._label_overlay_renderer = overlay
            return overlay
        except Exception as exc:
            logger.warning('Failed to create label overlay renderer: %s', exc)
            self._label_overlay_renderer = None
            return None


    def _teardown_label_overlay_renderer(self) -> None:
        self._remove_electrode_labels()
        overlay = self._label_overlay_renderer
        self._label_overlay_renderer = None
        if overlay is None or self._plotter is None:
            return
        try:
            rw = self._plotter.render_window
            rw.RemoveRenderer(overlay)
        except Exception:
            pass


    def _install_electrode_labels(self) -> None:
        """Add camera-facing 3D billboard labels at mesh-local offsets.

        Billboard actors rebuild their camera-facing transform every frame and effectively
        ignore ``UserMatrix``, so orientation is applied by rewriting ``SetPosition`` from
        mesh-local anchors in ``_sync_electrode_label_positions``. Labels live on a separate
        render-window layer so headset meshes never depth-occlude them.
        """
        self._remove_electrode_labels()
        if not self._show_electrode_labels or self._plotter is None or not PYVISTA_AVAILABLE:
            return
        names, base_pts = self._compute_electrode_label_base_positions()
        if not names:
            return
        try:
            from vtkmodules.vtkRenderingCore import vtkBillboardTextActor3D
        except Exception as exc:
            logger.warning('vtkBillboardTextActor3D unavailable for electrode labels: %s', exc)
            return

        overlay = self._ensure_label_overlay_renderer()
        if overlay is None:
            return

        self._electrode_label_names = list(names)
        self._electrode_label_base_pts = np.asarray(base_pts, dtype=float).reshape(-1, 3).copy()
        # World-scale text size relative to headset size (billboard font size alone is screen-ish).
        label_scale = max(0.004, 0.035 * self._headset_diag())
        qcolor = QtGui.QColor(ELECTRODE_LABEL_TEXT_COLOR)
        rgb = (qcolor.redF(), qcolor.greenF(), qcolor.blueF())

        for name, pt in zip(self._electrode_label_names, self._electrode_label_base_pts):
            actor = vtkBillboardTextActor3D()
            actor.SetInput(str(name))
            actor.SetPosition(float(pt[0]), float(pt[1]), float(pt[2]))
            actor.SetScale(label_scale)
            try:
                # Keep UserMatrix identity — position is updated explicitly on orientation change.
                actor.SetUserMatrix(None)
            except Exception:
                pass
            try:
                prop = actor.GetTextProperty()
                prop.SetFontSize(max(12, int(ELECTRODE_LABEL_FONT_SIZE)))
                prop.SetColor(float(rgb[0]), float(rgb[1]), float(rgb[2]))
                prop.SetBold(True)
                prop.ShadowOff()
                prop.SetJustificationToCentered()
                prop.SetVerticalJustificationToCentered()
            except Exception:
                pass
            try:
                overlay.AddActor(actor)
            except Exception as exc:
                logger.warning('Could not add electrode label actor %s: %s', name, exc)
                continue
            self._electrode_label_actors.append(actor)
        ## END for name, pt in zip(...)...


    def _remove_electrode_labels(self) -> None:
        overlay = self._label_overlay_renderer
        for actor in self._electrode_label_actors:
            if overlay is not None:
                try:
                    overlay.RemoveActor(actor)
                except Exception:
                    pass
            if self._plotter is not None:
                try:
                    self._plotter.remove_actor(actor)
                except Exception:
                    pass
        ## END for actor in self._electrode_label_actors...
        self._electrode_label_actors = []
        self._electrode_label_names = []
        self._electrode_label_base_pts = None


    def _sync_electrode_label_positions(self, user_matrix: np.ndarray) -> None:
        """Move billboard labels to world positions = user_matrix @ mesh-local anchors."""
        if not self._electrode_label_actors or self._electrode_label_base_pts is None:
            return
        m = np.asarray(user_matrix, dtype=float).reshape(4, 4)
        r = m[:3, :3]
        t = m[:3, 3]
        pts = self._electrode_label_base_pts @ r.T + t
        n = min(len(self._electrode_label_actors), int(pts.shape[0]))
        for i in range(n):
            actor = self._electrode_label_actors[i]
            pt = pts[i]
            try:
                actor.SetPosition(float(pt[0]), float(pt[1]), float(pt[2]))
            except Exception as exc:
                logger.debug('Electrode label SetPosition failed: %s', exc)
        ## END for i in range(n)...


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
        ## END for name, direction, color in REF_AXIS_SPECS...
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
        ## END for actor in self._ref_actors + self._ref_label_actors...
        for name, _direction, _color in REF_AXIS_SPECS:
            try:
                self._plotter.remove_actor(f'ref_axis_{name}')
            except Exception:
                pass
        ## END for name, _direction, _color in REF_AXIS_SPECS...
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
        ## END for ix in range(info.channel_count())...
        if all(name in name_to_ix for name in MOTION_QUAT_CHANNELS):
            return {name: name_to_ix[name] for name in MOTION_QUAT_CHANNELS}
        upper = {k.upper(): v for k, v in name_to_ix.items()}
        if all(name in upper for name in MOTION_QUAT_CHANNELS):
            return {name: upper[name] for name in MOTION_QUAT_CHANNELS}
        if info.channel_count() >= 4:
            return {name: ix for ix, name in enumerate(MOTION_QUAT_CHANNELS)}
        return None


    def _resolve_quality_channel_indices(self, info) -> Optional[Dict[str, int]]:
        ch = info.desc().child('channels').child('channel')
        name_to_ix: Dict[str, int] = {}
        for ix in range(info.channel_count()):
            label = (ch.child_value('label') or ch.child_value('name') or '').strip()
            canon = _normalize_quality_name(label)
            if canon is not None:
                name_to_ix[canon] = ix
            ch = ch.next_sibling()
        ## END for ix in range(info.channel_count())...
        if all(name in name_to_ix for name in QUALITY_CHANNEL_NAMES):
            return {name: name_to_ix[name] for name in QUALITY_CHANNEL_NAMES}
        if info.channel_count() >= len(QUALITY_CHANNEL_NAMES):
            return {name: ix for ix, name in enumerate(QUALITY_CHANNEL_NAMES)}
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
            ## END while True...
            if latest is None:
                self._update_status()
                return
            q = [float(latest[self._lsl_quat_indices[name]]) for name in MOTION_QUAT_CHANNELS]
            if self._motion_updates_enabled:
                self.set_motion_sample(q)
            else:
                self._last_sample_mono = time.monotonic()
                self._update_status()
        except Exception as exc:
            logger.warning('LSL motion poll error: %s', exc)
            self._status.setText(f'Motion LSL poll error: {exc}')


    def _poll_quality_lsl(self) -> None:
        if self._quality_inlet is None or self._quality_channel_indices is None:
            return
        try:
            sample, _ts = self._quality_inlet.pull_sample(timeout=0.0)
            latest = sample
            while True:
                sample, _ts = self._quality_inlet.pull_sample(timeout=0.0)
                if sample is None:
                    break
                latest = sample
            ## END while True...
            if latest is None:
                self._update_status()
                return
            scores = {name: float(latest[self._quality_channel_indices[name]]) for name in QUALITY_CHANNEL_NAMES}
            self.set_quality_sample(scores)
        except Exception as exc:
            logger.warning('LSL quality poll error: %s', exc)
            self._status.setText(f'Quality LSL poll error: {exc}')


    def _ensure_plotter(self) -> None:
        if self._plotter is not None or self._init_error is not None:
            return
        if not PYVISTA_AVAILABLE:
            self._init_error = 'pyvista and pyvistaqt are required (install with visualization extra)'
            self._placeholder.setText(self._init_error)
            return
        try:
            electrodes, body_meshes, _raw = load_headset_parts(self._model_path)
            self._electrode_meshes = electrodes
            self._body_meshes = body_meshes
            # Bounds proxy for reference-axis scaling.
            if body_meshes:
                self._headset_mesh = body_meshes[0]
            elif electrodes:
                self._headset_mesh = next(iter(electrodes.values()))
            else:
                self._headset_mesh = None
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

        self._body_actors = []
        self._electrode_actors = {}
        self._all_mesh_actors = []
        for i, body in enumerate(self._body_meshes):
            actor = self._plotter.add_mesh(body, color=BODY_MESH_COLOR, opacity=self._mesh_opacity, show_edges=False, smooth_shading=True, name=f'body_{i}', reset_camera=False)
            self._body_actors.append(actor)
            self._all_mesh_actors.append(actor)
        ## END for i, body in enumerate(self._body_meshes)...
        for name, mesh in self._electrode_meshes.items():
            actor = self._plotter.add_mesh(mesh, color=DEFAULT_ELECTRODE_COLOR, opacity=self._mesh_opacity, show_edges=False, smooth_shading=True, name=f'electrode_{name}', reset_camera=False)
            self._electrode_actors[name] = actor
            self._all_mesh_actors.append(actor)
        ## END for name, mesh in self._electrode_meshes.items()...
        self._mesh_actor = self._all_mesh_actors[0] if self._all_mesh_actors else None
        self._install_electrode_labels()

        self._apply_orientation()
        self._apply_quality_colors()
        try:
            self._plotter.camera_position = DEFAULT_CAMERA_POS
        except Exception:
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
        if not self._all_mesh_actors and not self._electrode_label_actors:
            return
        if self._calibrate_mode:
            q_rel = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
        else:
            q_rel = self.relative_quaternion()
        user_matrix = self._rotation_user_matrix(quaternion_to_rot_matrix(q_rel))
        for actor in self._all_mesh_actors:
            _set_actor_user_matrix(actor, user_matrix)
        ## END for actor in self._all_mesh_actors...
        # Billboards ignore UserMatrix (camera-facing); push world positions explicitly.
        self._sync_electrode_label_positions(user_matrix)
        if self._plotter is not None:
            self._plotter.render()


    def _apply_quality_colors(self) -> None:
        if not self._electrode_actors:
            return
        for name, actor in self._electrode_actors.items():
            score = self._quality_scores.get(name, float('nan'))
            color = cq_score_to_color(score, self._color_mode) if np.isfinite(score) else DEFAULT_ELECTRODE_COLOR
            _set_actor_color(actor, color)
        ## END for name, actor in self._electrode_actors.items()...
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
            age = f' | mot age {time.monotonic() - self._last_sample_mono:.2f}s'
        q_age = ''
        if self._last_quality_mono is not None:
            q_age = f' | cq age {time.monotonic() - self._last_quality_mono:.2f}s'
        zeroed = not np.allclose(self._q_ref, [1.0, 0.0, 0.0, 0.0])
        zero_txt = 'zeroed' if zeroed else 'abs'
        mot_txt = f'Motion:{self._lsl_stream_name}' if self._lsl_inlet is not None else 'Motion:off'
        mot_upd = 'upd:on' if self._motion_updates_enabled else 'upd:frozen'
        cq_txt = f'CQ:{self._quality_stream_name}' if self._quality_inlet is not None else 'CQ:off'
        self._status.setText(
            f'{mot_txt} ({mot_upd}) | {cq_txt} | {zero_txt} | '
            f'q=[{q[0]:+.3f},{q[1]:+.3f},{q[2]:+.3f},{q[3]:+.3f}]{age}{q_age}'
        )
