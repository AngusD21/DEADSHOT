from collections import deque
import os, json, math, cv2, numpy as np
import time
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple

from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
import pyqtgraph.opengl as gl

from Ball_Tracking.graphics_objects import AspectImageView, AxisGlyph, CollapsibleCard, bgr_np_to_qimage
from Ball_Tracking.plane_math import (
	_roi_mask_points_world,
	colourise_depth,
	project_points_px,
	project_points_px_masked,
	_project_uvn,
	TablePlane,
	roi_mask_points_world,
)

PLANE_W = "Assets/PLANE_W.png"
PLAY_W = "Assets/PLAY_W.png"
WIZARD_W = "Assets/WIZARD_W.png"

# Review capture
PREBUFFER_SEC = 1.0
POSTBUFFER_SEC = 1.0
REVIEW_PATH_HORIZON_S = 0.8
SEARCH_RADIUS_PX = 30

# ----------------------------- Helpers -----------------------------
@dataclass
class Intrinsics:
	fx: float
	fy: float
	cx: float
	cy: float

	@staticmethod
	def from_any(intr_obj) -> Optional["Intrinsics"]:
		if intr_obj is None:
			return None
		# RealSense intrinsics-like
		if hasattr(intr_obj, "fx") and hasattr(intr_obj, "fy"):
			cx = float(getattr(intr_obj, "ppx", getattr(intr_obj, "cx", 0.0)))
			cy = float(getattr(intr_obj, "ppy", getattr(intr_obj, "cy", 0.0)))
			return Intrinsics(float(intr_obj.fx), float(intr_obj.fy), cx, cy)
		# dict
		if isinstance(intr_obj, dict):
			return Intrinsics(
				float(intr_obj.get("fx", intr_obj.get("Fx", 0.0))),
				float(intr_obj.get("fy", intr_obj.get("Fy", 0.0))),
				float(intr_obj.get("ppx", intr_obj.get("cx", 0.0))),
				float(intr_obj.get("ppy", intr_obj.get("cy", 0.0))),
			)
		# 3x3 K
		K = np.asarray(intr_obj, float)
		if K.shape == (3, 3):
			return Intrinsics(float(K[0,0]), float(K[1,1]), float(K[0,2]), float(K[1,2]))
		return None

# Depth u16 (meters = depth_u16 * depth_scale)

def _depth_to_points(depth_u16: np.ndarray, intr: Intrinsics, depth_scale: float, decimate=None) -> np.ndarray:
	H, W = depth_u16.shape
	ys, xs = np.indices((H, W))
	Z = depth_u16.astype(np.float32) * float(depth_scale)
	valid = Z > 1e-6
	X = (xs - intr.cx) * Z / intr.fx
	Y = (ys - intr.cy) * Z / intr.fy
	P = np.stack([X, Y, Z], axis=-1).reshape(-1, 3)
	out = P[valid.reshape(-1)]
	if decimate:
		out = out[::decimate]
	return out

# ------------------------- Review data model ------------------------

class ReviewData:
	"""Container for one captured session."""
	def __init__(self):
		self.session_dir: Optional[str] = None
		self.video_path: Optional[str] = None
		self.meta_path: Optional[str] = None
		self.meta: List[Dict] = []
		self.depth_frames: Optional[np.ndarray] = None
		self.intrinsics: Optional[Intrinsics] = None
		self.depth_scale: Optional[float] = None
		self.table_plane: Optional[TablePlane] = None
		self._roi: Optional[dict] = None

	def count(self) -> int:
		if self.depth_frames is not None:
			return int(self.depth_frames.shape[0])
		if self.meta:
			return len(self.meta)
		return 0

class ReviewCapture:
	def __init__(self, enabled: bool, fps: float, keep_every: int, depth_scale: float, intrinsics, detect_type: str, out_dir: str):
		self.enabled = enabled
		self.keep_every = max(1, int(keep_every))
		self.depth_scale = float(depth_scale)
		self.intrinsics = intrinsics
		self.detect_type = detect_type
		self.fps = float(fps) / self.keep_every
		self.pre_len = int(PREBUFFER_SEC * fps / self.keep_every)
		self.post_len = int(POSTBUFFER_SEC * fps / self.keep_every)
		self.prebuffer = deque(maxlen=self.pre_len)
		self.meta_pre = deque(maxlen=self.pre_len)
		self.active = False
		self.frames = []
		self.meta = []
		self.counter = 0
		self.detected_frame_count = 0
		self.out_dir = out_dir
		os.makedirs(self.out_dir, exist_ok=True)

		self._plane = None
		self._roi = None
		self.mode = None

	def _maybe_keep(self):
		self.counter += 1
		if self.counter >= self.keep_every:
			self.counter = 0
			return True
		return False

	def tick(self, depth_image_u16, meta_dict):
		if not self.enabled: return
		if not self._maybe_keep(): return
		self.prebuffer.append(depth_image_u16.copy())
		self.meta_pre.append(dict(meta_dict))

		if self.active:
			self.frames.append(depth_image_u16.copy())
			self.meta.append(dict(meta_dict))

			if meta_dict.get("meas_px") is not None:
				self.detected_frame_count += 1

	def start(self):
		if not self.enabled or self.active: return
		self.active = True
		self.frames = list(self.prebuffer)
		self.meta = list(self.meta_pre)

	def stop_and_render(self):
		if not (self.enabled and self.active):
			self.active = False
			return

		timestamp = time.strftime("%Y%m%d_%H%M%S")
		sess_dir  = os.path.join(self.out_dir, f"session_{timestamp}")
		os.makedirs(sess_dir, exist_ok=True)

		# Ensure we have a meta[0] to write globals into
		if len(self.meta) == 0:
			self.meta = [ {} ]
		m0 = self.meta[0]

		# ---- GLOBALS (overwrite to be safe) ----
		m0["depth_scale"] = float(self.depth_scale)
		m0["detect_type"] = str(self.detect_type)

		if hasattr(self.intrinsics, "fx"):
			m0["intrinsics"] = {
				"fx": float(self.intrinsics.fx),
				"fy": float(self.intrinsics.fy),
				"ppx": float(getattr(self.intrinsics, "ppx", getattr(self.intrinsics, "cx", 0.0))),
				"ppy": float(getattr(self.intrinsics, "ppy", getattr(self.intrinsics, "cy", 0.0))),
			}

		# Plane (accepts TablePlane or dict-like)
		if self._plane:
			plane = self._plane

			p0 = plane.p0
			u  = plane.u
			v  = plane.v
			n  = plane.n
			w  = plane.width_m
			l  = plane.length_m	

			if p0 is not None and u is not None and v is not None and n is not None:
				m0["pl_p0"] = [float(p0[0]), float(p0[1]), float(p0[2])]
				m0["pl_u"]  = [float(u[0]),  float(u[1]),  float(u[2])]
				m0["pl_v"]  = [float(v[0]),  float(v[1]),  float(v[2])]
				m0["pl_n"]  = [float(n[0]),  float(n[1]),  float(n[2])]
			if w is not None: m0["pl_w"] = float(w)
			if l is not None: m0["pl_l"] = float(l)

		# ROI (if provided)
		if self._roi:
			for k in ("y_min","y_max","x_extend","z_extend","mirror_x","mirror_z"):
				if k in self._roi:
					m0[k] = self._roi[k]
		if self.mode:
			m0["mode"] = self.mode

		# Stats
		m0["detected_frame_count"] = int(self.detected_frame_count)
		m0["saved_frame_count"]    = int(len(self.frames))
		m0["fps_saved"]            = float(self.fps)

		# ---- FILE OUTPUTS ----
		# depth frames (npz)
		if len(self.frames) > 0:
			depth_npz = os.path.join(sess_dir, "depth_frames.npz")
			arr = np.stack(self.frames, axis=0).astype(np.uint16)
			np.savez_compressed(depth_npz, depth_u16=arr)

		# meta (write AFTER enriching m0)
		meta_path = os.path.join(sess_dir, "meta.json")
		with open(meta_path, "w", encoding="utf-8") as f:
			json.dump(self.meta, f, indent=2)

		print(f"[REVIEW] Saved {len(self.frames)} frames ({self.detected_frame_count} detected) to {sess_dir}")
		print(f"[REVIEW] Metadata saved to {meta_path}")

		# reset
		self.active = False
		self.frames.clear()
		self.meta.clear()
		self.detected_frame_count = 0

	def set_table_plane(self, overlay: TablePlane, roi: dict, mode: str):
		# overlay with keys: 'p0','u','v','normal'
		self._plane = overlay
		self._roi = roi
		self.mode = mode
		print('good')

# ---------------------------- Main Widget ---------------------------

class ReviewWizard(QtWidgets.QWidget):
	request_return = QtCore.pyqtSignal()  # Return to main UI

	def __init__(self, parent=None):
		super().__init__(parent)
		self.setObjectName("ReviewWizard")

		self.data = ReviewData()
		self.cap: Optional[cv2.VideoCapture] = None
		self.cur_idx: int = 0
		self.timer = QtCore.QTimer(self)
		self.timer.timeout.connect(self._on_tick)

		# Accumulate state
		self.accumulate_enabled = True
		self.fade_enabled = True
		self.history_len = 200  # max frames to keep for onion-skin

		self._build_ui()
		self._wire_events()

	# ---------------- UI ----------------
	def _build_ui(self):
		root = QtWidgets.QHBoxLayout(self)
		root.setContentsMargins(8, 8, 8, 8)
		root.setSpacing(8)

		# Left: tabs + scrubber
		left = QtWidgets.QVBoxLayout(); left.setContentsMargins(0,0,0,0); left.setSpacing(6)
		root.addLayout(left, 1)

		self.tabs = QtWidgets.QTabWidget()
		self.tabs.setTabPosition(QtWidgets.QTabWidget.North)
		self.tabs.setDocumentMode(True)
		left.addWidget(self.tabs, 1)

		# --- Video tab ---
		tab_video = QtWidgets.QWidget()
		vlay = QtWidgets.QVBoxLayout(tab_video); vlay.setContentsMargins(0,0,0,0); vlay.setSpacing(6)
		self.lbl_video = QtWidgets.QLabel(); self.lbl_video.setAlignment(QtCore.Qt.AlignCenter)
		self.lbl_video.setStyleSheet("background:#000;")
		self.lbl_video.setMinimumSize(640, 480)
		vlay.addWidget(self.lbl_video, 1)
		self.tabs.addTab(tab_video, "Video")

		# --- 3D tab ---
		tab_3d = QtWidgets.QWidget()
		t3d = QtWidgets.QVBoxLayout(tab_3d); t3d.setContentsMargins(0,0,0,0); t3d.setSpacing(6)
		self.view3d = gl.GLViewWidget()
		self.view3d.setBackgroundColor((10, 10, 12))
		self.view3d.opts['distance'] = 2.0
		t3d.addWidget(self.view3d, 1)
		# cloud
		self.gl_cloud = gl.GLScatterPlotItem(size=1.5)
		self.gl_cloud.setGLOptions('translucent')
		self.view3d.addItem(self.gl_cloud)
		# path
		self.gl_path = gl.GLLinePlotItem(mode='line_strip', width=2.0)
		self.view3d.addItem(self.gl_path)
		self.tabs.addTab(tab_3d, "3D")

		# --- Projected tabs (table frame) ---
		# UV
		tab_uv = QtWidgets.QWidget()
		luv = QtWidgets.QVBoxLayout(tab_uv); luv.setContentsMargins(0,0,0,0); luv.setSpacing(6)
		self.plot_uv = pg.PlotWidget()
		self.sp_uv = pg.ScatterPlotItem(size=3, pxMode=True)
		self.plot_uv.addItem(self.sp_uv)
		self.curve_uv = self.plot_uv.plot([], [], pen=pg.mkPen(width=2))
		self.plot_uv.setLabel('bottom', 'v (m)'); self.plot_uv.setLabel('left', 'u (m)')
		luv.addWidget(self.plot_uv, 1)
		self.tabs.addTab(tab_uv, "Projected: Top Down")

		# U–N (side)
		tab_un = QtWidgets.QWidget()
		lun = QtWidgets.QVBoxLayout(tab_un); lun.setContentsMargins(0,0,0,0); lun.setSpacing(6)
		self.plot_un = pg.PlotWidget()
		self.sp_un = pg.ScatterPlotItem(size=3, pxMode=True)
		self.plot_un.addItem(self.sp_un)
		self.curve_un = self.plot_un.plot([], [], pen=pg.mkPen(width=2))
		self.plot_un.setLabel('bottom', 'n (m)'); self.plot_un.setLabel('left', 'u (m)')
		lun.addWidget(self.plot_un, 1)
		self.tabs.addTab(tab_un, "Projected: X")

		# V–N (front)
		tab_vn = QtWidgets.QWidget()
		lvn = QtWidgets.QVBoxLayout(tab_vn); lvn.setContentsMargins(0,0,0,0); lvn.setSpacing(6)
		self.plot_vn = pg.PlotWidget()
		self.sp_vn = pg.ScatterPlotItem(size=3, pxMode=True)
		self.plot_vn.addItem(self.sp_vn)
		self.curve_vn = self.plot_vn.plot([], [], pen=pg.mkPen(width=2))
		self.plot_vn.setLabel('bottom', 'n (m)'); self.plot_vn.setLabel('left', 'v (m)')
		lvn.addWidget(self.plot_vn, 1)
		self.tabs.addTab(tab_vn, "Projected: Z")

		# Scrubber + controls
		ctrl = QtWidgets.QHBoxLayout(); ctrl.setContentsMargins(0,0,0,0); ctrl.setSpacing(8)
		self.btn_play = QtWidgets.QPushButton("Play"); self.btn_play.setCheckable(True)
		self.lbl_time = QtWidgets.QLabel("00:00 / 00:00"); self.lbl_time.setMinimumWidth(120)
		ctrl.addWidget(self.btn_play)
		ctrl.addStretch(1)
		ctrl.addWidget(self.lbl_time)
		left.addLayout(ctrl)

		self.scrub = QtWidgets.QSlider(QtCore.Qt.Horizontal)
		self.scrub.setRange(0, 0)
		self.scrub.setSingleStep(1)
		left.addWidget(self.scrub)

		# Right panel
		right_panel = QtWidgets.QFrame(); right_panel.setObjectName("ReviewRightPanel")
		right = QtWidgets.QVBoxLayout(right_panel)
		right.setContentsMargins(8, 8, 8, 8); right.setSpacing(6)
		root.addWidget(right_panel, 0)

		# Title header (match Plane Wizard look)
		spaced = QtWidgets.QHBoxLayout(); spaced.setContentsMargins(0,0,0,0); spaced.setSpacing(2)
		if os.path.exists(PLAY_W):
			small_logo = QtWidgets.QLabel()
			pm = QtGui.QPixmap(PLAY_W).scaledToHeight(28, QtCore.Qt.SmoothTransformation)
			small_logo.setPixmap(pm)
	
		for ch in " REVIEW WIZARD ":
			lbl = QtWidgets.QLabel(ch); lbl.setObjectName("titleLabel"); spaced.addWidget(lbl, 1, QtCore.Qt.AlignCenter)
		spaced.addWidget(small_logo, 1, QtCore.Qt.AlignCenter)
		spaced.addWidget(QtWidgets.QLabel(' '), 1, QtCore.Qt.AlignCenter)
		right.addLayout(spaced)

		# Load row
		self.btn_load = QtWidgets.QPushButton("Load…")
		right.addWidget(self.btn_load)

		# Options card
		opts = QtWidgets.QGroupBox("Display Options")
		f = QtWidgets.QFormLayout(opts); f.setLabelAlignment(QtCore.Qt.AlignLeft)

		# Colour by
		self.cmb_colour = QtWidgets.QComboBox()
		self.cmb_colour.addItems(["Depth", "Region", "Ball Points"])  # applies where relevant
		f.addRow("Colour by", self.cmb_colour)

		# Toggles
		self.chk_plane   = QtWidgets.QCheckBox("Draw table plane")
		self.chk_path    = QtWidgets.QCheckBox("Draw predicted path")
		self.chk_ghost   = QtWidgets.QCheckBox("Draw ball ghost (pos+radius)")
		self.chk_accum   = QtWidgets.QCheckBox("Accumulate (onion-skin)")
		self.chk_fade   = QtWidgets.QCheckBox("Fade by distance")
		for c in (self.chk_plane, self.chk_path, self.chk_ghost, self.chk_accum, self.chk_fade):
			c.setChecked(True)
			f.addRow(c)
		right.addWidget(opts)

		right.addStretch(1)

		# Return button bottom
		self.btn_return = QtWidgets.QPushButton("← Return to Main UI")
		right.addWidget(self.btn_return)

		# initial state
		self.tabs.currentChanged.connect(self._on_tab_changed)
		right_panel.setFixedWidth(360)

	def _on_tab_changed(self, idx: int):
		if hasattr(self, "scrub"):
			self.scrub.blockSignals(True)
			self.scrub.setValue(self.cur_idx)
			self.scrub.blockSignals(False)
		self.render_current()
		# QtCore.QTimer.singleShot(0, self._finalize_tab_paint)

	def _wire_events(self):
		self.btn_return.clicked.connect(self.request_return.emit)
		self.btn_load.clicked.connect(self._on_load)

		self.btn_play.toggled.connect(self._on_play_toggled)
		self.scrub.valueChanged.connect(self._on_scrub)

		# repaint on toggles
		self.cmb_colour.currentIndexChanged.connect(lambda _: self.render_current())
		self.chk_plane.toggled.connect(lambda _: self.render_current())
		self.chk_path.toggled.connect(lambda _: self.render_current())
		self.chk_ghost.toggled.connect(lambda _: self.render_current())
		self.chk_accum.toggled.connect(self._on_accum_toggled)
		self.chk_fade.toggled.connect(self._on_fade_toggled)

	# ---------------- Load & session ----------------
	def _on_load(self):
		# Allow loading either a session folder or a meta.json file
		path = QtWidgets.QFileDialog.getExistingDirectory(self, "Select review session folder", directory="captures")
		if not path:
			return
		sess_dir = path
		meta = os.path.join(sess_dir, "meta.json")
		video = os.path.join(sess_dir, "review.mp4")
		depth_npz = os.path.join(sess_dir, "depth_frames.npz")  # optional
		if not os.path.exists(meta):
			QtWidgets.QMessageBox.warning(self, "Missing file", "meta.json not found in the selected folder.")
			return

		has_video = os.path.exists(video)
		depth_npz = os.path.join(sess_dir, "depth_frames.npz")
		has_depth_pack = os.path.exists(depth_npz)

		if not (has_video or has_depth_pack):
			QtWidgets.QMessageBox.warning(
				self, "Missing files",
				"Need either review.mp4 or depth_frames.npz in the selected folder."
			)
			return

		# Close previous
		if self.cap is not None:
			self.cap.release(); self.cap = None

		self.data = ReviewData()
		self.data.session_dir = sess_dir
		self.data.meta_path = meta
		# self.data.video_path = video if has_video else None
		try:
			with open(meta, "r", encoding="utf-8") as f:
				self.data.meta = json.load(f)
		except Exception as e:
			QtWidgets.QMessageBox.critical(self, "Invalid meta.json", str(e))
			return

		# Intrinsics / scale (try meta[0])
		if self.data.meta:
			m0 = self.data.meta[0]
			self.data.depth_scale = float(m0.get("depth_scale", m0.get("DepthScale", 0.001))) or 0.001
			self.data.intrinsics = Intrinsics.from_any(m0.get("intrinsics") or m0.get("Intrinsics") or m0.get("K"))

			# Optional table plane info in meta (p0,u,v,n)
			if all(k in m0 for k in ("pl_p0","pl_u","pl_v","pl_n")):
				p0 = np.array(m0["pl_p0"], float)
				u  = np.array(m0["pl_u"],  float)
				v  = np.array(m0["pl_v"],  float)
				n  = np.array(m0["pl_n"],  float)
				w  = np.array(m0["pl_w"],  float)
				l  = np.array(m0["pl_l"],  float)
				self.data.table_plane = TablePlane(n=n/np.linalg.norm(n), p0=p0, u=u/np.linalg.norm(u), v=v/np.linalg.norm(v), width_m=w, length_m=l)
			
			if all(k in m0 for k in ("y_min","y_max","x_extend","z_extend","mirror_x","mirror_z")):
				self.data._roi = {}
				for kk in ("y_min","y_max","x_extend","z_extend","mirror_x","mirror_z"):
					self.data._roi[kk] = m0[kk]

		 # Try depth pack first (preferred)
		self.data.depth_frames = self._load_depth_pack(depth_npz) if os.path.isfile(depth_npz) else None
		if self.data.depth_frames is not None:
			self.cap = None
			total = int(self.data.depth_frames.shape[0])
			print("[Review] Using depth-frames playback.")
		else:
			print('Failed bruh')

		use_depth_path = (self.data.depth_frames is not None)
		if use_depth_path:
			self.cap = None
			total = int(self.data.depth_frames.shape[0])
		# else:
		# 	self.cap = cv2.VideoCapture(self.data.video_path)
		# 	if not self.cap.isOpened():
		# 		QtWidgets.QMessageBox.critical(self, "Open failed", f"Could not open video: {self.data.video_path}")
		# 		return
		# 	total = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))

		# Scrubber range + time label
		self.scrub.blockSignals(True)
		self.scrub.setRange(0, max(0, total - 1))
		self.scrub.setValue(0)
		self.scrub.blockSignals(False)
		self._update_time_label(0, total)

		# Show first frame and full redraw
		self.cur_idx = 0
		self._show_video_frame(0)
		self.render_current()

	def _load_depth_pack(self, path: str):
		"""Load depth frames from NPZ or NPY. Returns (N,H,W) uint16 or None."""
		import zipfile
		if not (isinstance(path, str) and os.path.isfile(path)):
			print(f"[Review] depth pack not found: {path}")
			return None
		try:
			if os.path.getsize(path) == 0:
				print(f"[Review] depth pack is empty: {path}")
				return None
		except OSError:
			return None

		# Try NPZ first
		try:
			with np.load(path, allow_pickle=False) as pack:
				key = "depth_u16" if "depth_u16" in pack.files else (pack.files[0] if pack.files else None)
				if key is None:
					print(f"[Review] NPZ has no arrays: {path}")
					return None
				arr = pack[key]
		except zipfile.BadZipFile:
			# Fall back to NPY (some sessions might have been saved with np.save by mistake)
			try:
				arr = np.load(path, allow_pickle=False)
				print(f"[Review] Loaded NPY instead of NPZ: {path}")
			except Exception as e:
				print(f"[Review] Failed to load depth pack: {e}")
				return None
		except Exception as e:
			print(f"[Review] NPZ open failed: {e}")
			return None

		# Normalize to (N,H,W) uint16
		if arr.ndim == 2:
			arr = arr[None, ...]
		if arr.ndim != 3:
			print(f"[Review] Unexpected depth ndim={arr.ndim} (want 3)")
			return None
		if arr.dtype != np.uint16:
			try:
				arr = arr.astype(np.uint16, copy=False)
			except Exception:
				print(f"[Review] Could not cast dtype {arr.dtype} to uint16")
				return None
		if arr.size == 0 or arr.shape[0] == 0:
			print(f"[Review] Empty depth pack: shape={arr.shape}")
			return None

		print(f"[Review] Depth pack OK: shape={arr.shape}, dtype={arr.dtype}")
		return arr
	
	def _frame_meta(self, idx: int) -> dict:
		if not self.data.meta: return {}
		idx = max(0, min(idx, len(self.data.meta)-1))
		return self.data.meta[idx] or {}

	# ---------------- Playback ----------------
	def _fps(self) -> float:
		if self.cap is None:
			return 30.0
		fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
		return 1.0 if fps <= 1e-6 else fps

	def _on_play_toggled(self, playing: bool):
		if playing:
			self.btn_play.setText("Pause")
			self.timer.start(int(1000.0 / max(1.0, self._fps())))
		else:
			self.btn_play.setText("Play")
			self.timer.stop()

	def _on_accum_toggled(self, checked: bool):
		self.accumulate_enabled = bool(checked)
		self.render_current()
	
	def _on_fade_toggled(self, checked: bool):
		self.fade_enabled = bool(checked)
		self.render_current()

	def _on_tick(self):
		# depth-only path
		if self.data.depth_frames is None: return
		idx = min(self.cur_idx + 1, self.data.depth_frames.shape[0]-1)
		self.cur_idx = idx

		self.render_current()

		self.scrub.blockSignals(True); self.scrub.setValue(idx); self.scrub.blockSignals(False)
		total = self.data.depth_frames.shape[0]
		self._update_time_label(idx, total)

	def _on_scrub(self, idx: int):
		self.cur_idx = int(idx)
		
		if self.data.depth_frames is None: return
		self.render_current()

		total = self.data.depth_frames.shape[0]
		self._update_time_label(self.cur_idx, total)

	def _update_time_label(self, idx: int, total: int):
		fps = self._fps()
		cur_s = idx / max(1.0, fps)
		tot_s = total / max(1.0, fps)
		def mmss(t):
			return f"{int(t//60):02d}:{int(t%60):02d}"
		self.lbl_time.setText(f"{mmss(cur_s)} / {mmss(tot_s)}")

	def keyPressEvent(self, e: QtGui.QKeyEvent):
		if self.data.depth_frames is None and self.cap is None:
			return super().keyPressEvent(e)
		key = e.key()
		step = 1
		if e.modifiers() & QtCore.Qt.ShiftModifier:
			step = 5  # hold Shift for bigger steps
		if key == QtCore.Qt.Key_Right:
			new_idx = min(self.scrub.maximum(), self.cur_idx + step)
			self.scrub.setValue(new_idx)  # will trigger _on_scrub
			return
		elif key == QtCore.Qt.Key_Left:
			new_idx = max(0, self.cur_idx - step)
			self.scrub.setValue(new_idx)
			return
		return super().keyPressEvent(e)

	# ---------------- Overlays (Video) ----------------
	def _make_base_image(self, idx: int) -> np.ndarray:
		if self.data.depth_frames is None:
			return np.zeros((480,640,3), np.uint8)
		depth_u16 = self.data.depth_frames[idx]
		mode = self.cmb_colour.currentText()
		if mode in ["Ball Points", "Region"]:
			d = depth_u16.astype(np.float32) * float(self.data.depth_scale or 1e-3)
			g = np.zeros_like(d, np.float32)
			if np.any(d > 0):
				v = d[d>0]
				lo, hi = np.percentile(v, [2, 98])
				rng = max(1e-6, hi - lo)
				g[d>0] = np.clip((d[d>0]-lo)/rng, 0, 1)
			g8 = (g*255).astype(np.uint8)
			output = cv2.cvtColor(g8, cv2.COLOR_GRAY2BGR)
		else:
			# Depth / Region both start from coloured depth
			output = colourise_depth(depth_u16, float(self.data.depth_scale or 1e-3))
		return output

	def _render_video_with_overlays(self, frame_bgr: np.ndarray, idx: int):
		# base is always greyscale; we add mode-specific tints
		img = self._make_base_image(idx)
		H, W, _ = img.shape

		# Grab per-frame meta
		m = self._meta_at(idx) or {}

		mode = self.cmb_colour.currentText()

		if mode == "Ball Points":
			# determine center + radius
			meas = m.get("meas_px")
			r = int(m.get("pred_r_px") or m.get("exp_r_px") or 20)
			if meas is not None:
				cx, cy = int(meas[0]), int(meas[1])
				# blue disc tint
				mask = np.zeros((H, W), np.uint8)
				cv2.circle(mask, (cx, cy), max(3, r), 255, -1, lineType=cv2.LINE_AA)
				blue = np.zeros_like(img); blue[:,:,0] = 255  # BGR: blue channel
				img = np.where(mask[...,None] > 0, blue, img)
		elif mode == "Region":
			# tint ROI pixels green
			if self.data.table_plane is not None and self.data.intrinsics is not None and hasattr(self.data, "roi_uv") and self.data.roi_uv:
				# project current frame to plane once to build a mask
				intr = self.data.intrinsics
				scale = float(self.data.depth_scale or 0.001)
				depth_u16 = self.data.depth_frames[idx]
				P = _depth_to_points(depth_u16, intr, scale, 2)
				if P is not None and P.size:
					pl = self.data.table_plane
					u_hat = pl.u / (np.linalg.norm(pl.u)+1e-9)
					v_hat = pl.v / (np.linalg.norm(pl.v)+1e-9)
					D = P - pl.p0[None,:]
					U = D @ u_hat
					V = D @ v_hat
					from matplotlib.path import Path as MplPath
					poly = np.asarray(self.data.roi_uv, float)
					inside = MplPath(poly).contains_points(np.c_[U, V])  # boolean over valid points only

					# map back to image (valid points correspond to non-zero depth)
					depth_u16 = self.data.depth_frames[idx]
					valid = (depth_u16 > 0).reshape(-1)
					mask_flat = np.zeros(valid.shape[0], np.uint8)
					mask_flat[valid] = inside.astype(np.uint8)
					mask = mask_flat.reshape(depth_u16.shape)

					green = np.zeros_like(img); green[:,:,1] = 255
					img = np.where(mask[...,None] > 0, green, img)

		# Onion-skin/ghost overlays remain as you had:
		j0 = 0 if self.chk_accum.isChecked() else idx
		j1 = idx
		total = max(1, j1 - j0 + 1)
		for t in range(j0, j1+1):
			mm = self._meta_at(t) or {}
			age = (j1 - t)
			alpha = max(0.15, 1.0 - (age / max(1.0, total)))
			# measured center dot
			meas = mm.get("meas_px") or mm.get("ball_px")
			if meas is not None:
				cx, cy = int(meas[0]), int(meas[1])
				cv2.circle(img, (cx, cy), 3, (0, int(255*alpha), 0), 2, lineType=cv2.LINE_AA)
			# ghost circle
			if self.chk_ghost.isChecked():
				pred_px = mm.get("pred_px")
				pred_r  = mm.get("pred_r_px") or mm.get("pred_radius_px")
				if pred_px is not None and pred_r is not None:
					g = int(220*alpha)
					cv2.circle(img, (int(pred_px[0]), int(pred_px[1])), int(pred_r), (g,g,g), 1, lineType=cv2.LINE_AA)

		# Plane & predicted path overlays on the current frame
		if self.data.table_plane is not None and self.data.intrinsics is not None:
			pl = self.data.table_plane
			K  = self.data.intrinsics
			# Draw plane quad when toggled
			if self.chk_plane.isChecked():
				hx = 0.5*float(getattr(pl, "width_m", 0.7))
				hz = 0.5*float(getattr(pl, "length_m", 0.7))
				corners = np.array([
					pl.p0 + (+hx)*pl.u + (+hz)*pl.v,
					pl.p0 + (-hx)*pl.u + (+hz)*pl.v,
					pl.p0 + (-hx)*pl.u + (-hz)*pl.v,
					pl.p0 + (+hx)*pl.u + (-hz)*pl.v
				], dtype=float)
				uv = project_points_px(corners, K).astype(int)
				for i in range(4):
					p1 = tuple(uv[i]); p2 = tuple(uv[(i+1)%4])
					cv2.line(img, p1, p2, (180,180,255), 1, lineType=cv2.LINE_AA)
				# axes cross at p0
				# cross = pl.p0[None,:] + 0.04*np.array([[+1,0,0],[-1,0,0],[0,0,+1],[0,0,-1]], float)
				# uvc = project_points_px(cross, K).astype(int)
				# for u,v in uvc:
				# 	cv2.drawMarker(img, (u, v), (180,180,255), markerType=cv2.MARKER_TILTED_CROSS, markerSize=10, thickness=1)

			# Predicted path in pixels (project pred_world if present)
			if self.chk_path.isChecked():
				path3d = self._get_path_segment_up_to(idx)
				if path3d:
					P = np.asarray(path3d, float)
					uv = project_points_px(P, K).astype(int)
					for i in range(len(uv)-1):
						cv2.line(img, tuple(uv[i]), tuple(uv[i+1]), (200,200,200), 1, lineType=cv2.LINE_AA)
		else:
			print(self.data.table_plane, self.data.intrinsics)

		# Push to QLabel
		qimg = bgr_np_to_qimage(img)
		self.lbl_video.setPixmap(QtGui.QPixmap.fromImage(qimg).scaled(
			self.lbl_video.width(), self.lbl_video.height(),
			QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))
	
	def _redraw_projected_from_depth(self, idx: int, pts_plane: Optional[np.ndarray]):
		if pts_plane is None or pts_plane.size == 0:
			for it in (self.sp_uv, self.sp_un, self.sp_vn):
				it.setData([], [])
			for it in (self.curve_uv, self.curve_un, self.curve_vn):
				it.setData([], [])
			return

		U, N, V = pts_plane[:,0], pts_plane[:,1], pts_plane[:,2]

		# base greyscale
		brushes = pg.mkBrush(230, 230, 230, 230)
		self.sp_uv.setData(V, U, brush=brushes, pen=None, size=3)  # x=v, y=u to match labels
		self.sp_un.setData(N, U, brush=brushes, pen=None, size=3)
		self.sp_vn.setData(N, V, brush=brushes, pen=None, size=3)

		mode = self.cmb_colour.currentText()
		m = self._meta_at(idx) or {}

		# Ball points (bright blue inside ball disc around measured UV)
		if mode == "Ball points":
			cpx = m.get("meas_px")  # pixel centre, but for review we try to use world if available
			ball_xyz = m.get("ball_world") or m.get("pred_world")
			r_px = m.get("ball_radius_px") or 20

			if ball_xyz is not None and self.data.table_plane is not None:
				P = np.asarray(ball_xyz, float).reshape(1,3)
				D = P - self.data.table_plane.p0[None,:]
				R = self._plane_R()
				UVN_c = (D @ R).reshape(3,)
				u0, n0, v0 = float(UVN_c[0]), float(UVN_c[1]), float(UVN_c[2])

				# make a metres-ish ball radius: approximate from pixels via depth if available
				rad = max(0.03, min(0.15, 0.08))  # 8 cm fallback envelope
				inside_disc = ((U - u0)**2 + (V - v0)**2) <= (rad*rad)

				# Blue for ball, dim grey elsewhere
				br_ball = pg.mkBrush(60, 180, 255, 240)
				br_bg   = pg.mkBrush(200, 200, 200, 100)
				br_list = [br_ball if inside else br_bg for inside in inside_disc.tolist()]
				self.sp_uv.setData(V, U, brush=br_list, pen=None, size=3)
				# keep UN/VN greyscale

		# Region (ROI) in green, grey elsewhere
		elif mode == "Region" and self.data.table_plane is not None:
			pl = self.data.table_plane
			hx = getattr(pl, 'width_m', 1.5) * 0.5
			hz = getattr(pl, 'length_m', 2.7) * 0.5
			inside = (np.abs(U) <= hx) & (np.abs(V) <= hz)
			br_roi  = pg.mkBrush(120, 230, 120, 230)
			br_bg   = pg.mkBrush(200, 200, 200, 120)
			br_list = [br_roi if b else br_bg for b in inside.tolist()]
			self.sp_uv.setData(V, U, brush=br_list, pen=None, size=3)

		# Path overlays (if available)
		if self.chk_path.isChecked():
			path_pts = self._get_path_segment_up_to(idx)
			if path_pts:
				P = np.asarray(path_pts, float)
				if self.data.table_plane is not None:
					D = P - self.data.table_plane.p0[None,:]
					R = self._plane_R()
					UVN_p = D @ R
				else:
					UVN_p = P
				self.curve_uv.setData(UVN_p[:,2], UVN_p[:,0])  # v,u
				self.curve_un.setData(UVN_p[:,1], UVN_p[:,0])  # n,u
				self.curve_vn.setData(UVN_p[:,1], UVN_p[:,2])  # n,v
			else:
				for it in (self.curve_uv, self.curve_un, self.curve_vn):
					it.setData([], [])
		else:
			for it in (self.curve_uv, self.curve_un, self.curve_vn):
				it.setData([], [])

	def _redraw_3d_from_depth(self, idx: int):
		# Fallbacks instead of bailing
		depth_ok = self.data.depth_frames is not None and 0 <= idx < self.data.depth_frames.shape[0]
		intr = self.data.intrinsics or Intrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0)
		scale = float(self.data.depth_scale or 0.001)

		if not depth_ok:
			# show empty but do not return early
			self.gl_cloud.setData(pos=np.zeros((0,3)))
			self.gl_path.setData(pos=np.zeros((0,3)))
			print("[3D] Missing depth frame or idx OOB")
			return None

		depth_u16 = self.data.depth_frames[idx]
		P = _depth_to_points(depth_u16, intr, scale, 2)
		if P is None or P.size == 0:
			self.gl_cloud.setData(pos=np.zeros((0,3)))
			self.gl_path.setData(pos=np.zeros((0,3)))
			print("[3D] No valid points from depth")
			return None

		# Colouring
		mode = self.cmb_colour.currentText()
		rgba = np.ones((P.shape[0], 4), float)
		inside_full, P = _roi_mask_points_world(P, self.data.table_plane, self.data._roi)

		if mode == "Depth":
			z = P[:,2].astype(np.float32)
			z0, z1 = np.percentile(z, [2.0, 98.0])
			z = np.clip((z - z0) / max(1e-6, (z1 - z0)), 0.0, 1.0)

			rgba[:,0] = z
			rgba[:,1] = 1.0 - np.abs(z - 0.5) * 2.0
			rgba[:,2] = 1.0 - z

		elif mode == "Region":
			rgba[inside_full,:3] = [0.2, 1.0, 0.2]

		elif mode == "Ball Points":
			rgba[inside_full,:3] = [0.2, 1.0, 0.2]
		
		if self.fade_enabled:
			p0 = self.data.table_plane.p0
			r = np.linalg.norm(P - p0[None, :], axis=1)
			# 0m→1.0, 8m→~0.1 (tweak floor if you want)
			a = 1.0 - (r / 3.0)
			a = np.clip(a, 0.1, 0.6)
			a[inside_full] = 1.0
			rgba[:,3] = a

		self.gl_cloud.setData(pos=P, color=rgba)

		# 3D path
		if self.chk_path.isChecked():
			path_pts = self._get_path_segment_up_to(idx)
			if path_pts:
				self.gl_path.setData(pos=np.asarray(path_pts, float))
			else:
				self.gl_path.setData(pos=np.zeros((0,3)))
		else:
			self.gl_path.setData(pos=np.zeros((0,3)))

		return P

	def _show_video_frame(self, idx: int):
		"""Seek to frame idx, render from depth (preferred) or MP4, and display with overlays."""
		idx = max(0, int(idx))
		self.cur_idx = min(idx, self.scrub.maximum())

		# Depth-only path
		if self.data.depth_frames is None: return
		frame_bgr = self._make_base_image(self.cur_idx)
		self._render_video_with_overlays(frame_bgr, self.cur_idx)
		total = int(self.data.depth_frames.shape[0])
		self._update_time_label(self.cur_idx, total)

	# ---------------- 3D & Projected ----------------
	def render_current(self):
		if self.data.meta is not None:
			depth_u16 = self.data.depth_frames[self.cur_idx]

			tab = self.tabs.currentIndex()
			if tab == 0:
				self._render_video_with_overlays(depth_u16, self.cur_idx)
			else:
				pts = self._redraw_3d_from_depth(self.cur_idx)
				
				if tab == 2:
					self._redraw_projected_from_depth(self.cur_idx, pts)

	def _plane_R(self) -> np.ndarray:
		# Build [u n v] from plane
		pl = self.data.table_plane
		if pl is None:
			return np.eye(3)
		return np.column_stack([pl.u, pl.n, pl.v])

	# ---------------- Utilities ----------------
	def _meta_at(self, idx: int) -> Optional[Dict]:
		if not self.data.meta:
			return None
		i = max(0, min(idx, len(self.data.meta)-1))
		return self.data.meta[i]

	def _get_path_segment_up_to(self, idx: int) -> Optional[List[List[float]]]:
		"""Return list of 3D points (world) representing predicted/measured path up to idx.
		Supports two meta layouts:
		1) Per-frame key 'pred_world' = [x,y,z] (single point per frame)
		2) Global key in meta[0]: 'predicted_path' = Nx3 list
		"""
		if not self.data.meta:
			return None
		# Global path
		g = self.data.meta[0].get("predicted_path")
		if isinstance(g, list) and len(g) and isinstance(g[0], (list, tuple)):
			N = min(idx+1, len(g)) if self.chk_accum.isChecked() else 1
			return g[:N]
		# Accumulate per-frame
		pts = []
		N = idx+1 if self.chk_accum.isChecked() else 1
		j0 = 0 if self.chk_accum.isChecked() else idx
		for j in range(j0, min(len(self.data.meta), idx+1)):
			m = self.data.meta[j]
			p = m.get("pred_world") or m.get("ball_world")
			if p is not None:
				pts.append([float(p[0]), float(p[1]), float(p[2])])
		return pts

	def _clear_ball_ghosts(self):
		if not hasattr(self, "_gl_ball_ghosts"):
			self._gl_ball_ghosts = []
		for it in self._gl_ball_ghosts:
			try:
				self.gl_view.removeItem(it)
			except Exception:
				pass
		self._gl_ball_ghosts.clear()

	def _add_ball_sphere(self, center_w, radius_m, color_rgba):
		# create a shaded sphere and add to the GL view
		try:
			import pyqtgraph.opengl as gl
			md = gl.MeshData.sphere(rows=16, cols=24, radius=1.0)
			item = gl.GLMeshItem(meshdata=md, smooth=True, color=color_rgba, shader='shaded', glOptions='opaque')
			item.translate(float(center_w[0]), float(center_w[1]), float(center_w[2]))
			item.scale(float(radius_m), float(radius_m), float(radius_m))
			self.gl_view.addItem(item)
			self._gl_ball_ghosts.append(item)
		except Exception:
			pass

	# def _set_plane_from_overlay(self, overlay: dict):
	# 	"""overlay: {'p0','u','v','normal'} in world coords."""
	# 	self.plane_overlay = overlay.copy()
	# 	n = np.asarray(overlay['normal'], float).reshape(3)
	# 	n /= (np.linalg.norm(n) + 1e-12)
	# 	p0 = np.asarray(overlay['p0'], float).reshape(3)
	# 	self.plane_n = n
	# 	self.plane_d = -float(n @ p0)
# ---------------- Convenience launcher ----------------
if __name__ == "__main__":
	import sys
	app = QtWidgets.QApplication(sys.argv)
	w = ReviewWizard()
	w.resize(1280, 720)
	w.show()
	sys.exit(app.exec_())
