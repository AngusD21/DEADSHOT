from collections import deque
import os, json, math, cv2, numpy as np
import time
from dataclasses import dataclass
from typing import Optional, List, Dict, Tuple
from pathlib import Path
import re
import traceback

from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
import pyqtgraph.opengl as gl

from Ball_Tracking.graphics_objects import AspectImageView, AxisGlyph, CollapsibleCard, TimelineBar, _expected_ball_radius_px, _mask_radius_from_plane_center, bgr_np_to_qimage
from Ball_Tracking.plane_math import (
	_plane_corners_world,
	_roi_corners_world,
	_roi_mask_points_world,
	_roi_square_uv_poly,
	colourise_depth,
	project_points_px,
	project_points_px_masked,
	_project_uvn,
	TablePlane,
	roi_mask_points_world,
)
from Ball_Tracking.ekf import KalmanFilter3D, EKF3DDrag, BallisticLSQ
from Ball_Tracking.plane_wizard import _depth_to_points_decimate
from Ball_Tracking.predictor_testing import integrate_predictor_test_with_wizard

PLANE_W = "Assets/PLANE_W.png"
PLAY_W = "Assets/PLAY_W.png"
WIZARD_W = "Assets/WIZARD_W.png"

# Review capture
PREBUFFER_SEC = 1.0
POSTBUFFER_SEC = 0.5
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
		# self.pre_len = int(PREBUFFER_SEC * fps / self.keep_every)
		self.post_len = int(POSTBUFFER_SEC * fps / self.keep_every)
		# self.prebuffer = deque(maxlen=self.pre_len)
		# self.meta_pre = deque(maxlen=self.pre_len)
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
		
		# Add this flag to prevent duplicate prebuffer addition
		self._prebuffer_copied = False

	def _maybe_keep(self):
		self.counter += 1
		if self.counter >= self.keep_every:
			self.counter = 0
			return True
		return False

	def tick(self, depth_image_u16, meta_dict):
		if not self.enabled: 
			return
		if not self._maybe_keep(): 
			return
		
		# If recording is active, add to main frames
		if self.active:
			self.frames.append(depth_image_u16.copy())
			self.meta.append(dict(meta_dict))
			
			if meta_dict.get("meas_px") is not None:
				self.detected_frame_count += 1
		# else:
		# 	# Not recording yet - maintain prebuffer
		# 	self.prebuffer.append(depth_image_u16.copy())
		# 	self.meta_pre.append(dict(meta_dict))

	def start(self):
		if not self.enabled or self.active: 
			return
		
		self.active = True
		
		# Copy prebuffer to frames
		# self.frames = list(self.prebuffer)
		# self.meta = list(self.meta_pre)
		
		# Set flag so future tick() calls don't add prebuffer frames again
		self._prebuffer_copied = True

	def stop_and_render(self):
		if not (self.enabled and self.active):
			self.active = False
			self._prebuffer_copied = False  # Reset for next capture
			return

		timestamp = time.strftime("%Y%m%d_%H%M%S")
		sess_dir = os.path.join(self.out_dir, f"session_{timestamp}")
		os.makedirs(sess_dir, exist_ok=True)

		# Build session header on meta[0]
		if len(self.meta) > 0:
			m0 = self.meta[0]
			m0.setdefault("depth_scale", float(self.depth_scale))
			m0.setdefault("detect_type", str(self.detect_type))
			intr_json = _coerce_intrinsics_for_json(self.intrinsics)
			if intr_json: m0.setdefault("intrinsics", intr_json)

			if getattr(self, "_plane", None):
				pl = self._plane
				m0.setdefault("pl_p0", list(map(float, pl.p0)))
				m0.setdefault("pl_u",  list(map(float, pl.u)))
				m0.setdefault("pl_v",  list(map(float, pl.v)))
				m0.setdefault("pl_n",  list(map(float, pl.n)))
				if hasattr(pl, "width_m"):  m0.setdefault("pl_w", float(pl.width_m))
				if hasattr(pl, "length_m"): m0.setdefault("pl_l", float(pl.length_m))

			if getattr(self, "_roi", None):
				for k in ("y_min","y_max","x_extend","z_extend","mirror_x","mirror_z"):
					if k in self._roi: m0.setdefault(k, _json_clean(self._roi[k]))

			if self.mode: m0["mode"] = self.mode

			m0["detected_frame_count"] = int(self.detected_frame_count)
			m0["saved_frame_count"] = int(len(self.frames))
			m0["fps_saved"] = float(self.fps)

		# Depth stack
		if len(self.frames) > 0:
			depth_npz = os.path.join(sess_dir, "depth_frames.npz")
			arr = np.stack(self.frames, axis=0).astype(np.uint16)
			np.savez_compressed(depth_npz, depth_u16=arr)

		# Meta with EKF summary
		meta_path = os.path.join(sess_dir, "meta.json")
		ekf_active = 0
		ekf_pred_cnt = 0
		intercepts = 0
		for md in self.meta:
			if isinstance(md, dict):
				if "ekf_pred" in md: ekf_pred_cnt += 1
				if "intercept_t" in md and md["intercept_t"] is not None: intercepts += 1
		
		summary = {
			"ekf_active_frames": ekf_active,
			"ekf_pred_frames": ekf_pred_cnt,
			"intercepts_predicted": intercepts,
		}
		
		if len(self.meta) > 0:
			self.meta[0].setdefault("session_summary", summary)

		with open(meta_path, "w", encoding="utf-8") as f:
			json.dump(_json_clean(self.meta), f, indent=2)

		print(f"[REVIEW] Saved {len(self.frames)} frames ({self.detected_frame_count} detected) to {sess_dir}")
		print(f"[REVIEW] Metadata saved to {meta_path}")

		# Reset capture
		self.active = False
		self.frames.clear()
		self.meta.clear()
		self.detected_frame_count = 0
		self._prebuffer_copied = False  # Reset flag for next capture

	def set_table_plane(self, overlay: TablePlane, roi: dict, mode: str):
		self._plane = overlay
		self._roi = roi
		self.mode = mode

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
		self.accumulate_balls = True
		self.accumulate_traj = False
		self.history_len = 50
		self._hist_balls = [] 
		self._hist_traj3d = []
		self._traj_items = []  
		self.fade_enabled = True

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

		# Header with stage info
		header = QtWidgets.QHBoxLayout()
		self.lbl_state = QtWidgets.QLabel("State: IDLE")
		self.lbl_state.setStyleSheet("font-weight: bold; font-size: 12pt;")
		header.addWidget(self.lbl_state)
		header.addStretch()
		
		vlay = QtWidgets.QVBoxLayout(tab_video); vlay.setContentsMargins(0,0,0,0); vlay.setSpacing(6)
		self.lbl_video = QtWidgets.QLabel(); self.lbl_video.setAlignment(QtCore.Qt.AlignCenter)
		self.lbl_video.setStyleSheet("background:#000;")
		self.lbl_video.setMinimumSize(640, 480)
		vlay.addLayout(header)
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
		# UV (top-down)
		tab_uv = QtWidgets.QWidget()
		luv = QtWidgets.QVBoxLayout(tab_uv); luv.setContentsMargins(0,0,0,0); luv.setSpacing(6)
		self.plot_uv = pg.PlotWidget()
		self.sp_uv = pg.ScatterPlotItem(size=3, pxMode=True)
		self.plot_uv.addItem(self.sp_uv)
		self.curve_uv = pg.PlotDataItem(pen=pg.mkPen(0, 255, 255, 230, width=2))  # traj
		self.plot_uv.addItem(self.curve_uv)
		self.ball_uv  = pg.PlotDataItem(pen=pg.mkPen(64, 204, 255, 200, width=2)) # ball circle
		self.plot_uv.addItem(self.ball_uv)
		self.plot_uv.setLabel('bottom', 'v (m)'); self.plot_uv.setLabel('left', 'u (m)')
		luv.addWidget(self.plot_uv, 1)
		self.tabs.addTab(tab_uv, "Projected: Top Down")

		# U–N (side)
		tab_un = QtWidgets.QWidget()
		lun = QtWidgets.QVBoxLayout(tab_un); lun.setContentsMargins(0,0,0,0); lun.setSpacing(6)
		self.plot_un = pg.PlotWidget()
		self.sp_un = pg.ScatterPlotItem(size=3, pxMode=True)
		self.plot_un.addItem(self.sp_un)
		self.curve_un = pg.PlotDataItem(pen=pg.mkPen(0, 255, 255, 230, width=2))
		self.plot_un.addItem(self.curve_un)
		self.ball_un  = pg.PlotDataItem(pen=pg.mkPen(64, 204, 255, 200, width=2))
		self.plot_un.addItem(self.ball_un)
		self.plot_un.setLabel('bottom', 'n (m)'); self.plot_un.setLabel('left', 'u (m)')
		lun.addWidget(self.plot_un, 1)
		self.tabs.addTab(tab_un, "Projected: X")

		# V–N (front)
		tab_vn = QtWidgets.QWidget()
		lvn = QtWidgets.QVBoxLayout(tab_vn); lvn.setContentsMargins(0,0,0,0); lvn.setSpacing(6)
		self.plot_vn = pg.PlotWidget()
		self.sp_vn = pg.ScatterPlotItem(size=3, pxMode=True)
		self.plot_vn.addItem(self.sp_vn)
		self.curve_vn = pg.PlotDataItem(pen=pg.mkPen(0, 255, 255, 230, width=2))
		self.plot_vn.addItem(self.curve_vn)
		self.ball_vn  = pg.PlotDataItem(pen=pg.mkPen(64, 204, 255, 200, width=2))
		self.plot_vn.addItem(self.ball_vn)
		self.plot_vn.setLabel('bottom', 'n (m)'); self.plot_vn.setLabel('left', 'v (m)')
		lvn.addWidget(self.plot_vn, 1)
		self.tabs.addTab(tab_vn, "Projected: Z")

		# --- Predictor Test Panel Integration ---
		try:
			QtCore.QTimer.singleShot(100, lambda: integrate_predictor_test_with_wizard(self))
		except Exception as e:
			print(f"Could not load Predictor Test panel: {e}")

		# --- onion-skin pools for traj history (2D) ---
		self._traj2d_uv = []   
		self._traj2d_un = []
		self._traj2d_vn = []

		# 2D onion-skin pools for balls (UV/UN/VN)
		self._ball2d_uv = []   
		self._ball2d_un = []
		self._ball2d_vn = []

		# ---------- Plane polygons (UV / UN / VN) ----------
		plane_pen = pg.mkPen(0, 200, 255, 180, width=2)
		self.uv_plane_poly = pg.PlotDataItem(pen=plane_pen)
		self.un_plane_poly = pg.PlotDataItem(pen=plane_pen)
		self.vn_plane_poly = pg.PlotDataItem(pen=plane_pen)
		self.plot_uv.addItem(self.uv_plane_poly)
		self.plot_un.addItem(self.un_plane_poly)
		self.plot_vn.addItem(self.vn_plane_poly)
		try:
			self.uv_plane_poly.setZValue(20)
			self.un_plane_poly.setZValue(20)
			self.vn_plane_poly.setZValue(20)
		except Exception:
			pass

		# ---------- ROI wireframes (UV / UN / VN) ----------
		roi_pen = pg.mkPen(255, 0, 180, 210, width=2)
		self.uv_roi = pg.PlotDataItem(pen=roi_pen)
		self.un_roi = pg.PlotDataItem(pen=roi_pen)
		self.vn_roi = pg.PlotDataItem(pen=roi_pen)
		self.plot_uv.addItem(self.uv_roi)
		self.plot_un.addItem(self.un_roi)
		self.plot_vn.addItem(self.vn_roi)
		try:
			self.uv_roi.setZValue(21)
			self.un_roi.setZValue(21)
			self.vn_roi.setZValue(21)
		except Exception:
			pass


		# DEBUG
		# self.debug_viewer = DetectionDebugViewer()
		# self.tabs.addTab(self.debug_viewer, "Detection Debug")

		# Scrubber + controls
		ctrl = QtWidgets.QHBoxLayout(); ctrl.setContentsMargins(0,0,0,0); ctrl.setSpacing(8)
		self.btn_play = QtWidgets.QPushButton("Play"); self.btn_play.setCheckable(True)
		self.lbl_time = QtWidgets.QLabel("00:00 / 00:00"); self.lbl_time.setMinimumWidth(120)
		self.btn_restart = QtWidgets.QPushButton("Restart"); self.btn_restart.setCheckable(True)
		ctrl.addWidget(self.btn_play)
		ctrl.addWidget(self.btn_restart)
		ctrl.addStretch(1)
		ctrl.addWidget(self.lbl_time)
		left.addLayout(ctrl)

		self.timeline = TimelineBar()
		self.scrub = QtWidgets.QSlider(QtCore.Qt.Horizontal)
		self.scrub.setRange(0, 0)
		self.scrub.setSingleStep(1)
		left.addWidget(self.scrub)
		left.addWidget(self.timeline) 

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
			small_logo.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
			small_logo.setMinimumWidth(pm.width())
	
		for ch in " REVIEW WIZARD ":
			lbl = QtWidgets.QLabel(ch); lbl.setObjectName("titleLabel"); spaced.addWidget(lbl, 1, QtCore.Qt.AlignCenter)
		spaced.addWidget(small_logo, 1, QtCore.Qt.AlignCenter)
		spaced.addWidget(QtWidgets.QLabel(' '), 1, QtCore.Qt.AlignCenter)
		right.addLayout(spaced)

		# Load row
		self.btn_load = QtWidgets.QPushButton("Load…")
		right.addWidget(self.btn_load)

		# Options card
		# Create stacked widget to switch between Display Options and Predictor Test
		self.context_stack = QtWidgets.QStackedWidget()
		
		# Page 0: Display Options (default for most tabs)
		opts = QtWidgets.QGroupBox("Display Options")
		f = QtWidgets.QFormLayout(opts); f.setLabelAlignment(QtCore.Qt.AlignLeft)

		# Colour by
		self.cmb_colour = QtWidgets.QComboBox()
		self.cmb_colour.addItems(["Depth", "Region", "Ball Points", "Prediction", "Depth Band", "Band + Pred", "Band + Pred + Height"])  # applies where relevant
		f.addRow("Colour by", self.cmb_colour)

		# Toggles
		self.chk_plane   = QtWidgets.QCheckBox("Draw table plane")
		self.chk_roi    = QtWidgets.QCheckBox("Draw ROI")
		self.chk_path    = QtWidgets.QCheckBox("Draw predicted path")
		self.chk_draw_balls   = QtWidgets.QCheckBox("Draw ball")
		self.chk_accum_balls   = QtWidgets.QCheckBox("Accumulate Balls")
		self.chk_accum_traj   = QtWidgets.QCheckBox("Accumulate Trajectories")
		self.chk_fade   = QtWidgets.QCheckBox("Fade by distance")
		self.chk_track   = QtWidgets.QCheckBox("Track Ball")
		self.chk_accum_traj.setChecked(False)
		self.chk_roi.setChecked(False)
		for c in (self.chk_plane, self.chk_path, self.chk_draw_balls, self.chk_accum_balls, self.chk_fade, self.chk_track):
			c.setChecked(True)
		for c in (self.chk_plane, self.chk_path, self.chk_draw_balls, self.chk_accum_balls, self.chk_fade, self.chk_track, self.chk_accum_traj, self.chk_roi):
			f.addRow(c)
		
		self.context_stack.addWidget(opts)  # Index 0
		
		# Page 1: Predictor Test Panel (for UV tab)
		# This will be populated by integrate_predictor_test_with_wizard
		self.predictor_test_placeholder = QtWidgets.QWidget()
		self.context_stack.addWidget(self.predictor_test_placeholder)  # Index 1
		
		right.addWidget(self.context_stack)

		right.addStretch(1)

		# Return button bottom
		self.btn_return = QtWidgets.QPushButton("← Return to Main UI")
		right.addWidget(self.btn_return)

		# initial state
		self.tabs.currentChanged.connect(self._on_tab_changed)
		right_panel.setFixedWidth(360)

		self._auto_load_latest_capture()

	def _on_tab_changed(self, idx: int):
		# Switch right panel context based on tab
		# If Predictor Test tab is active, show predictor controls
		tab_widget = self.tabs.widget(idx)
		if hasattr(self, 'predictor_test_tab') and tab_widget is self.predictor_test_tab:
			self.context_stack.setCurrentIndex(1)  # Predictor test controls
		else:
			self.context_stack.setCurrentIndex(0)  # Display options
			
		if hasattr(self, "scrub"):
			self.scrub.blockSignals(True)
			self.scrub.setValue(self.cur_idx)
			self.scrub.blockSignals(False)
		self.render_current()

	def _wire_events(self):
		self.btn_return.clicked.connect(self.request_return.emit)
		self.btn_load.clicked.connect(self._on_load)

		self.btn_play.toggled.connect(self._on_play_toggled)
		self.btn_restart.toggled.connect(self._on_restart)
		self.scrub.valueChanged.connect(self._on_scrub)

		# repaint on toggles
		self.cmb_colour.currentIndexChanged.connect(lambda _: self.render_current())
		self.chk_plane.toggled.connect(lambda _: self.render_current())
		self.chk_track.toggled.connect(lambda _: self.render_current())
		self.chk_path.toggled.connect(lambda _: self.render_current())
		self.chk_draw_balls.toggled.connect(lambda _: self.render_current())
		self.chk_roi.toggled.connect(lambda _: self.render_current())
		self.chk_accum_balls.toggled.connect(self._on_accum_balls_toggled)
		self.chk_accum_traj.toggled.connect(self._on_accum_traj_toggled)
		self.chk_fade.toggled.connect(self._on_fade_toggled)

	# ---------------- Load & session ----------------
	def _load_session_dir(self, sess_dir: str) -> bool:
		meta = os.path.join(sess_dir, "meta.json")
		video = os.path.join(sess_dir, "review.mp4")
		depth_npz = os.path.join(sess_dir, "depth_frames.npz")  # optional

		if not os.path.exists(meta):
			QtWidgets.QMessageBox.warning(self, "Missing file", "meta.json not found in the selected folder.")
			return False

		has_video = os.path.exists(video)
		has_depth_pack = os.path.exists(depth_npz)

		if not (has_video or has_depth_pack):
			QtWidgets.QMessageBox.warning(
				self, "Missing files",
				"Need either review.mp4 or depth_frames.npz in the selected folder."
			)
			return False

		# Close previous
		if self.cap is not None:
			self.cap.release()
			self.cap = None

		self.data = ReviewData()
		self.data.session_dir = sess_dir
		self.data.meta_path = meta
		try:
			with open(meta, "r", encoding="utf-8") as f:
				self.data.meta = json.load(f)
		except Exception as e:
			QtWidgets.QMessageBox.critical(self, "Invalid meta.json", str(e))
			return False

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
				w  = float(m0.get("pl_w", m0.get("pl_width", 0.7)))
				l  = float(m0.get("pl_l", m0.get("pl_length", 0.7)))
				self.data.table_plane = TablePlane(n=n/np.linalg.norm(n), p0=p0, u=u/np.linalg.norm(u), v=v/np.linalg.norm(v), width_m=w, length_m=l)

			if all(k in m0 for k in ("y_min","y_max","x_extend","z_extend","mirror_x","mirror_z")):
				self.data._roi = {}
				for kk in ("y_min","y_max","x_extend","z_extend","mirror_x","mirror_z"):
					self.data._roi[kk] = m0[kk]

		# Prefer depth pack
		self.data.depth_frames = self._load_depth_pack(depth_npz) if os.path.isfile(depth_npz) else None
		if self.data.depth_frames is not None:
			self.cap = None
			total = int(self.data.depth_frames.shape[0])
			print(f"[Review] Using depth-frames playback. ({total} frames)")
		else:
			print("[Review] Failed to load depth pack.")
			return False

		# Scrubber range + time label
		self.scrub.blockSignals(True)
		self.scrub.setRange(0, max(0, total - 1))
		self.scrub.setValue(0)
		self.scrub.blockSignals(False)
		self._update_time_label(0, total)

		# Show first frame and full redraw
		self.cur_idx = 0
		self.render_current()
		self._refresh_timeline()
		return True
	
	def _on_load(self):
		path = QtWidgets.QFileDialog.getExistingDirectory(self, "Select review session folder", directory="captures")
		if not path:
			return
		self._load_session_dir(path)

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

		# Normalise to (N,H,W) uint16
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

	def _refresh_timeline(self):
		flags = []
		total = 0
		if self.data and self.data.depth_frames is not None:
			total = int(self.data.depth_frames.shape[0])
		for i in range(total):
			m = self._meta_at(i) or {}
			sent_intercept = (m.get("sent_intercept"))
			# EKF “prediction present”
			has_pred = (m.get("ekf_pred") is not None)
			# “actual detection present”
			has_det  = (m.get("meas_px") is not None)
			flags.append((bool(has_pred), bool(has_det), sent_intercept))

		if hasattr(self, "timeline") and self.timeline is not None:
			self.timeline.set_flags(flags)
			self.timeline.set_index(self.cur_idx)

	# ---------------- Playback ----------------
	def _auto_load_latest_capture(self) -> bool:
		try:
			latest = self._find_latest_capture_dir()
			if not latest:
				print("[Review] No captures found.")
				return False
			print(f"[Review] Auto-loading latest capture: {latest}")
			self._load_session_dir(str(latest))
			return True
		except Exception as e:
			print("[Review] Auto-load failed:", e)
			traceback.print_exc()
			return False
	
	def _find_latest_capture_dir(self) -> Path | None:
		root = Path("captures")

		# collect all folders (root included if it's a dir)
		dirs = [p for p in root.rglob("*") if p.is_dir()]
		if not dirs:
			return None
		def _ctime(path: Path) -> float:
			try:
				return path.stat().st_ctime 
			except Exception:
				try:
					return path.stat().st_mtime
				except Exception:
					return 0.0

		dirs.sort(key=_ctime, reverse=True)

		for d in dirs:
			if d.name.lower().startswith("parameter"):
				return d

		return None
		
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

	def _on_restart(self):
		idx = 1
		self.cur_idx = idx
		self.render_current()

		self.scrub.blockSignals(True); self.scrub.setValue(idx); self.scrub.blockSignals(False)
		total = self.data.depth_frames.shape[0]
		self._update_time_label(idx, total)

		if self.btn_play.isChecked():
			self.btn_play.toggle()

	def _on_accum_balls_toggled(self, checked: bool):
		self.accumulate_balls = bool(checked)
		self.render_current()

	def _on_accum_traj_toggled(self, checked: bool):
		self.accumulate_traj = bool(checked)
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
		self.timeline.set_index(self.cur_idx)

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

#-------------------- Visuals ------------------
	def render_current(self):
		if self.data.depth_frames is not None:
			depth_u16 = self.data.depth_frames[self.cur_idx]

			tab = self.tabs.currentIndex()
			if tab == 0:
				self._render_video_with_overlays(depth_u16, self.cur_idx)
			elif tab == 1:
				pts = self._redraw_3d_from_depth(self.cur_idx)
			else:
				self._redraw_projected_from_depth(self.cur_idx)

# ------------------- Video ---------------------
	def _render_video_with_overlays(self, frame_bgr: np.ndarray, idx: int):
		# base is always greyscale; we add mode-specific tints
		img = self._make_base_image(idx)
		H, W, _ = img.shape

		# Grab per-frame meta
		m = self._meta_at(idx) or {}
		debug = m.get("debug", None)
		state = "IDLE"
		if debug is None:
			self.lbl_state.setText(f"No debug available.")
		else:
			state = m.get("state", "UNKNOWN")
			self.lbl_state.setText(f"State: {state}")

		mode = self.cmb_colour.currentText()

		if mode == "Region":
			h, w = img.shape[:2]
			depth = self.data.depth_frames[idx]
			intr  = self.data.intrinsics
			scale = float(self.data.depth_scale or 0.001)
			P = _depth_to_points_decimate(depth, intr, scale, decimate=None)
			inside_full, _ = _roi_mask_points_world(P, self.data.table_plane, self.data._roi)
			# img[inside_full,:3] = [0.2, 1.0, 0.2]
			pts_in = P[inside_full]
			px, valid = project_points_px_masked(pts_in, intr)
			px = px[valid]
			if px.size == 0:
				pass

			# Build/clean a pixel mask
			xs = np.clip(px[:, 0], 0, w - 1)
			ys = np.clip(px[:, 1], 0, h - 1)
			mask = np.zeros((h, w), np.uint8)
			mask[ys, xs] = 255

			# --- Green overlay (alpha blend) ---
			overlay = img.copy()
			overlay[mask > 0] = (0, 255, 0)
			img = cv2.addWeighted(overlay, 1, img, 0.65, 0.0)
			
		elif mode == "Ball Points":
			depth = self.data.depth_frames[idx]
			intr  = self.data.intrinsics
			scale = float(self.data.depth_scale or 0.001)
			P = _depth_to_points_decimate(depth, intr, scale, decimate=None)  # full res for tight mask

			# Map points to pixel index so we can recolour the image
			H, W = depth.shape
			px_all, valid = project_points_px_masked(P, intr)
			p_ball, r_m, is_meas = self._ball_state_world(idx)

			if p_ball is not None and r_m is not None:
				# distance in 3D to ball centre
				D = np.linalg.norm(P - p_ball.reshape(1,3), axis=1)
				sel = valid & (D <= (2.0 * r_m))
				ii = sel.nonzero()[0]
				# paint selected pixels bright blue
				for k in ii:
					x, y = px_all[k,0], px_all[k,1]
					if 0 <= x < W and 0 <= y < H:
						img[y, x] = (255, 200, 50)  # BGR cyan-ish; tweak to taste
	
		elif mode == "Prediction":
			if state not in ["IDLE", "UNKNOWN", "INTERCEPTED"] and debug is not None:
				if state == "PENDING":
					pred = debug.get("prediction")
					rad = debug.get("calib_radius_px")
				else:
					pred = m.get("pred_px")
					rad = m.get("pred_r")
				
				if img.ndim == 3 and img.shape[2] == 3:
					img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)   # (H,W)
					img = cv2.cvtColor(img_gray, cv2.COLOR_GRAY2BGR) 

				h, w = img.shape[:2]
				px = int(np.clip(pred[0], 0, w-1))
				py = int(np.clip(pred[1], 0, h-1))
				cv2.circle(img, (px, py), int(rad), (255, 0, 255), 2, lineType=cv2.LINE_AA)
	

		elif mode == "Depth Band" or  mode == "Band + Pred":
			# === Thresholded band mask: depth ∈ [center±tol], no tinting ===
			depth_u16 = self.data.depth_frames[idx]
			scale_mm = float(self.data.depth_scale or 0.001) * 1000.0
			depth_mm = depth_u16.astype(np.float32) * scale_mm

			debug = m.get("debug") or {}
			state = m.get("state", "UNKNOWN")

			if state not in ["IDLE", "UNKNOWN", "INTERCEPTED"] and debug is not None:
				if state == "PENDING":
					pred = debug.get("prediction")
					rad = debug.get("calib_radius_px")
					ball_depth_mm = debug.get("ball_depth_mm")
					
				else:
					pred = m.get("pred_px")
					rad = m.get("pred_r")
					ball_depth_mm = m.get("pred_depth")
					# rad = m.get("meas_r")

				stages = debug.get("stages", None)
				if stages is not None:
					params = stages[-1]["params"]
					search_radius_px = params["search_radius_px"]
					depth_tol_mm = params.get("depth_tol_mm", None)
					pred_depth_mm = params.get("pred_depth_mm", None)
					tight_banding = params.get("tight_banding", False)
					depth_band = params.get("depth_band", None)
					prev_pos = debug.get("pos_history")

					if tight_banding:
						center_mm = float(pred_depth_mm) if (pred_depth_mm is not None and pred_depth_mm > 0) else float(ball_depth_mm)
						band_lo, band_hi = (center_mm - float(depth_tol_mm)), (center_mm + float(depth_tol_mm))
						band = ((depth_mm > band_lo) & (depth_mm < band_hi)).astype(np.uint8) * 255
					else:
						band_lo, band_hi = float(depth_band[0]), float(depth_band[1])
						band = np.zeros_like(depth_u16, np.uint8)
						np.putmask(band, ((depth_mm > band_lo) & (depth_mm < band_hi)), 255)

					band = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))

					# Show the raw thresholded mask (binary); convert to BGR so downstream draws still work
					if mode == "Depth Band":
						img = cv2.cvtColor(band, cv2.COLOR_GRAY2BGR)
					elif mode == "Band + Pred":
						# Stage 2: Search disc at prediction
						h, w = depth_u16.shape
						px = int(np.clip(pred[0], 0, w-1))
						py = int(np.clip(pred[1], 0, h-1))
						disc = np.zeros_like(band)
						cv2.circle(disc, (px, py), int(search_radius_px), 255, -1)
						mask = cv2.bitwise_and(band, disc)

						# Show binary mask, then overlay the prediction circle in colour
						vis = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

						# choose ring radius (measured first, then calib, then default)
						ring_r = (m.get("meas_r") or m.get("meas_radius_px") or
								debug.get("calib_radius_px") or 20)

						# Draw colourful ring (magenta) + small centre dot (white)
						# cv2.circle(vis, (px, py), int(search_r_px), (200, 200, 200), 1, lineType=cv2.LINE_AA)  # optional: show search disc edge
						cv2.circle(vis, (px, py), int(ring_r), (255, 0, 255), 2, lineType=cv2.LINE_AA)
						cv2.circle(vis, (px, py), int(search_radius_px), (0, 255, 0), 2, lineType=cv2.LINE_AA)
						# cv2.circle(vis, (px, py), 3, (255, 255, 255), -1, lineType=cv2.LINE_AA)

						img = vis
				
			
		j0 = 0 if self.accumulate_balls else idx
		j1 = idx
		total = max(1, j1 - j0 + 1)

		# Balls
		if self.chk_draw_balls.isChecked():
			for t in range(j0, j1+1):
				age = (j1 - t)
				alpha = max(0.15, 1.0 - (age / max(1.0, total)))
				# measured center dot
				p_ball, r_m, is_meas = self._ball_state_world(t)
				if p_ball is not None:
					cx, cy = project_points_px(np.asarray([p_ball]), self.data.intrinsics)[0]
					color = (255,220,80, alpha) if is_meas else (180,180,255, alpha)  # measured vs predicted
					cv2.circle(img, (int(cx), int(cy)), 6, color, 2, lineType=cv2.LINE_AA)
		
		if self.chk_draw_balls.isChecked():
			backfilled = m.get("backfill_added", None)
			if backfilled is not None:
				for t, ball in backfilled:
					print(ball)
					cx, cy = project_points_px(np.asarray([ball]), self.data.intrinsics)[0]
					color = (0,255,0)
					cv2.circle(img, (int(cx), int(cy)), 6, color, 2, lineType=cv2.LINE_AA)
			rejected = m.get("backfill_reject", None)
			if rejected is not None:
				for t, ball in rejected:
					print(ball)
					cx, cy = project_points_px(np.asarray([ball]), self.data.intrinsics)[0]
					color = (0,0,255)
					cv2.circle(img, (int(cx), int(cy)), 6, color, 2, lineType=cv2.LINE_AA)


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

			# Predicted path in pixels (project pred_world if present)
			if self.chk_path.isChecked():
				traj_px = self._trajectory_pixels_for_frame(idx)
				if traj_px is not None and len(traj_px) >= 2:
					# faint-to-strong gradient left->right in time
					N = len(traj_px)
					for i in range(N-1):
						p1 = (int(traj_px[i,0]),   int(traj_px[i,1]))
						p2 = (int(traj_px[i+1,0]), int(traj_px[i+1,1]))
						# Fade older segments a bit
						t = (i+1)/float(N)
						c = int(120 + 100*t)  # 120→220
						cv2.line(img, p1, p2, (c, 255, 255), 2, lineType=cv2.LINE_AA)  # BGR: cyan-ish
					# Optional: mark the final predicted point
					cv2.circle(img, (int(traj_px[-1,0]), int(traj_px[-1,1])), 3, (255, 255, 255), -1, lineType=cv2.LINE_AA)
		else:
			print(self.data.table_plane, self.data.intrinsics)

		# Push to QLabel
		qimg = bgr_np_to_qimage(img)
		self.lbl_video.setPixmap(QtGui.QPixmap.fromImage(qimg).scaled(
			self.lbl_video.width(), self.lbl_video.height(),
			QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

	def _trajectory_pixels_for_frame(self, idx: int) -> Optional[np.ndarray]:
		"""
		Returns Nx2 int pixel coords for the EKF-predicted path for frame idx.
		Accepts:
		- 'trajectory_px' as Nx2 (already pixels)  -> used directly
		- 'trajectory_px' as Nx3 (3D points)      -> projected via intrinsics
		"""
		m = self._meta_at(idx) or {}
		traj = m.get("trajectory_px") or m.get("predicted_path_px")
		if not isinstance(traj, (list, tuple)) or not traj:
			return None

		arr = np.asarray(traj, dtype=float)
		H, W = (self.data.depth_frames[idx].shape if self.data.depth_frames is not None else (480, 640))

		# Already pixel coordinates?
		if arr.ndim == 2 and arr.shape[1] == 2:
			uv = arr
		# 3D -> project to pixels (assumes world==camera for review, same as plane corners)
		elif arr.ndim == 2 and arr.shape[1] == 3 and (self.data.intrinsics is not None):
			uv = project_points_px(arr, self.data.intrinsics)
		else:
			return None

		return _clip_poly_to_image(uv, W, H)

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

#-------------------- Projection ----------------------
	def _redraw_projected_from_depth(self, idx: int):
		depth_ok = self.data.depth_frames is not None and 0 <= idx < self.data.depth_frames.shape[0]
		intr = self.data.intrinsics or Intrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0)
		scale = float(self.data.depth_scale or 0.001)
		p_ball = None

		if hasattr(self, "_frame_meshes") and self._frame_meshes:
			for it in self._frame_meshes:
				try: self.view3d.removeItem(it)
				except Exception: pass
			self._frame_meshes.clear()

		if not depth_ok:
			# show empty but do not return early
			self.gl_cloud.setData(pos=np.zeros((0,3)))
			self.gl_path.setData(pos=np.zeros((0,3)))
			print("[3D] Missing depth frame or idx OOB")
			return None

		depth_u16 = self.data.depth_frames[idx]
		P = _depth_to_points_decimate(depth_u16, intr, scale, 3)

		mode = self.cmb_colour.currentText()
		m = self._meta_at(idx) or {}

		pl = self.data.table_plane
		m8 = _mask_radius_from_plane_center(pl.p0, P, 2)
		P_w = P[m8]
		brushes = None

		if pl is not None and P_w is not None and P_w.size:
			R = pl.R_w
			D = P_w - pl.p0[None, :]
			UVN = D @ R
			U, N, V = UVN[:, 0], UVN[:, 1], UVN[:, 2]

			# ----- Colouring (replicates Plane Wizard’s modes) -----
			mode = self.cmb_colour.currentText()
			rgba = np.ones((UVN.shape[0], 4), float)  # [0..1]
			inside_full, _ = _roi_mask_points_world(P_w, pl, self.data._roi)  # same mask source you use in 3D

			if mode == "Depth":
				# Use camera Z in world (or N in local, but you’ve been using world Z in Plane Wizard)
				z = P_w[:, 1].astype(np.float32)
				z0, z1 = np.percentile(z, [2.0, 98.0])
				z = np.clip((z - z0) / max(1e-6, (z1 - z0)), 0.0, 1.0)
				rgba[:, 0] = z
				rgba[:, 1] = 1.0 - np.abs(z - 0.5) * 2.0
				rgba[:, 2] = 1.0 - z
			elif mode == "Region":
				rgba[:, :3] = 0.78  # grey
				rgba[inside_full, :3] = [0.2, 1.0, 0.2]  # green
			elif mode == "Ball Points":
				p_ball, r_m, is_meas = self._ball_state_world(idx, True)
				if p_ball is not None:
					p_local = (p_ball - pl.p0) @ R
					du = U - p_local[0]; dv = V - p_local[2]
					rad = max(0.03, min(0.15, 0.08))  # 8 cm fallback like before
					inside_disc = (du * du + dv * dv) <= (rad * rad)
					rgba[:, :3] = 0.78
					rgba[inside_disc, :3] = [0.24, 0.71, 1.0]
			
			if self.fade_enabled:
				r = np.linalg.norm(P_w, axis=1)
				# 0m→1.0, 8m→~0.1 (tweak floor if you want)
				a = 1.0 - (r / 3.0)
				a = np.clip(a, 0.1, 0.9)
				a[inside_full] = 1.0
				rgba[:,3] = a

			# Quantize → pg brushes (same pattern you use in Plane Wizard)
			rgb255 = np.clip((rgba[:, :3] * 255.0), 0, 255).astype(np.uint8)
			a255   = np.clip((rgba[:, 3] * 255.0), 0, 255).astype(np.uint8)
			uniq = {}
			brushes = []
			for (r, g, b, a) in np.c_[rgb255, a255]:
				key = (int(r)//32, int(g)//32, int(b)//32, int(a)//64)
				if key not in uniq:
					uniq[key] = pg.mkBrush(int(r), int(g), int(b), int(a))
				brushes.append(uniq[key])

			tab = self.tabs.currentIndex()
			if tab == 2:
				self.sp_uv.setData(U, V, brush=brushes, pen=None, size=3)
				self.plot_uv.disableAutoRange(pg.ViewBox.XYAxes)
			elif tab == 3:
				self.sp_un.setData(U, N, brush=brushes, pen=None, size=3)
				self.plot_un.disableAutoRange(pg.ViewBox.XYAxes)
			else:
				self.sp_vn.setData(V, N, brush=brushes, pen=None, size=3)
				self.plot_vn.disableAutoRange(pg.ViewBox.XYAxes)
		else:
			for it in (self.sp_uv, self.sp_un, self.sp_vn):
				it.setData([], [])
		
		# --- Plane polygon (projected) ---
		if self.chk_plane.isChecked() and pl is not None:
			# 4 rectangle corners in world for the plane frame (like Plane Wizard)
			pc = _plane_corners_world(pl, getattr(pl, 'width_m', 1.5), getattr(pl, 'length_m', 2.7))
			if pc is not None:
				UVN_plane = (pc - pl.p0[None, :]) @ pl.R_w
				Uc, Nc, Vc = UVN_plane[:, 0], UVN_plane[:, 1], UVN_plane[:, 2]
				UVx = np.r_[Uc, Uc[:1]]; UVy = np.r_[Vc, Vc[:1]]
				UNx = np.r_[Uc, Uc[:1]]; UNy = np.r_[Nc, Nc[:1]]
				VNx = np.r_[Vc, Vc[:1]]; VNy = np.r_[Nc, Nc[:1]]
				self.uv_plane_poly.setData(UVx, UVy)
				self.un_plane_poly.setData(UNx, UNy)
				self.vn_plane_poly.setData(VNx, VNy)
		else:
			self.uv_plane_poly.setData([], []); self.un_plane_poly.setData([], []); self.vn_plane_poly.setData([], [])

		# --- ROI polygon (projected) ---
		if self.chk_roi.isChecked():
			if pl is not None:
				# build 8 ROI corners in world (same inputs as Plane Wizard)
				p0 = np.asarray(pl.p0, float); u = np.asarray(pl.u, float); v = np.asarray(pl.v, float); n = np.asarray(pl.n, float)
				w = float(getattr(pl, 'width_m', 1.5)); l = float(getattr(pl, 'length_m', 2.7))
				y0 = float(self.data._roi.get("y_min", 0.0)); y1 = float(self.data._roi.get("y_max", 0.2))
				roiW = _roi_corners_world(p0, u, v, n, w, l, y0, y1,
										bool(self.data._roi.get("mirror_x", False)),
										bool(self.data._roi.get("mirror_z", False)),
										float(self.data._roi.get("x_extend", 0.0)),
										float(self.data._roi.get("z_extend", 0.0)))
				uvn = (roiW - pl.p0[None, :]) @ pl.R_w
				UVx, UVy = _roi_square_uv_poly(uvn)   # same “square in UV” as Plane Wizard
				self.uv_roi.setData(UVx, UVy)

				# wireframe for UN/VN (12 edges) – same edge list as Plane Wizard
				edges = [(0,1),(2,3),(4,5),(6,7),(0,2),(1,3),(4,6),(5,7),(0,4),(1,5),(2,6),(3,7)]
				Ue, Ne, Ve = uvn[:,0], uvn[:,1], uvn[:,2]
				def segs(xs, ys):
					X, Y = [], []
					for a,b in edges:
						X += [xs[a], xs[b], np.nan]
						Y += [ys[a], ys[b], np.nan]
					return np.array(X), np.array(Y)
				x_un, y_un = segs(Ue, Ne); self.un_roi.setData(x_un, y_un)
				x_vn, y_vn = segs(Ve, Ne); self.vn_roi.setData(x_vn, y_vn)
			else:
				self.uv_roi.setData([], []); self.un_roi.setData([], []); self.vn_roi.setData([], [])
		else:
			self.uv_roi.setData([], []); self.un_roi.setData([], []); self.vn_roi.setData([], [])

		# Current EKF trajectory
		if self.chk_path.isChecked():
			traj3d = self._ekf_traj_world(idx, local=False)  # Get world coordinates
			if traj3d is not None and traj3d.size:
				# Cut points below the plane (in world coords)
				traj3d = self._cut_above_plane(traj3d, local_coords=False)
				
				if traj3d.size > 0:
					# Transform to local UVN coordinates
					UVN = (traj3d - pl.p0[None, :]) @ pl.R_w
					
					if UVN is not None and len(UVN) >= 2:
						U, N, V = UVN[:,0], UVN[:,1], UVN[:,2]
						self.curve_uv.setData(U, V)  # top-down: x=U, y=V
						self.curve_un.setData(U, N)  # side:     x=U, y=N
						self.curve_vn.setData(V, N)  # side:     x=V, y=N
					else:
						self.curve_uv.setData([], []); self.curve_un.setData([], []); self.curve_vn.setData([], [])
				else:
					self.curve_uv.setData([], []); self.curve_un.setData([], []); self.curve_vn.setData([], [])
			else:
				self.curve_uv.setData([], []); self.curve_un.setData([], []); self.curve_vn.setData([], [])
		else:
			self.curve_uv.setData([], []); self.curve_un.setData([], []); self.curve_vn.setData([], [])

		# Ball circle
		if self.chk_draw_balls.isChecked():
			p_ball, r_m, is_meas = self._ball_state_world(idx, True)
			if p_ball is not None and np.isfinite(r_m) and r_m > 0 and pl is not None:
				UVN_b = (np.asarray([p_ball], float) - pl.p0[None, :]) @ pl.R_w
				if UVN_b is not None and len(UVN_b) == 1:
					u0, n0, v0 = float(UVN_b[0,0]), float(UVN_b[0,1]), float(UVN_b[0,2])
					# orthographic projection of a sphere onto plane is a circle of radius r_m in UV
					x_uv, y_uv = self._circle_poly(u0, v0, r_m, k=64)  # top-down (U,V)
					x_un, y_un = self._circle_poly(u0, n0, r_m, k=64)  # side (U,N)
					x_vn, y_vn = self._circle_poly(v0, n0, r_m, k=64)  # side (V,N)
					col = (230, 230, 255, 230) if is_meas else (255, 100, 100, 120)
					pen = pg.mkPen(*col, width=2)
					self.ball_uv.setPen(pen); self.ball_un.setPen(pen); self.ball_vn.setPen(pen)
					self.ball_uv.setData(x_uv, y_uv)
					self.ball_un.setData(x_un, y_un)
					self.ball_vn.setData(x_vn, y_vn)

				else:
					self.ball_uv.setData([], []); self.ball_un.setData([], []); self.ball_vn.setData([], [])
			else:
				self.ball_uv.setData([], []); self.ball_un.setData([], []); self.ball_vn.setData([], [])
		else:
			self.ball_uv.setData([], []); self.ball_un.setData([], []); self.ball_vn.setData([], [])

		# Accumulate
		if 1:
			pl = self.data.table_plane
			traj_hist, ball_hist = self._collect_histories_until(idx)
			if self.accumulate_traj and pl is not None:
				# ---------- Trajectories (chronological) ----------
				Kt = min(50, len(traj_hist))
				self._ensure_traj2d_pool(Kt)
				ts_traj = [ts for (_, ts) in traj_hist]
				alphas_t = self._time_fader(ts_traj, a_min=0.15, a_max=0.7)

				for i in range(Kt):
					pts_local, _ts = traj_hist[i]
					if pts_local is None or len(pts_local) < 2:
						self._traj2d_uv[i].setData([], [])
						self._traj2d_un[i].setData([], [])
						self._traj2d_vn[i].setData([], [])
						continue
					U, N, V = pts_local[:,0], pts_local[:,1], pts_local[:,2]
					a = int(float(alphas_t[i]) * 255)
					pen = pg.mkPen(0, 255, 255, a, width=1)
					for item in (self._traj2d_uv[i], self._traj2d_un[i], self._traj2d_vn[i]):
						item.setPen(pen)
					self._traj2d_uv[i].setData(U, V)
					self._traj2d_un[i].setData(U, N)
					self._traj2d_vn[i].setData(V, N)
			else:
				self._ensure_traj2d_pool(0)

			# ---------- Balls (chronological) ----------
			if self.accumulate_balls and pl is not None:
				Kb = min(80, len(ball_hist))
				self._ensure_ball2d_pool(Kb)
				ts_balls = [ts for (_, _, _, ts) in ball_hist]
				alphas_b = self._time_fader(ts_balls, a_min=0.15, a_max=0.6)

				for i in range(Kb):
					p_loc, r_old, was_meas, _ts = ball_hist[i]
					if p_loc is None or not np.isfinite(r_old) or r_old <= 0:
						self._ball2d_uv[i].setData([], [])
						self._ball2d_un[i].setData([], [])
						self._ball2d_vn[i].setData([], [])
						continue

					u0, n0, v0 = float(p_loc[0]), float(p_loc[1]), float(p_loc[2])
					a = int(float(alphas_b[i]) * 255)
					col = (230, 230, 255, a) if was_meas else (255, 100, 100, a)
					pen = pg.mkPen(*col, width=2)

					x_uv, y_uv = self._circle_poly(u0, v0, r_old, k=64)
					x_un, y_un = self._circle_poly(u0, n0, r_old, k=64)
					x_vn, y_vn = self._circle_poly(v0, n0, r_old, k=64)

					self._ball2d_uv[i].setPen(pen); self._ball2d_un[i].setPen(pen); self._ball2d_vn[i].setPen(pen)
					self._ball2d_uv[i].setData(x_uv, y_uv)
					self._ball2d_un[i].setData(x_un, y_un)
					self._ball2d_vn[i].setData(x_vn, y_vn)
			else:
				self._ensure_ball2d_pool(0)

		# Optional: center the UV/UN/VN views when tracking centers the 3D camera
		if self.chk_track.isChecked() and p_ball is not None and pl is not None:
			# soft-focus the viewboxes around the ball (no zoom change)
			UVN_b = (np.asarray([p_ball], float) - pl.p0[None, :]) @ pl.R_w
			if UVN_b is not None and len(UVN_b) == 1:
				u0, n0, v0 = float(UVN_b[0,0]), float(UVN_b[0,1]), float(UVN_b[0,2])
				for vb, x, y in ((self.plot_uv, u0, v0), (self.plot_un, u0, n0), (self.plot_vn, v0, n0)):
					try:
						r = vb.viewRange()
						w = r[0][1]-r[0][0]; h = r[1][1]-r[1][0]
						vb.setXRange(x - 0.5*w, x + 0.5*w, padding=0.0)
						vb.setYRange(y - 0.5*h, y + 0.5*h, padding=0.0)
					except Exception:
						pass

#-------------------- 3D ----------------------
	def _redraw_3d_from_depth(self, idx: int):
		# Fallbacks instead of bailing
		depth_ok = self.data.depth_frames is not None and 0 <= idx < self.data.depth_frames.shape[0]
		intr = self.data.intrinsics or Intrinsics(fx=600.0, fy=600.0, cx=320.0, cy=240.0)
		scale = float(self.data.depth_scale or 0.001)

		if hasattr(self, "_frame_meshes") and self._frame_meshes:
			for it in self._frame_meshes:
				try: self.view3d.removeItem(it)
				except Exception: pass
			self._frame_meshes.clear()

		if not depth_ok:
			# show empty but do not return early
			self.gl_cloud.setData(pos=np.zeros((0,3)))
			self.gl_path.setData(pos=np.zeros((0,3)))
			print("[3D] Missing depth frame or idx OOB")
			return None

		depth_u16 = self.data.depth_frames[idx]
		P_w = _depth_to_points_decimate(depth_u16, intr, scale, 2)
		if P_w is None or P_w.size == 0:
			self.gl_cloud.setData(pos=np.zeros((0,3)))
			self.gl_path.setData(pos=np.zeros((0,3)))
			print("[3D] No valid points from depth")
			return None

		# Colouring
		mode = self.cmb_colour.currentText()
		rgba = np.ones((P_w.shape[0], 4), float)
		inside_full, P = _roi_mask_points_world(P_w, self.data.table_plane, self.data._roi)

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
			p_ball, r_m, is_meas = self._ball_state_world(idx, True)
			p_ball_local = (p_ball - self.data.table_plane.p0[None,:]) @ self.data.table_plane.R_w

			if p_ball_local is not None and np.isfinite(r_m) and r_m > 0:
				D = np.linalg.norm(P - p_ball_local.reshape(1,3), axis=1)
				sel = D <= (10.0 * r_m)
				rgba[sel, :3] = [0.2, 0.8, 1.0]    # bright blue
				rgba[~sel, :3] = [0.58, 0.58, 0.58]
		
		if self.fade_enabled:
			r = np.linalg.norm(P, axis=1)
			# 0m→1.0, 8m→~0.1 (tweak floor if you want)
			a = 1.0 - (r / 3.0)
			a = np.clip(a, 0.1, 0.9)
			a[inside_full] = 1.0
			rgba[:,3] = a

		self.gl_cloud.setData(pos=P, color=rgba)

		# ---- Chronological histories up to idx ----
		traj_hist, ball_hist = self._collect_histories_until(idx)

		# 3D path (current) stays as you have it:
		if self.chk_path.isChecked():
			traj_cur = self._ekf_traj_world(idx, local=True)
			if traj_cur is not None and traj_cur.size:
				traj_cur = self._cut_above_plane(traj_cur, local_coords=True)
				self.gl_path.setData(pos=traj_cur.astype(float), color=(0.3, 1.0, 1.0, 0.9), width=2.0)
			else:
				self.gl_path.setData(pos=np.zeros((0,3)))

			# Chronological onion-skin (excluding current index to avoid double-draw)
			if self.accumulate_traj:
				# keep only those strictly before current ts (optional)
				ts_list = [ts for (_, ts) in traj_hist]
				# draw up to the penultimate element; latest is "current" above
				K = len(traj_hist) - (1 if traj_hist else 0)
				K = max(0, min(50, K))
				self._ensure_traj_pool(K)
				if K > 0:
					alphas = self._time_fader(ts_list[:K], a_min=0.15, a_max=0.7)
					for i in range(K):
						pts, _ts = traj_hist[i]
						pts = self._cut_above_plane(pts, local_coords=True)
						alpha = float(alphas[i])
						self._set_traj_item(self._traj_items[i], pts, alpha)
			else:
				self._ensure_traj_pool(0)
		else:
			self._ensure_traj_pool(0)

		# --- Ball spheres: current + chronological history ---
		if self.chk_draw_balls.isChecked():
			# current
			p_ball, r_m, is_meas = self._ball_state_world(idx, True)
			if p_ball is not None and np.isfinite(r_m) and r_m > 0:
				p_ball_local = (np.asarray(p_ball, float) - self.data.table_plane.p0) @ self.data.table_plane.R_w
				self._draw_ball_sphere(p_ball_local, r_m, (0.2,0.9,1.0,0.9) if is_meas else (0.6,0.8,1.0,0.7))

			# chronological history (exclude current idx if present as last)
			if self.accumulate_balls and ball_hist:
				# Build alphas on timestamps
				ts_list = [ts for (_, _, _, ts) in ball_hist]
				alphas = self._time_fader(ts_list, a_min=0.15, a_max=0.6)
				for (p_loc, r_old, was_meas, ts), a in zip(ball_hist, alphas):
					# skip the very last if it's same as current ts (optional)
					col = (0.2,0.9,1.0, a) if was_meas else (0.6,0.8,1.0, a)
					self._draw_ball_sphere(p_loc, r_old, col)
		
		p_ball, r_m, is_meas = self._ball_state_world(self.cur_idx, True)
		if p_ball is not None:
			p_ball_local = (p_ball - self.data.table_plane.p0) @ self.data.table_plane.R_w
			if self.chk_track.isChecked():
				self._center_camera_on(p_ball_local)
			# else:
			# 	self._center_camera_on([0,0,0])
		else: 
			p_ball_local = None
			# self._center_camera_on([0,0,0])
		traj3d = self._ekf_traj_world(self.cur_idx, True)  # Get local UVN coordinates
		if traj3d is not None: 
			traj3d = self._cut_above_plane(traj3d, local_coords=True)
		self._push_hist((p_ball_local, r_m, is_meas), traj3d)

		return P

	def _center_camera_on(self, p_world, distance=None):
		"""Center the GLViewWidget camera on p_world; keep current distance unless provided."""
		if p_world is None: return
		try:
			c = QtGui.QVector3D(float(p_world[0]), float(p_world[1]), float(p_world[2]))
			self.view3d.opts['center'] = c
			if distance is not None:
				self.view3d.opts['distance'] = float(distance)
			self.view3d.update()
		except Exception:
			pass

	def _collect_histories_until(self, idx: int):
		pl = self.data.table_plane
		if pl is None:
			return [], []

		R = pl.R_w
		p0 = np.asarray(pl.p0, float).reshape(1, 3)

		traj_hist = []
		ball_hist = []

		# walk from start → idx so the output is strictly chronological
		for i in range(max(0, idx + 1)):
			m = self._meta_at(i) or {}
			ts = float(m.get("ts") or 0.0)

			# ---- trajectory at i (if available) ----
			# Use *your* function so it matches the 3D logic (local=True for 3D, but we’ll store local here)
			traj = self._ekf_traj_world(i, local=True)
			if traj is not None and traj.size >= 2:
				# keep only above the plane like in 3D
				traj = self._cut_above_plane(traj, local_coords=True)
				if traj is not None and traj.size >= 2:
					traj_hist.append((traj.astype(float), ts))

			# ---- ball at i (if available) ----
			p_ball_w, r_m, is_meas = self._ball_state_world(i, True)
			if p_ball_w is not None and np.isfinite(r_m) and r_m > 0:
				# convert world→local [U,N,V] exactly like 3D does
				p_local = (np.asarray(p_ball_w, float).reshape(1,3) - p0) @ R    # (1,3)
				ball_hist.append((p_local.reshape(3), float(r_m), bool(is_meas), ts))

		return traj_hist, ball_hist

	def _time_fader(self, ts_list, a_min=0.15, a_max=0.65):
		if not ts_list:
			return []
		t0 = float(ts_list[0])
		t1 = float(ts_list[-1])
		span = max(1e-6, t1 - t0)
		alphas = []
		for t in ts_list:
			u = (float(t) - t0) / span  # 0..1
			alphas.append(a_min + u * (a_max - a_min))
		return alphas
	# ---------------- Utilities ----------------
	def _meta_at(self, idx: int) -> Optional[Dict]:
		if not self.data.meta:
			return None
		i = max(0, min(idx, len(self.data.meta)-1))
		return self.data.meta[i]

	def _unit_sphere_mesh(self):
		if not hasattr(self, "_sphere_mesh"):
			md = pg.opengl.MeshData.sphere(rows=16, cols=24, radius=1.0)
			self._sphere_mesh = md
		return self._sphere_mesh

	def _draw_ball_sphere(self, center, radius_m, rgba=(0.5,0.8,1.0,0.5)):
		"""Lightweight sphere gizmo. We recreate the GLMeshItem each frame; if perf suffers, pool them."""
		md = self._unit_sphere_mesh()
		m = gl.GLMeshItem(meshdata=md, smooth=True, shader='shaded', color=rgba, glOptions='translucent')
		m.translate(float(center[0]), float(center[1]), float(center[2]))
		m.scale(float(radius_m), float(radius_m), float(radius_m))
		self.view3d.addItem(m)
		# Track for cleanup this frame
		if not hasattr(self, "_frame_meshes"): self._frame_meshes = []
		self._frame_meshes.append(m)
	
	def _ensure_traj_pool(self, k: int):
		import pyqtgraph.opengl as gl
		# grow pool
		while len(self._traj_items) < k:
			ln = gl.GLLinePlotItem()
			ln.setGLOptions('translucent')
			self.view3d.addItem(ln)
			self._traj_items.append(ln)
		# shrink (remove extras)
		while len(self._traj_items) > k:
			it = self._traj_items.pop()
			try: self.view3d.removeItem(it)
			except Exception: pass

	def _set_traj_item(self, item, pts, alpha):
		"""pts: (M,3) WORLD; alpha: 0..1"""
		if pts is None or pts.size == 0:
			item.setData(pos=np.zeros((0,3)))
			return
		# cyan-ish with fading alpha
		item.setData(pos=pts.astype(float), color=(0.2, float(alpha), 1.0, float(alpha)), width=2.0)

	def _push_hist(self, ball_tuple, traj3d):
		if ball_tuple[0] is not None:
			self._hist_balls.append(ball_tuple)
			if len(self._hist_balls) > self.history_len:
				self._hist_balls = self._hist_balls[-self.history_len:]
		if traj3d is not None and traj3d.size:
			self._hist_traj3d.append(traj3d.copy())
			if len(self._hist_traj3d) > self.history_len:
				self._hist_traj3d = self._hist_traj3d[-self.history_len:]
	
	# --- BALL/TRAJ HELPERS ---

	def _ball_state_world(self, idx: int, global_r=False):
		"""
		Returns (p_world[3], r_m, is_measured:bool) or (None, None, False).
		Uses: meas_xyz (preferred) OR ekf_pred OR first of trajectory_px (3D).
		"""
		m = self._meta_at(idx) or {}
		intr = self.data.intrinsics
		scale = float(self.data.depth_scale or 0.001)

		p = None
		is_meas = False

		if "meas_xyz" in m and m["meas_xyz"] is not None:
			p = np.asarray(m["meas_xyz"], float).reshape(3,)
			is_meas = True
		elif "ekf_pred" in m and m["ekf_pred"] is not None:
			# ekf_pred could be [x,y,z] or dict {"p":[...]}
			ep = m["ekf_pred"]
			if isinstance(ep, dict) and "p" in ep: p = np.asarray(ep["p"], float).reshape(3,)
			else: p = np.asarray(ep, float).reshape(3,)
		elif "trajectory_px" in m and m["trajectory_px"] is not None:
			# some sessions store 3D points in 'trajectory_px' (camera/world frame)
			p = _first_valid_3d(m["trajectory_px"])

		if p is None or not np.all(np.isfinite(p)):
			return None, None, False

		r_m = m.get("meas_r", 0.5)
		if r_m is None: r_m = 0.008
		else: r_m /= 1000
		if global_r: r_m = 0.02
		return p, float(r_m), bool(is_meas)

	def _ekf_traj_world(self, idx: int, local=False):
		m = self._meta_at(idx) or {}

		if "trajectory_px" in m and m["trajectory_px"] is not None:
			try:
				A = np.asarray(m["trajectory_px"], float).reshape(-1, 3)
				if local: A = (A - self.data.table_plane.p0[None,:]) @ self.data.table_plane.R_w
				return A
			except Exception:
				pass
		return None

	def _cut_above_plane(self, P: np.ndarray, local_coords=False) -> np.ndarray:
		"""
		Filter points above the table plane.
		If local_coords=True, P is in UVN format where N (index 1) is height above plane.
		If local_coords=False, P is in world coordinates and we check world Y.
		"""
		pl = self.data.table_plane
		if pl is None or P is None or P.size == 0:
			return np.zeros((0,3), float)
		
		if local_coords:
			# P is in UVN format: U, N, V where N is height above plane
			keep = P[:,1] >= 0.0
		else:
			# P is in world coordinates - check if above plane
			# Plane equation: n·(p - p0) >= 0
			n = np.asarray(pl.n, float)
			n = n / np.linalg.norm(n)
			height = np.dot(P - pl.p0[None,:], n)
			keep = height >= 0.0
		
		return P[keep]

	def _circle_poly(self, cx: float, cy: float, r: float, k: int = 64):
		"""Return closed polyline (x[], y[]) approximating a circle."""
		if r is None or not np.isfinite(r) or r <= 0:
			return np.array([]), np.array([])
		th = np.linspace(0.0, 2.0*np.pi, k, endpoint=True)
		x = cx + r*np.cos(th)
		y = cy + r*np.sin(th)
		# close the loop with a NaN break so pg doesn’t connect ends diagonally
		x = np.r_[x, np.nan]; y = np.r_[y, np.nan]
		return x, y

	def _ensure_traj2d_pool(self, k: int):
		# grow or shrink pools to size k in each pane
		def grow(pool, view):
			item = pg.PlotDataItem(pen=pg.mkPen(0, 255, 255, 128, width=1))
			view.addItem(item)
			pool.append(item)

		for pool, view in ((self._traj2d_uv, self.plot_uv),
						(self._traj2d_un, self.plot_un),
						(self._traj2d_vn, self.plot_vn)):
			while len(pool) < k: grow(pool, view)
			while len(pool) > k:
				it = pool.pop()
				try: view.removeItem(it)
				except Exception: pass

	def _ensure_ball2d_pool(self, k: int):
		def grow(pool, view):
			item = pg.PlotDataItem(pen=pg.mkPen(64, 204, 255, 120, width=2))
			view.addItem(item)
			pool.append(item)

		for pool, view in ((self._ball2d_uv, self.plot_uv),
						(self._ball2d_un, self.plot_un),
						(self._ball2d_vn, self.plot_vn)):
			while len(pool) < k: grow(pool, view)
			while len(pool) > k:
				it = pool.pop()
				try: view.removeItem(it)
				except Exception: pass


def _first_valid_3d(arr_like) -> np.ndarray | None:
	try:
		A = np.asarray(arr_like, float).reshape(-1, 3)
		if A.size and np.isfinite(A).all():
			return A[0]
	except Exception:
		pass
	return None

# --- add near the top of review_wizard.py (helpers) ---
def _json_clean(obj):
	"""Make dicts/lists/np scalars safe for json.dump."""
	if obj is None: return None
	if isinstance(obj, (float, int, str, bool)): return obj
	if isinstance(obj, (tuple, list)): return [_json_clean(x) for x in obj]
	try:
		import numpy as _np
		if isinstance(obj, _np.ndarray): return obj.tolist()
		if isinstance(obj, (_np.floating, _np.integer)): return obj.item()
	except Exception:
		pass
	if isinstance(obj, dict):
		return {k: _json_clean(v) for k, v in obj.items()}
	return obj

def _coerce_intrinsics_for_json(intr):
	if hasattr(intr, "fx"):
		return {
			"fx": float(intr.fx),
			"fy": float(intr.fy),
			"ppx": float(getattr(intr, "ppx", getattr(intr, "cx", 0.0))),
			"ppy": float(getattr(intr, "ppy", getattr(intr, "cy", 0.0))),
		}
	return None

def _clip_poly_to_image(poly_uv: np.ndarray, W: int, H: int) -> np.ndarray:
	"""Keep only points that lie in or near the image. Simple bbox filter."""
	if poly_uv is None or poly_uv.size == 0:
		return np.empty((0,2), dtype=int)
	u = poly_uv[:,0]; v = poly_uv[:,1]
	m = (u >= -5) & (u < W+5) & (v >= -5) & (v < H+5)
	return poly_uv[m].astype(int, copy=False)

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