import json
import sys, os, time, math, cv2
from collections import deque
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from Ball_Tracking.graphics_objects import (
	AspectImageView, CollapsibleCard, _apply_overlays, _span_box, bgr_np_to_qimage, make_full_slider_row, qimage_to_bgr_np
)
from Ball_Tracking.plane_math import _R_yxz, TablePlane, _plane_R_from_base_and_loc, _plane_p0_from_base_and_loc, project_points_px, _apply_axis_flips

WIZARD_W = "Assets/WIZARD_W.png"

class CalibrationWizard(QtWidgets.QWidget):
	saved = QtCore.pyqtSignal(dict)
	canceled = QtCore.pyqtSignal()

	def __init__(self, worker=None, parent=None, config_path=None):
		super().__init__(parent)
		self.worker = worker

		# ---- Drop-test params & state ----
		self.config_path = "Ball_Tracking/plane_wizard_state.json"

		self.DROP_RADIUS_MM      = 50.0
		self.DROP_TIME_SPAN_S    = 0.5
		self.DROP_REFRACTORY_S   = 3.0
		self.DROP_MAX_CLUSTERS   = 4

		self.DROP_EXTEND_S         = 0.5     # seconds
		self.DROP_EXTEND_GAP_S     = 0.1     # finalise if no agreeing point for this long
		self.DROP_EXTEND_RADIUS_MM = 30.0     # must be within this radius (plane-XY)
		self._active_drop = None

		self._drop_recent      = deque(maxlen=128)   # (ts, x_mm, y_mm) centre-origin
		self._drop_centroids   = []                  # [(x_mm, y_mm)]
		self._drop_last_set_ts = 0.0
		self._centroids_dirty  = False               # for computing drop_px
		self._drop_centroids_world = []
		self.drop_px           = []                  # camera-projected centroid pixels

		# Flip flags
		self.flip_swap_xy  = False
		self.flip_invert_x = False
		self.flip_invert_y = False

		self.DROP_MIN_DESCENT_MPS      = 0.4   # RELAXED from 0.6
		self.DROP_MIN_MONO_FRAC        = 0.6   # RELAXED from 0.75
		self.DROP_MAX_HEIGHT_M         = 2.0
		self.DROP_DESCENT_TOLERANCE_M  = 0.02  # RELAXED from 0.01
		self.DROP_MIN_POINTS           = 5
		self.DEBUG_DROP_VERIFICATION   = True  # NEW: enable debugging

		# --- live plane adjustment state (local u,n,v & yaw about n) ---
		self._pl_R_base = np.eye(3) 
		self._pl_p0_base = np.zeros(3)
		self._pl_off_local = np.zeros(3)
		self.plane = None
		self._pl_yaw = 0.0; self._pl_pitch = 0.0; self._pl_roll = 0.0
		self.pl_size_x = 0.0
		self.pl_size_z = 0.0

		# Make a local plane copy from the main UI (if available)
		if getattr(self.worker, "plane", None) is not None:
			self._seed_from_worker_plane(self.worker.plane)

		# Frame throttling for display
		self._last_display_time = 0.0
		self._display_interval = 0.033  # ~30 FPS max for display

		self._last_plane_dims = None  # (W_mm, L_mm) after flips
		self._plane_watch = QtCore.QTimer(self)
		self._plane_watch.timeout.connect(self._maybe_refresh_plane_bounds)
		self._plane_watch.start(250)  # 4 Hz is plenty

		# ---- UI ----
		self.setWindowTitle("Calibration Wizard (Drop Test)")
		root = QtWidgets.QHBoxLayout(self)
		root.setContentsMargins(8,8,8,8)
		root.setSpacing(8)

		# with:
		left_wrap = QtWidgets.QWidget()
		left_wrap.setStyleSheet("background:#000;")
		left = QtWidgets.QVBoxLayout(left_wrap)
		left.setSpacing(6)
		root.addWidget(left_wrap, 1)

		# Top ROW
		if 1:
			top_row = QtWidgets.QHBoxLayout()
			top_row.setSpacing(6)
			left.addLayout(top_row, 1)

			self.camLabel = AspectImageView(self)
			self.camLabel.setMaximumHeight(400)           # cap height
			top_row.addWidget(self.camLabel, 1)           # equal width

			self.drop_plot = pg.PlotWidget(background='k')
			self.drop_plot.setMaximumHeight(400)          # cap height
			top_row.addWidget(self.drop_plot, 1)          # equal width

			self.drop_plot.setMenuEnabled(False)
			self.drop_plot.showGrid(x=True, y=True, alpha=0.2)
			for ax_id in ('left','bottom'):
				ax = self.drop_plot.getAxis(ax_id)
				ax.setPen((200,200,200))
				ax.setTextPen((220,220,220))
			self.drop_plot.setLabel('bottom', 'Plane X (mm)')
			self.drop_plot.setLabel('left',   'Plane Y (mm)')
			top_row.addWidget(self.drop_plot, 1)

			self.drop_plot.scene().sigMouseClicked.connect(self._on_plot_clicked)

		# --- Big transform label under the three ---
		self.lbl_transform = QtWidgets.QLabel("")
		f = self.lbl_transform.font(); f.setPointSize(f.pointSize()+3); f.setBold(True)
		self.lbl_transform.setFont(f)
		self.lbl_transform.setAlignment(QtCore.Qt.AlignCenter)
		left.addWidget(self.lbl_transform)

		# Bot Row
		if 1:
			bot_row = QtWidgets.QHBoxLayout()
			bot_row.setSpacing(6)
			left.addLayout(bot_row, 1)
			# --- Δx/Δy plot (vertical bars, 0-centered) ---
			self.xy_plot = pg.PlotWidget(background='k')
			self.xy_plot.setMenuEnabled(False); self.xy_plot.hideButtons()
			for ax_id in ('left','bottom'):
				ax = self.xy_plot.getAxis(ax_id)
				ax.setPen((200,200,200)); ax.setTextPen((220,220,220))
			self.xy_plot.showGrid(x=False, y=True, alpha=0.15)
			self.xy_plot.setLabel('bottom', '')
			self.xy_plot.setLabel('left',   'Shift (mm)')
			self.xy_plot.setXRange(-0.5, 1.5)
			self.xy_plot.setYRange(-100, 100)
			self.xy_plot.setMaximumHeight(200); self.xy_plot.setMinimumHeight(60)
			for t in (-20, 20):
				self.xy_plot.addItem(pg.InfiniteLine(angle=0, pos=t, pen=pg.mkPen(120,200,120,160, style=QtCore.Qt.DotLine)))
			for t in (-50, 50):
				self.xy_plot.addItem(pg.InfiniteLine(angle=0, pos=t, pen=pg.mkPen(200,120,120,160, style=QtCore.Qt.DotLine)))
			# category labels at the bottom (value, label)
			self.xy_plot.getAxis('bottom').setTicks([[(0, "Δx"), (1, "Δy")]])
			# bars (two separate items so we can color individually)
			self._bar_dx = pg.BarGraphItem(x=[0], height=[0], width=0.6, y0=[0], brush=pg.mkBrush(0,200,0))
			self._bar_dy = pg.BarGraphItem(x=[1], height=[0], width=0.6, y0=[0], brush=pg.mkBrush(0,200,0))
			self.xy_plot.addItem(self._bar_dx); self.xy_plot.addItem(self._bar_dy)
			bot_row.addWidget(self.xy_plot, 2)

			# --- θ plot (vertical bar, 0-centered) ---
			self.rot_plot = pg.PlotWidget(background='k')
			self.rot_plot.setMenuEnabled(False); self.rot_plot.hideButtons()
			for ax_id in ('left','bottom'):
				ax = self.rot_plot.getAxis(ax_id)
				ax.setPen((200,200,200)); ax.setTextPen((220,220,220))
			self.rot_plot.showGrid(x=False, y=True, alpha=0.15)
			self.rot_plot.setLabel('bottom', '')
			self.rot_plot.setLabel('left',   'Rotation (°)')
			self.rot_plot.setXRange(-0.5, 0.5)
			self.rot_plot.setYRange(-10, 10)
			self.rot_plot.setMaximumHeight(200); self.rot_plot.setMinimumHeight(50)
			# thresholds (horizontal): ±5 (green) and ±10 (red)
			for t in (-2, 2):
				self.rot_plot.addItem(pg.InfiniteLine(angle=0, pos=t, pen=pg.mkPen(120,200,120,160, style=QtCore.Qt.DotLine)))
			for t in (-5, 5):
				self.rot_plot.addItem(pg.InfiniteLine(angle=0, pos=t, pen=pg.mkPen(200,120,120,160, style=QtCore.Qt.DotLine)))
			# single bar at x=0
			self._bar_th = pg.BarGraphItem(x=[0], height=[0], width=0.6, y0=[0], brush=pg.mkBrush(0,200,0))
			self.rot_plot.addItem(self._bar_th)
			bot_row.addWidget(self.rot_plot, 1)

		# Plot items
		self._bounds_item = pg.PlotDataItem(pen=pg.mkPen(150,150,150,180, width=2))
		self.drop_plot.addItem(self._bounds_item)

		self._targets_item = pg.ScatterPlotItem(size=10, pen=pg.mkPen(255,255,255,200, width=2), brush=None)
		self.drop_plot.addItem(self._targets_item)

		self._samples_item = pg.ScatterPlotItem(size=4, pen=None, brush=pg.mkBrush(255,255,255,70))
		self.drop_plot.addItem(self._samples_item)

		self._centroids_item = pg.ScatterPlotItem(size=10, pen=pg.mkPen(None), brush=pg.mkBrush(0,255,0,255))
		self.drop_plot.addItem(self._centroids_item)
		self._centroid_labels = []

		# Right panel
		panel = QtWidgets.QFrame()
		panel.setObjectName("CaliRightPanel")
		pr = QtWidgets.QVBoxLayout(panel)
		pr.setContentsMargins(8,8,8,8)
		pr.setSpacing(6)
		root.addWidget(panel, 0)

		if os.path.exists(WIZARD_W):
			header = QtWidgets.QHBoxLayout()
			logo = QtWidgets.QLabel()
			pm = QtGui.QPixmap(WIZARD_W).scaledToHeight(28, QtCore.Qt.SmoothTransformation)
			logo.setPixmap(pm)
			header.addWidget(logo, 0, QtCore.Qt.AlignLeft)
			ttl = QtWidgets.QLabel("CALI WIZARD")
			ttl.setObjectName("titleLabel")
			header.addWidget(ttl, 1, QtCore.Qt.AlignCenter)
			header.addWidget(QtWidgets.QLabel(" "), 0)
			pr.addLayout(header)

		# --- Right sidebar (cards) ---
		scroll = QtWidgets.QScrollArea()
		scroll.setWidgetResizable(True)
		pr.addWidget(scroll, 1)

		right_host = QtWidgets.QWidget()
		right = QtWidgets.QVBoxLayout(right_host)
		right.setContentsMargins(0,0,0,0)
		right.setSpacing(12)
		scroll.setWidget(right_host)

		# Drop Test Card
		if 1:
			card = CollapsibleCard("DROP TEST", parent=panel, start_collapsed=False)
			ev = card.content_layout()
			right.addWidget(card)

			# Drop toggle + flips
			row1 = QtWidgets.QHBoxLayout()
			reset_button = QtWidgets.QPushButton("Reset")
			reset_button.pressed.connect(self.reset_mode)
			reset_button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
			reset_button.setStyleSheet(reset_button.styleSheet() + " text-align:center;")

			row_flip = QtWidgets.QHBoxLayout()
			self.chk_swap = QtWidgets.QCheckBox("Swap X/Y")
			self.chk_fx   = QtWidgets.QCheckBox("Invert X")
			self.chk_fy   = QtWidgets.QCheckBox("Invert Y")
			for w in (self.chk_swap, self.chk_fx, self.chk_fy): row_flip.addWidget(w)
			row_flip.addStretch(1)
			ev.addLayout(row_flip)

			# Targets table
			ev.addWidget(QtWidgets.QLabel("Target points (mm, plane-local):"))
			self.tbl_targets = QtWidgets.QTableWidget(0, 2)
			self.tbl_targets.setHorizontalHeaderLabels(["X (mm)", "Y (mm)"])
			self.tbl_targets.horizontalHeader().setStretchLastSection(True)
			self.tbl_targets.setMaximumHeight(140)
			ev.addWidget(self.tbl_targets)
			row_tbl = QtWidgets.QHBoxLayout()
			self.btn_add = QtWidgets.QPushButton("+")
			self.btn_del = QtWidgets.QPushButton("-")
			row_tbl.addWidget(self.btn_add); row_tbl.addWidget(self.btn_del); row_tbl.addStretch(1)
			ev.addLayout(row_tbl)

			default_targs = [
				[ 150,-250], 
				[ 150, 250], 
				[-150, 250], 
				[-150,-250]
				]
			# default_targs = [
			# 	[ 180,-200], 
			# 	[ 180, 200], 
			# 	[-110, 200], 
			# 	[-110,-200]
			# 	]
			self._populate_targets(default_targs)

			ev.addWidget(QtWidgets.QLabel("Detected drops (mm):"))
			self.tbl_drops = QtWidgets.QTableWidget(0, 2)
			self.tbl_drops.setHorizontalHeaderLabels(["X (mm)", "Y (mm)"])
			self.tbl_drops.horizontalHeader().setStretchLastSection(True)
			self.tbl_drops.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
			self.tbl_drops.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
			self.tbl_drops.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
			self.tbl_drops.setMaximumHeight(140)
			ev.addWidget(self.tbl_drops)

			row_drop_tbl = QtWidgets.QHBoxLayout()
			self.btn_drop_del = QtWidgets.QPushButton("Remove selected")
			row_drop_tbl.addWidget(self.btn_drop_del); row_drop_tbl.addStretch(1)
			ev.addLayout(row_drop_tbl)

			self.btn_drop_del.clicked.connect(self._remove_selected_drop)

		# ---------- PLANE CARD ----------
		if 1:
			card_pln = CollapsibleCard("GENERATE PLANE")
			card_pln._button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
			card_pln._button.setStyleSheet(card_pln._button.styleSheet() + " text-align:center;")
			pln_layout = card_pln.content_layout()

			# Row: plane spans (boxes only)
			row_psp = QtWidgets.QWidget()
			psp = QtWidgets.QHBoxLayout(row_psp); psp.setContentsMargins(0,0,0,0); psp.setSpacing(8)

			row_w, self.sp_plane_w = _span_box("Width (X)", self.pl_size_x)
			row_l, self.sp_plane_l = _span_box("Length (Z)", self.pl_size_z)
			psp.addWidget(row_w); psp.addWidget(row_l)
			pln_layout.addWidget(row_psp)

			# Local position (store sliders & mappers)
			row_lx, self.s_lx, self.sp_lx, self.i2v_lx, self.v2i_lx, _ = make_full_slider_row("Local X", -2.0, 2.0, 0.001, 0.0, "x", " m")
			row_ly, self.s_ly, self.sp_ly, self.i2v_ly, self.v2i_ly, _ = make_full_slider_row("Local Y", -2.0, 2.0, 0.001, 0.0, "y", " m")
			row_lz, self.s_lz, self.sp_lz, self.i2v_lz, self.v2i_lz, _ = make_full_slider_row("Local Z", -2.0, 2.0, 0.001, 0.0, "z", " m")
			pln_layout.addWidget(row_lx); pln_layout.addWidget(row_ly); pln_layout.addWidget(row_lz)

			# Local rotations (store sliders & mappers)
			row_yw2, self.s_yw2, self.sp_yw2, self.i2v_yw2, self.v2i_yw2, _ = make_full_slider_row("Yaw (about n)",   -45.0, 45.0, 0.01, 0.0, "y", "°")
			row_pt2, self.s_pt2, self.sp_pt2, self.i2v_pt2, self.v2i_pt2, _ = make_full_slider_row("Pitch (about u)",  -89.0,   89.0, 0.01, 0.0, "x", "°")
			row_rl2, self.s_rl2, self.sp_rl2, self.i2v_rl2, self.v2i_rl2, _ = make_full_slider_row("Roll (about v)",   -89.0,   89.0, 0.01, 0.0, "z", "°")
			pln_layout.addWidget(row_yw2); pln_layout.addWidget(row_pt2); pln_layout.addWidget(row_rl2)

			card_pln._content.setVisible(False)
			right.addWidget(card_pln)

			# --- Plane UI wiring ---
			self.sp_plane_w.valueChanged.connect(self._plane_apply_size)
			self.sp_plane_l.valueChanged.connect(self._plane_apply_size)

			# Local position offsets
			self._bind_row(self.sp_lx, self.s_lx, self.sp_lx, self.i2v_lx, self.v2i_lx,
						lambda v: (setattr(self, "_pl_off_local", np.array([v, self._pl_off_local[1], self._pl_off_local[2]])), self._update_plane_from_ui()))
			self._bind_row(self.sp_ly, self.s_ly, self.sp_ly, self.i2v_ly, self.v2i_ly,
						lambda v: (setattr(self, "_pl_off_local", np.array([self._pl_off_local[0], v, self._pl_off_local[2]])), self._update_plane_from_ui()))
			self._bind_row(self.sp_lz, self.s_lz, self.sp_lz, self.i2v_lz, self.v2i_lz,
						lambda v: (setattr(self, "_pl_off_local", np.array([self._pl_off_local[0], self._pl_off_local[1], v])), self._update_plane_from_ui()))

			self._bind_row(self.sp_yw2, self.s_yw2, self.sp_yw2, self.i2v_yw2, self.v2i_yw2,
						lambda v: (setattr(self, "_pl_yaw", float(v)),   self._update_plane_from_ui()))
			self._bind_row(self.sp_pt2, self.s_pt2, self.sp_pt2, self.i2v_pt2, self.v2i_pt2,
						lambda v: (setattr(self, "_pl_pitch", float(v)), self._update_plane_from_ui()))
			self._bind_row(self.sp_rl2, self.s_rl2, self.sp_rl2, self.i2v_rl2, self.v2i_rl2,
						lambda v: (setattr(self, "_pl_roll", float(v)),  self._update_plane_from_ui()))


			for sp in (self.sp_lx, self.sp_ly, self.sp_lz,
					self.sp_yw2, self.sp_pt2, self.sp_rl2):
				sp.setSingleStep(0.005)

		right.addStretch(1)
		pr.addItem(QtWidgets.QSpacerItem(0, 0, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding))
		pr.addWidget(reset_button)

		# Save/Cancel
		row_sc = QtWidgets.QHBoxLayout()
		self.btn_save = QtWidgets.QPushButton("Done")
		row_sc.addWidget(self.btn_save)
		pr.addLayout(row_sc)

		# Wire up
		self.chk_swap.setChecked(self.flip_swap_xy)
		self.chk_fx.setChecked(self.flip_invert_x)
		self.chk_fy.setChecked(self.flip_invert_y)
		self.chk_swap.toggled.connect(self._on_flip_changed)
		self.chk_fx.toggled.connect(self._on_flip_changed)
		self.chk_fy.toggled.connect(self._on_flip_changed)
		self.btn_add.clicked.connect(self._add_target_row)
		self.btn_del.clicked.connect(self._del_target_row)
		self.tbl_targets.cellChanged.connect(self._on_targets_changed)
		self.btn_save.clicked.connect(self._save)

		# Connect LIGHTWEIGHT detection data from worker (NOT full frames)
		if self.worker is not None:
			# We'll use a custom lightweight signal instead
			if hasattr(self.worker, "cali_detection"):
				self.worker.cali_detection.connect(self.on_detection_data)
			# Only get visual frames at throttled rate
			if hasattr(self.worker, "cali_visual"):
				self.worker.cali_visual.connect(self.on_visual_frame)

		# Initial bounds
		self._setup_bounds()
		# self._redraw_axis_indicator()
		self._update_errors_panel()
		self._redraw_plot()
		self._refresh_drops_table()

	# ---------- Flip / UI helpers ----------
	
	def _on_plot_clicked(self, ev):
		if not ev.double() or ev.button() != QtCore.Qt.LeftButton:
			return
		vb = self.drop_plot.getPlotItem().vb
		pt = vb.mapSceneToView(ev.scenePos())   # data coords (mm) in the currently displayed frame
		x_disp, y_disp = float(pt.x()), float(pt.y())

		# convert from displayed coords back to logical (centre-origin) plane coords
		x_log, y_log = self._unapply_flips_xy(x_disp, y_disp)

		# store logical centroid for math/IO; we’ll apply flips when drawing/publishing
		if len(self._drop_centroids) < self.DROP_MAX_CLUSTERS:
			self._drop_centroids.append((x_log, y_log))
		else:
			d2 = [(x_log-u)**2 + (y_log-v)**2 for (u,v) in self._drop_centroids]
			self._drop_centroids[int(np.argmin(d2))] = (x_log, y_log)
		self._update_errors_panel()
		self._redraw_plot()
		self.update_pix()
		self._refresh_drops_table()
	
	def _set_worker(self, worker):
		self.worker = worker
		if hasattr(worker, "cali_detection"):
			worker.cali_detection.connect(self.on_detection_data)
		if hasattr(worker, "cali_visual"):
			worker.cali_visual.connect(self.on_visual_frame)

	def _on_flip_changed(self, _=None):
		self.flip_swap_xy  = self.chk_swap.isChecked()
		self.flip_invert_x = self.chk_fx.isChecked()
		self.flip_invert_y = self.chk_fy.isChecked()
		self._setup_bounds()
		self._redraw_plot()
		self._refresh_drops_table()
		# self._redraw_axis_indicator()
		self._update_errors_panel()
		if hasattr(self.worker, "update_sim_ui"):
			self.worker.update_sim_ui(self.flip_swap_xy, self.flip_invert_x, self.flip_invert_y)

	def _apply_flips_xy(self, X, Y):
		if self.flip_swap_xy:
			X, Y = Y, X
		if self.flip_invert_x:
			X = -X
		if self.flip_invert_y:
			Y = -Y
		return X, Y

	def _unapply_flips_xy(self, X, Y):
		# reverse order of _apply_flips_xy: invert Y -> invert X -> swap
		if self.flip_invert_y:
			Y = -Y
		if self.flip_invert_x:
			X = -X
		if self.flip_swap_xy:
			X, Y = Y, X
		return X, Y

	def _plane_dims_mm(self):
		if self.plane is None:
			return 2000.0, 2000.0
		W = float(self.plane.width_m)  * 1000.0
		L = float(self.plane.length_m) * 1000.0
		if self.flip_swap_xy:
			W, L = L, W
		return W, L

	def _setup_bounds(self):
		W, L = self._plane_dims_mm()
		xr, yr = 0.5*W, 0.5*L
		bnd = np.array([[-xr,-yr],[-xr,yr],[xr,yr],[xr,-yr],[-xr,-yr]], float)
		self._bounds_item.setData(bnd[:,0], bnd[:,1])
		self.drop_plot.setXRange(-xr*1.05, xr*1.05)
		self.drop_plot.setYRange(-yr*1.05, yr*1.05)
		# self._redraw_axis_indicator()

	def _plane_apply_size(self):
		self.pl_size_x = float(self.sp_plane_w.value())
		self.pl_size_z = float(self.sp_plane_l.value())

	def _bind_row(self, backing_spin, slider, ui_spin, i2v, v2i, on_change):
		"""Wire slider <-> ui_spin <-> backing_spin without feedback loops."""
		_updating = {"f": False}

		def set_all_from_value(v):
			if _updating["f"]: return
			_updating["f"] = True
			try:
				backing_spin.setValue(v)                # authoritative numeric
				slider.setValue(v2i(v))                 # slider position
				ui_spin.setValue(v)                     # visible spin
				if on_change: on_change(v)
			finally:
				_updating["f"] = False

		# From slider
		slider.valueChanged.connect(lambda i: set_all_from_value(i2v(i)))
		# From visible spin
		ui_spin.valueChanged.connect(lambda v: set_all_from_value(v))
		# From backing spin (programmatic changes/load)
		backing_spin.valueChanged.connect(lambda v: set_all_from_value(v))

		# Initialise visual controls to current backing value
		set_all_from_value(backing_spin.value())
	
	def _refresh_drops_table(self):
		if not hasattr(self, "tbl_drops"):
			return
		self.tbl_drops.blockSignals(True)
		self.tbl_drops.setRowCount(len(self._drop_centroids))
		for r, (x, y) in enumerate(self._drop_centroids):
			xi = QtWidgets.QTableWidgetItem(f"{x:.1f}")
			yi = QtWidgets.QTableWidgetItem(f"{y:.1f}")
			xi.setTextAlignment(QtCore.Qt.AlignCenter)
			yi.setTextAlignment(QtCore.Qt.AlignCenter)
			# already non-editable via NoEditTriggers, but lock flags too:
			xi.setFlags(xi.flags() & ~QtCore.Qt.ItemIsEditable)
			yi.setFlags(yi.flags() & ~QtCore.Qt.ItemIsEditable)
			self.tbl_drops.setItem(r, 0, xi)
			self.tbl_drops.setItem(r, 1, yi)
		self.tbl_drops.blockSignals(False)

	def _remove_selected_drop(self):
		r = self.tbl_drops.currentRow() if hasattr(self, "tbl_drops") else -1
		if 0 <= r < len(self._drop_centroids):
			del self._drop_centroids[r]
			if 0 <= r < len(self._drop_centroids_world):   # ← keep in sync
				del self._drop_centroids_world[r]
			self._centroids_dirty = True
			self._refresh_drops_table()
			self._update_errors_panel()
			self._redraw_plot()
			self.update_pix()

	def _seed_from_worker_plane(self, wplane: TablePlane):
		# sizes
		self.pl_size_x = float(getattr(wplane, "width_m",  self.pl_size_x))
		self.pl_size_z = float(getattr(wplane, "length_m", self.pl_size_z))

		# base pose from worker plane (u, n, v are columns)
		self._pl_R_base  = wplane.R_w
		self._pl_p0_base = np.asarray(wplane.p0, float)

		# zero local adjustments
		self._pl_off_local[:] = 0.0
		self._pl_yaw = self._pl_pitch = self._pl_roll = 0.0

		# make a private copy so CalibrationWizard owns its plane
		self.plane = TablePlane(
			n=np.asarray(wplane.n, float), p0=np.asarray(wplane.p0, float),
			u=np.asarray(wplane.u, float), v=np.asarray(wplane.v, float),
			width_m=self.pl_size_x, length_m=self.pl_size_z
		)

		# ensure all dependent UI/plots are coherent
		self._update_plane_from_ui()

	# ---------- Targets table ----------
	def _add_target_row(self):
		if self.tbl_targets.rowCount() >= 4: return
		self.tbl_targets.blockSignals(True)
		r = self.tbl_targets.rowCount()
		self.tbl_targets.insertRow(r)
		for c in range(2):
			it = QtWidgets.QTableWidgetItem("0.0")
			it.setTextAlignment(QtCore.Qt.AlignCenter)
			self.tbl_targets.setItem(r, c, it)
		self.tbl_targets.blockSignals(False)
		self._plot_targets()
		self._update_errors_panel()
	
	def _populate_targets(self, pairs):
		"""pairs: list of [x_mm, y_mm] in plane-local (centre-origin) mm."""
		# cap to 4 rows
		pairs = pairs[:4]
		self.tbl_targets.blockSignals(True)
		self.tbl_targets.clearContents()
		self.tbl_targets.setRowCount(len(pairs))
		for r, (x, y) in enumerate(pairs):
			xi = QtWidgets.QTableWidgetItem(f"{float(x):.1f}")
			yi = QtWidgets.QTableWidgetItem(f"{float(y):.1f}")
			xi.setTextAlignment(QtCore.Qt.AlignCenter)
			yi.setTextAlignment(QtCore.Qt.AlignCenter)
			self.tbl_targets.setItem(r, 0, xi)
			self.tbl_targets.setItem(r, 1, yi)
		self.tbl_targets.blockSignals(False)
		# reflect on the plot + error bars
		self._plot_targets()
		self._update_errors_panel()

	def _del_target_row(self):
		r = self.tbl_targets.currentRow()
		if r < 0: r = self.tbl_targets.rowCount()-1
		if r >= 0: self.tbl_targets.removeRow(r)
		self._plot_targets()
		self._update_errors_panel()

	def _targets_np(self):
		T = []
		for i in range(self.tbl_targets.rowCount()):
			try:
				x = float(self.tbl_targets.item(i,0).text()); y = float(self.tbl_targets.item(i,1).text())
				T.append([x,y])
			except Exception:
				pass
		return np.asarray(T, float) if T else np.empty((0,2), float)

	def _plot_targets(self):
		T = self._targets_np()
		if T.size:
			# X, Y = self._apply_flips_xy(T[:,0].copy(), T[:,1].copy())
			self._targets_item.setData(T[:,0], T[:,1])
		else:
			self._targets_item.setData([], [])

	def _on_targets_changed(self, *_):
		self._plot_targets()
		self._update_errors_panel()

	# ---------- Error computation ----------
	def _update_errors_panel(self):
		# Work in logical plane coords (no display flips for the math)
		C = np.asarray(self._drop_centroids, float) if self._drop_centroids else np.empty((0,2), float)
		T = self._targets_np()
		if C.size == 0 or T.size == 0:
			self._update_error_plots(0.0, 0.0, 0.0)
			return

		# Greedy nearest pairing (fast; up to 4)
		used = set()
		pairs = []
		for ci in range(len(C)):
			d2 = np.sum((T - C[ci])**2, axis=1)
			order = np.argsort(d2)
			ti = next((k for k in order if k not in used), order[0])
			used.add(ti); pairs.append((ci, ti))
			if len(used) == min(len(T), len(C)):
				break

		if not pairs:
			self._update_error_plots(0.0, 0.0, 0.0)
			return

		Dm = np.asarray([C[ci] for (ci, _) in pairs], float)  # drops (to move)
		Tm = np.asarray([T[ti] for (_, ti) in pairs], float)  # targets (fixed)

		# One-shot best-fit (Δx, Δy, θ) that minimizes total error
		dx, dy, dtheta_deg, rms = self._rigid_2d_dxdyth(Dm, Tm)

		# Drive the bar charts + label
		self._update_error_plots(dx, dy, dtheta_deg)
		self.lbl_transform.setText(
			f"Suggested transform — Δx: {dx:+.1f} mm,  Δy: {dy:+.1f} mm,  θ: {dtheta_deg:+.2f}°   (RMS: {rms:.1f} mm)"
		)
		
	def _rigid_2d_dxdyth(self, drops_xy, targets_xy, weights=None):
		"""
		Solve:   R * drops + t  ≈  targets
		Returns: dx_mm, dy_mm, dtheta_deg, rms_mm
		"""
		D = np.asarray(drops_xy, float)
		T = np.asarray(targets_xy, float)
		if D.size == 0 or T.size == 0 or D.shape != T.shape or D.shape[1] != 2:
			return 0.0, 0.0, 0.0, 0.0

		N = D.shape[0]
		w = np.ones((N, 1), float) if weights is None else np.asarray(weights, float).reshape(N, 1)
		W = float(w.sum())
		if W <= 0:
			return 0.0, 0.0, 0.0, 0.0

		muD = (w * D).sum(axis=0) / W
		muT = (w * T).sum(axis=0) / W
		D0  = D - muD
		T0  = T - muT

		# cross-covariance for mapping D -> T
		H = (D0 * w).T @ T0                      # (2x2)
		U, _, Vt = np.linalg.svd(H)
		R = Vt.T @ U.T                           # = V * U^T

		# enforce proper rotation (det=+1)
		if np.linalg.det(R) < 0:
			Vt[1, :] *= -1
			R = Vt.T @ U.T

		t = muT - (R @ muD)                      # (2,)

		dtheta_deg = float(np.degrees(np.arctan2(R[1, 0], R[0, 0])))
		dx, dy     = float(t[0]), float(t[1])

		resid = (D @ R.T + t) - T
		rms   = float(np.sqrt((w.T @ (resid**2).sum(axis=1)) / W))
		return dx, dy, dtheta_deg, rms


	def _metric_color(self, val, green_thr, red_thr):
		"""Return an (r,g,b) tuple from green→yellow→red based on |val|."""
		a = float(abs(val))
		if a <= green_thr: 
			t = 0.0
		elif a >= red_thr:
			t = 1.0
		else:
			t = (a - green_thr) / max(1e-6, (red_thr - green_thr))
		# linear blend: green (0,255,0) → red (255,0,0)
		r = int(255 * t)
		g = int(255 * (1.0 - t))
		b = 0
		return (r, g, b)


	# ---------- LIGHTWEIGHT Detection data path ----------
	@QtCore.pyqtSlot(tuple)
	def on_detection_data(self, data):
		t, x_mm, y_mm, xyz_cam = data
		
		if self.plane:
			Wm, Lm = self.plane.width_m * 1000.0, self.plane.length_m * 1000.0
			
			if abs(x_mm) > 0.65*Wm or abs(y_mm) > 0.65*Lm:
				return
			
			if (t - self._drop_last_set_ts) < self.DROP_REFRACTORY_S:
				return
			
			self._drop_recent.append((t, x_mm, y_mm, xyz_cam))
			self._maybe_update_active_drop(t, x_mm, y_mm, xyz_cam)
		else:
			if self.DEBUG_DROP_VERIFICATION:
				print("[DROP] No plane!")
			return

		# Try to form centroid
		formed = self._maybe_form_centroid(t)
		if formed is not None:
			cx, cy = formed
			# publish via worker
			x_out, y_out = _apply_axis_flips(self.flip_swap_xy, self.flip_invert_x, self.flip_invert_y, cx, cy)
			if hasattr(self.worker, "output_drop"):
				self.worker.output_drop(float(x_out), float(y_out))
			self._centroids_dirty = True
			self._update_errors_panel()
			self.update_pix()
			self._refresh_drops_table()  
		
		# Update plot at reasonable rate (don't redraw every single detection)
		now = time.time()
		if now - self._last_display_time > 0.05:  # 20Hz plot updates
			self._last_display_time = now
			self._redraw_plot()

	def _height_above_plane_m(self, Pw):
		n  = np.asarray(self.plane.n,  float).reshape(3,)
		p0 = np.asarray(self.plane.p0, float).reshape(3,)
		return float(np.dot(np.asarray(Pw, float) - p0, n))

	def update_pix(self):
		if not self._drop_centroids_world or self.plane is None:
			self.drop_px = []
			return None

		P = np.asarray(self._drop_centroids_world, float)  

		# Orthogonal projection onto the plane: Pp = P - n * dot(P - p0, n)
		n  = np.asarray(self.plane.n,  float).reshape(3,)
		p0 = np.asarray(self.plane.p0, float).reshape(3,)
		d  = (P - p0) @ n                     # (K,) signed distances
		Pp = P - d[:, None] * n[None, :]      # projected onto plane

		# Now make pixel dots from the plane-projected 3D points
		self.drop_px = project_points_px(Pp, self.worker.intrinsics)

	@QtCore.pyqtSlot(QtGui.QImage)
	def on_visual_frame(self, qimg):
		# Add minimal annotations
		if qimg is not None:
			if not all(self.plane.p0):
				self._seed_from_worker_plane(self.worker.plane)

			c_raw = qimage_to_bgr_np(qimg)

			c_raw = _apply_overlays(c_raw, self.worker.intrinsics, self.plane, True, False, self.worker.roi_dict)

			cv2.putText(c_raw, f"DROPS: {len(self._drop_centroids)}",	(8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)

			if len(self._drop_recent) > 0:
				cur_px = project_points_px(self._drop_recent[-1][-1], self.worker.intrinsics)[0]
				cv2.circle(c_raw, (int(cur_px[0]), int(cur_px[1])), 5, (0,0,255), 2)
			
			for idx, c in enumerate(self._drop_centroids[:4]):
				x_mm, y_mm = c
				cv2.putText(c_raw, f"#{idx+1} x:{x_mm:.1f} y:{y_mm:.1f}",
							(8, 18 + 14*(idx+1)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1, cv2.LINE_AA)

			if len(self.drop_px) > 0:
				for (x, y) in self.drop_px:
					cv2.circle(c_raw, (int(x), int(y)), 5, (0,255,0), 2)

			# Convert back to QImage for AspectImageView
			self.camLabel.setImage(bgr_np_to_qimage(c_raw))
		
	def _redraw_plot(self):
		# Samples
		if self._drop_recent:
			smp = np.asarray([[p[1],p[2]] for p in self._drop_recent], float)
			Xs, Ys = self._apply_flips_xy(smp[:,0], smp[:,1])
			self._samples_item.setData(Xs, Ys)
		else:
			self._samples_item.setData([], [])

		# Centroids + labels
		for it in self._centroid_labels: self.drop_plot.removeItem(it)
		self._centroid_labels.clear()
		if self._drop_centroids:
			ctr = np.asarray(self._drop_centroids, float)
			Cx, Cy = self._apply_flips_xy(ctr[:,0], ctr[:,1])
			self._centroids_item.setData(Cx, Cy)
			for i,(x,y) in enumerate(zip(Cx[:4], Cy[:4])):
				ti = pg.TextItem(text=f"#{i+1} x:{x:.1f} y:{y:.1f}", color=(255,255,255), anchor=(0,1))
				ti.setPos(float(x)+6, float(y)+6)
				self.drop_plot.addItem(ti)
				self._centroid_labels.append(ti)
		else:
			self._centroids_item.setData([], [])

		self._plot_targets()

	def _current_plane_dims_tuple(self):
		# returns (W_mm, L_mm) as the plot should use right now (including swap)
		W, L = self._plane_dims_mm()
		return (int(W), int(L), bool(self.flip_swap_xy), bool(self.flip_invert_x), bool(self.flip_invert_y))

	@QtCore.pyqtSlot()
	def _maybe_refresh_plane_bounds(self):
		dims = self._current_plane_dims_tuple()
		if dims != self._last_plane_dims:
			self._last_plane_dims = dims
			# Plane is now available or changed — refresh everything that depends on it
			self._setup_bounds()
			# self._redraw_axis_indicator()
			self._redraw_plot()
			self._update_errors_panel()
			self._refresh_drops_table()

	# ---------- Clustering & publishing ----------
	def _verify_ballistic_drop(self, points):
		"""Verify cluster represents a real dropping ball"""
		result = DropVerificationResult()
		result.num_points = len(points)
		
		if len(points) < self.DROP_MIN_POINTS:
			result.reason = f"Too few points ({len(points)} < {self.DROP_MIN_POINTS})"
			return result
		
		times = np.array([p[0] for p in points])
		xyz_world = np.array([p[3] for p in points])
		result.time_span_s = float(times[-1] - times[0])
		
		# Check spatial clustering
		xy_plane = np.array([[p[1], p[2]] for p in points])
		centroid_xy = xy_plane.mean(axis=0)
		distances = np.linalg.norm(xy_plane - centroid_xy, axis=1)
		result.max_distance_mm = float(distances.max())
		result.spatial_cluster_ok = result.max_distance_mm <= self.DROP_RADIUS_MM
		
		if not result.spatial_cluster_ok:
			result.reason = f"Spread {result.max_distance_mm:.1f}mm > {self.DROP_RADIUS_MM}mm"
			if self.DEBUG_DROP_VERIFICATION:
				print(f"[DROP] {result}")
			return result
		
		if self.plane is None:
			result.reason = "No plane"
			return result
		
		# Get heights above plane
		heights = np.array([self._height_above_plane_m(xyz) for xyz in xyz_world])
		result.max_height_m = float(heights.max())
		result.height_ok = result.max_height_m <= self.DROP_MAX_HEIGHT_M
		
		if not result.height_ok:
			result.reason = f"Height {result.max_height_m:.2f}m > {self.DROP_MAX_HEIGHT_M}m"
			if self.DEBUG_DROP_VERIFICATION:
				print(f"[DROP] {result}")
			return result
		
		# Check monotonic descent
		# if len(heights) >= 2:
		# 	descending = sum(1 for i in range(len(heights)-1) 
		# 	                if heights[i+1] - heights[i] < -self.DROP_DESCENT_TOLERANCE_M)
		# 	total_steps = len(heights) - 1
		# 	result.monotonic_fraction = descending / total_steps if total_steps > 0 else 0.0
		# 	result.has_descent = result.monotonic_fraction >= self.DROP_MIN_MONO_FRAC
			
		# 	if not result.has_descent:
		# 		result.reason = f"Mono {result.monotonic_fraction:.0%} < {self.DROP_MIN_MONO_FRAC:.0%}"
		# 		if self.DEBUG_DROP_VERIFICATION:
		# 			print(f"[DROP] {result}")
		# 			print(f"[DROP]   Heights: {heights}")
		# 		return result
		
		# Check descent rate
		if result.time_span_s > 1e-6:
			total_descent = heights[0] - heights[-1]
			result.avg_descent_mps = total_descent / result.time_span_s
			
			if result.avg_descent_mps < self.DROP_MIN_DESCENT_MPS:
				result.reason = f"Speed {result.avg_descent_mps:.2f} < {self.DROP_MIN_DESCENT_MPS:.2f}m/s"
				if self.DEBUG_DROP_VERIFICATION:
					print(f"[DROP] {result}")
					print(f"[DROP]   H: {heights}, Δt: {result.time_span_s:.3f}s")
				return result
		
		# Success!
		result.is_valid = True
		if self.DEBUG_DROP_VERIFICATION:
			print(f"[DROP] {result}")
			print(f"[DROP]   Heights: {heights}")
		return result

	def _maybe_form_centroid(self, now_ts: float):
		if self._active_drop is not None:
			return None
		if (now_ts - self._drop_last_set_ts) < self.DROP_REFRACTORY_S:
			return None
		if len(self._drop_recent) < self.DROP_MIN_POINTS:
			return None

		last_n = list(self._drop_recent)[-self.DROP_MIN_POINTS:]
		if (last_n[-1][0] - last_n[0][0]) > self.DROP_TIME_SPAN_S:
			return None

		# *** NEW: VERIFY BALLISTIC DROP ***
		verification = self._verify_ballistic_drop(last_n)
		if not verification.is_valid:
			if self.DEBUG_DROP_VERIFICATION:
				print(f"[DROP] Rejected: {verification.reason}")
			if len(self._drop_recent) > 10:
				self._drop_recent = deque(list(self._drop_recent)[-5:], maxlen=128)
			return None
		
		if self.DEBUG_DROP_VERIFICATION:
			print(f"[DROP] ✓ Valid drop!")
		
		# Spatial radius check
		R2 = self.DROP_RADIUS_MM**2
		for i in range(len(last_n)):
			xi, yi = last_n[i][1], last_n[i][2]
			for j in range(i+1, len(last_n)):
				dx, dy = xi - last_n[j][1], yi - last_n[j][2]
				if dx*dx + dy*dy > R2:
					return None

		cx = sum(p[1] for p in last_n) / len(last_n)
		cy = sum(p[2] for p in last_n) / len(last_n)
		cw = np.mean([np.asarray(p[3], float) for p in last_n], axis=0)

		if len(self._drop_centroids) < self.DROP_MAX_CLUSTERS:
			idx = len(self._drop_centroids)
			self._drop_centroids.append((cx, cy))
			self._drop_centroids_world.append(cw)
			self._active_drop = {
				"idx": idx, "t_start": now_ts, "t_last": now_ts,
				"count": len(last_n), "sum_world": cw * len(last_n), 
				"cx": cx, "cy": cy
			}
			if self.DEBUG_DROP_VERIFICATION:
				print(f"[DROP] Drop #{idx+1} at ({cx:.1f}, {cy:.1f})")

		self._drop_recent.clear()
		return (cx, cy)
	
	def _maybe_update_active_drop(self, t, x_mm, y_mm, xyz_world):
		ad = self._active_drop
		if ad is None:
			return

		# finalise if window/gap expired
		if (t - ad["t_start"]) > self.DROP_EXTEND_S or (t - ad["t_last"]) > self.DROP_EXTEND_GAP_S:
			self._drop_last_set_ts = ad["t_last"]    # enter refractory now
			self._active_drop = None
			self._drop_recent.clear()
			return

		# only include points that agree in plane-XY
		dx = x_mm - ad["cx"]
		dy = y_mm - ad["cy"]
		if (dx*dx + dy*dy) <= (self.DROP_EXTEND_RADIUS_MM ** 2):
			k = ad["count"]
			ad["cx"] = (ad["cx"]*k + x_mm) / (k + 1)
			ad["cy"] = (ad["cy"]*k + y_mm) / (k + 1)
			ad["sum_world"] += np.asarray(xyz_world, float)
			ad["count"] = k + 1
			ad["t_last"] = t

			# write back to lists for UI/metrics
			idx = ad["idx"]
			self._drop_centroids[idx] = (ad["cx"], ad["cy"])
			self._drop_centroids_world[idx] = ad["sum_world"] / ad["count"]

			# live refresh so plots/errors/pixels track the refinement
			self._centroids_dirty = True
			self._refresh_drops_table()
			self._update_errors_panel()
			self._redraw_plot()
			self.update_pix()

	# ---------- Save / flip propagation ----------

	def _canonicalise_base_from_current(self):
		if self.plane is None:
			return
		# Current displayed pose
		R_cur = np.column_stack([np.asarray(self.plane.u),
								np.asarray(self.plane.n),
								np.asarray(self.plane.v)])
		p0_cur = np.asarray(self.plane.p0, float)

		# locals in UI
		R_loc  = _R_yxz(self._pl_yaw, self._pl_pitch, self._pl_roll)
		offloc = np.asarray(self._pl_off_local, float)

		R_base = R_cur @ R_loc.T
		p0_base = p0_cur - R_base @ offloc

		self._pl_R_base = R_base
		self._pl_p0_base = p0_base
	
	def _reproject_drops_to_plane(self):
		if not self._drop_centroids_world or self.plane is None:
			self._drop_centroids = []
			return
		self._drop_centroids = [self._project_world_to_plane_xy(Pw)
								for Pw in self._drop_centroids_world]
		# keep UI in sync
		if hasattr(self, "_refresh_drops_table"):
			self._refresh_drops_table()
		
	def _maybe_refresh_plane_bounds(self):
		dims = self._current_plane_dims_tuple()
		if dims != self._last_plane_dims:
			self._last_plane_dims = dims
			self._setup_bounds()
			self._reproject_drops_to_plane()   # ← add this line
			self._redraw_plot()
			self._update_errors_panel()


	def _project_world_to_plane_xy(self, P_cam):
		"""Project camera XYZ to plane-local XY in millimeters (center-origin)"""
		if self.plane is None or P_cam is None:
			return None
		uvw = (np.asarray(P_cam, float) - self.plane.p0) @ self.plane.R_w
		return float(uvw[0]*1000.0), float(uvw[2]*1000.0)


	def _plane_state_for_json(self):
		# mirror PlaneSetupWizard's "plane" block
		return {
			"p0":       np.asarray(self.plane.p0, float).tolist(),
			"normal":   np.asarray(self.plane.n,  float).tolist(),
			"u":        np.asarray(self.plane.u,  float).tolist(),
			"v":        np.asarray(self.plane.v,  float).tolist(),
			"width_m":  float(self.pl_size_x),
			"length_m": float(self.pl_size_z),
			"local_offsets": [0.0, 0.0, 0.0],           # locals are baked, so zeroed
			"local_yaw_pitch_roll_deg": [0.0, 0.0, 0.0],
			"visible": True,
		}

	def _save(self):
		# 1) Emit cali data (unchanged)
		self.saved.emit({
			"flip_swap_xy": self.flip_swap_xy,
			"flip_invert_x": self.flip_invert_x,
			"flip_invert_y": self.flip_invert_y,
			"targets": self._targets_np().tolist(),
			"centroids": [list(c) for c in self._drop_centroids],
		})

		# # 2) Bake current locals into base to persist them
		# self._canonicalise_base_from_current()

		# # 3) Reset locals to zero and reflect to UI
		

		# 4) Recompute the displayed plane from the baked base (locals=0 now)
		self._update_plane_from_ui()

		# 5) Write the plane portion to the shared config JSON, same file PlaneSetupWizard uses
		try:
			state = {}
			if os.path.isfile(self.config_path):
				with open(self.config_path, "r", encoding="utf-8") as f:
					state = json.load(f)

			state["plane"] = self._plane_state_for_json()
			state["plane_modifiers"] = {"swap_xy":  self.flip_swap_xy,
										"invert_x": self.flip_invert_x,
										"invert_y": self.flip_invert_y}

			print(state)
			with open(self.config_path, "w", encoding="utf-8") as f:
				json.dump(state, f, indent=2)
			QtWidgets.QToolTip.showText(self.mapToGlobal(QtCore.QPoint(0,0)),
										f"Saved config → {os.path.basename(self.config_path)}")
		except Exception as e:
			QtWidgets.QMessageBox.warning(self, "Save error", f"Could not write config:\n{e}")
		
		self._pl_off_local = np.zeros(3, dtype=float)
		self._pl_yaw = self._pl_pitch = self._pl_roll = 0.0
		for sp, val in ((self.sp_lx, 0.0), (self.sp_ly, 0.0), (self.sp_lz, 0.0),
						(self.sp_yw2, 0.0), (self.sp_pt2, 0.0), (self.sp_rl2, 0.0)):
			sp.blockSignals(True); sp.setValue(val); sp.blockSignals(False)
		for s, v2i in ((self.s_lx, self.v2i_lx), (self.s_ly, self.v2i_ly), (self.s_lz, self.v2i_lz),
					(self.s_yw2, self.v2i_yw2), (self.s_pt2, self.v2i_pt2), (self.s_rl2, self.v2i_rl2)):
			s.blockSignals(True); s.setValue(v2i(0.0)); s.blockSignals(False)

	def _set_values(self):
		self.flip_swap_xy  = self.worker.flip_swap_xy 
		self.flip_invert_x = self.worker.flip_invert_x
		self.flip_invert_y = self.worker.flip_invert_y

		self._seed_from_worker_plane(self.worker.plane)
		self.chk_swap.setChecked(self.flip_swap_xy)
		self.chk_fx.setChecked(self.flip_invert_x)
		self.chk_fy.setChecked(self.flip_invert_y)

	def reset_mode(self):
		self._drop_recent.clear()
		self._drop_centroids = []
		self._drop_centroids_world = [] 
		self.drop_px = []
		self.worker.update_sim_ui(self.flip_swap_xy, self.flip_invert_x, self.flip_invert_y)
		self._pl_off_local = np.zeros(3, dtype=float)
		self._pl_yaw = self._pl_pitch = self._pl_roll = 0.0
		for sp, val in ((self.sp_lx, 0.0), (self.sp_ly, 0.0), (self.sp_lz, 0.0),
						(self.sp_yw2, 0.0), (self.sp_pt2, 0.0), (self.sp_rl2, 0.0)):
			sp.blockSignals(True); sp.setValue(val); sp.blockSignals(False)
		for s, v2i in ((self.s_lx, self.v2i_lx), (self.s_ly, self.v2i_ly), (self.s_lz, self.v2i_lz),
					(self.s_yw2, self.v2i_yw2), (self.s_pt2, self.v2i_pt2), (self.s_rl2, self.v2i_rl2)):
			s.blockSignals(True); s.setValue(v2i(0.0)); s.blockSignals(False)
		
		self._update_plane_from_ui()	
		self._setup_bounds()
		self._update_errors_panel()
		self._redraw_plot()
		self._refresh_drops_table()
		
	def _update_error_plots(self, tx, ty, yaw_deg):
		col_dx = self._metric_color(tx, 20.0, 50.0)
		col_dy = self._metric_color(ty, 20.0, 50.0)
		col_th = self._metric_color(yaw_deg, 5.0, 10.0)

		# 0-centered vertical bars: y0=0, height=value (positive up, negative down)
		self._bar_dx.setOpts(height=[tx], y0=[0], brush=pg.mkBrush(*col_dx))
		self._bar_dy.setOpts(height=[ty], y0=[0], brush=pg.mkBrush(*col_dy))
		self._bar_th.setOpts(height=[yaw_deg], y0=[0], brush=pg.mkBrush(*col_th))

		# constant ranges already set; just update the summary text
		# self.lbl_transform.setText(f"Suggested transform — Δx: {tx:+.1f} mm,  Δy: {ty:+.1f} mm,  θ: {yaw_deg:+.2f}°")
		return col_dx, col_dy, col_th
	
	def _apply_inverts_only(self, X, Y):
		# X, Y can be scalars or numpy arrays
		if self.flip_invert_x:
			X = -X
		if self.flip_invert_y:
			Y = -Y
		return X, Y

	def _redraw_axis_indicator(self):
		# length ~8% of shorter side, but never tiny
		W, L = self._plane_dims_mm()
		L0 = max(20.0, 0.08 * min(W, L))

		# endpoints in DISPLAY frame so they reflect flips
		dx1, dy1 = self._apply_inverts_only(np.array([L0]), np.array([0.0]))  # +X dir in display
		dx2, dy2 = self._apply_inverts_only(np.array([0.0]), np.array([L0]))  # +Y dir in display

		x1, y1 = float(dx1[0]), float(dy1[0])
		x2, y2 = float(dx2[0]), float(dy2[0])

		# --- X arrow ---
		self._axis_x_line.setData([0.0, x1], [0.0, y1])
		ang_x = math.degrees(math.atan2(y1, x1)) if (abs(x1) + abs(y1)) > 1e-6 else 0.0
		self._axis_x_tip.setStyle(angle=ang_x)
		self._axis_x_tip.setPos(x1, y1)
		# label a bit past the tip
		self._axis_x_lbl.setText("x")
		self._axis_x_lbl.setPos(x1 * 1.06, y1 * 1.06)

		# --- Y arrow ---
		self._axis_y_line.setData([0.0, x2], [0.0, y2])
		ang_y = math.degrees(math.atan2(y2, x2)) if (abs(x2) + abs(y2)) > 1e-6 else 90.0
		self._axis_y_tip.setStyle(angle=ang_y)
		self._axis_y_tip.setPos(x2, y2)
		self._axis_y_lbl.setText("y")
		self._axis_y_lbl.setPos(x2 * 1.06, y2 * 1.06)
	
	def _update_plane_from_ui(self):
		# Compose current R, p0
		R = _plane_R_from_base_and_loc(self._pl_R_base, self._pl_yaw, self._pl_pitch, self._pl_roll, False)
		p0 = _plane_p0_from_base_and_loc(R, self._pl_off_local, self._pl_p0_base)

		u, n, v = R[:,0], R[:,1], R[:,2]
		self.plane = TablePlane(n=n, p0=p0, u=u, v=v, width_m=self.pl_size_x, length_m=self.pl_size_z)

		# NEW: always reproject + refresh (even if dims didn't change)
		self._reproject_drops_to_plane()
		self._redraw_plot()
		self._update_errors_panel()
		self._refresh_drops_table()

class DropVerificationResult:
	"""Stores detailed verification results for debugging"""
	def __init__(self):
		self.is_valid = False
		self.reason = ""
		self.num_points = 0
		self.time_span_s = 0.0
		self.spatial_cluster_ok = False
		self.max_distance_mm = 0.0
		self.has_descent = False
		self.avg_descent_mps = 0.0
		self.monotonic_fraction = 0.0
		self.max_height_m = 0.0
		self.height_ok = False
		
	def __str__(self):
		if self.is_valid:
			return f"✓ VALID: {self.num_points}pts, {self.time_span_s:.3f}s, {self.avg_descent_mps:.2f}m/s, mono={self.monotonic_fraction:.0%}"
		return f"✗ {self.reason}"