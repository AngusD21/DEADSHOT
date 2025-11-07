import sys, os, time, math, cv2
from collections import deque
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from Ball_Tracking.graphics_objects import (
	AspectImageView, CollapsibleCard, bgr_np_to_qimage
)
from Ball_Tracking.plane_math import project_points_px, _apply_axis_flips

WIZARD_W = "Assets/WIZARD_W.png"

class CalibrationWizard(QtWidgets.QWidget):
	saved = QtCore.pyqtSignal(dict)
	canceled = QtCore.pyqtSignal()

	def __init__(self, worker=None, parent=None, config_path=None):
		super().__init__(parent)
		self.worker = worker

		# ---- Drop-test params & state ----
		self.DROP_RADIUS_MM      = 50.0
		self.DROP_TIME_SPAN_S    = 0.5
		self.DROP_REFRACTORY_S   = 1.0
		self.DROP_MAX_CLUSTERS   = 4

		self._drop_recent      = deque(maxlen=128)   # (ts, x_mm, y_mm) centre-origin
		self._drop_centroids   = []                  # [(x_mm, y_mm)]
		self._drop_last_set_ts = 0.0
		self._centroids_dirty  = False               # for computing drop_px
		self.drop_px           = []                  # camera-projected centroid pixels

		# Flip flags
		self.flip_swap_xy  = True
		self.flip_invert_x = True
		self.flip_invert_y = True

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

		left = QtWidgets.QVBoxLayout()
		left.setSpacing(6)
		root.addLayout(left, 1)

		# Top row: depth (left) + error bars (right)
		top_row = QtWidgets.QHBoxLayout()
		top_row.setSpacing(6)
		left.addLayout(top_row, 1)

		self.camLabel = AspectImageView(self)
		top_row.addWidget(self.camLabel, 2)

		# Error Plot (0-centered bars)
		self.err_plot = pg.PlotWidget(background='k')
		self.err_plot.setMenuEnabled(False)
		self.err_plot.hideButtons()
		for ax_id in ('left','bottom'):
			ax = self.err_plot.getAxis(ax_id)
			ax.setPen((200,200,200))
			ax.setTextPen((220,220,220))
		self.err_plot.showGrid(x=True, y=True, alpha=0.2)
		self.err_plot.setLabel('bottom', '')
		self.err_plot.setLabel('left',   'Shift / Rotation')
		self.err_plot.setXRange(-0.5, 2.5)        # 3 categories at x=0,1,2
		self.err_plot.setYRange(-60, 60)          # symmetric; auto-scales later
		# Correct tick order: (value, label)
		self.err_plot.getAxis('bottom').setTicks([[(0,"Δx (mm)"), (1,"Δy (mm)"), (2,"θ (°)")]])

		# Three single-bar items so we can color them independently; y0=0 makes them 0-centered
		self._bar_dx = pg.BarGraphItem(x=[0], height=[0], width=0.6, y0=[0], brush=pg.mkBrush(0,200,0))
		self._bar_dy = pg.BarGraphItem(x=[1], height=[0], width=0.6, y0=[0], brush=pg.mkBrush(0,200,0))
		self._bar_th = pg.BarGraphItem(x=[2], height=[0], width=0.6, y0=[0], brush=pg.mkBrush(0,200,0))
		self.err_plot.addItem(self._bar_dx)
		self.err_plot.addItem(self._bar_dy)
		self.err_plot.addItem(self._bar_th)

		top_row.addWidget(self.err_plot)

		# Bottom row: plane plot
		self.drop_plot = pg.PlotWidget(background='k')
		self.drop_plot.setAspectLocked(True)
		self.drop_plot.setMenuEnabled(False)
		self.drop_plot.showGrid(x=True, y=True, alpha=0.2)
		for ax_id in ('left','bottom'):
			ax = self.drop_plot.getAxis(ax_id)
			ax.setPen((200,200,200))
			ax.setTextPen((220,220,220))
		self.drop_plot.setLabel('bottom', 'Plane X (mm)')
		self.drop_plot.setLabel('left',   'Plane Y (mm)')
		left.addWidget(self.drop_plot, 1)

		self.drop_plot.scene().sigMouseClicked.connect(self._on_plot_clicked)

		# Suggestion vectors on the plane plot
		self._sugg_anchor_item = pg.ScatterPlotItem(size=6, pen=pg.mkPen(None), brush=pg.mkBrush(200,200,200,120))
		self.drop_plot.addItem(self._sugg_anchor_item)

		# X-component arrow (line + tip)
		self._sugg_x_line = pg.PlotDataItem(pen=pg.mkPen(0,200,0, 220, width=2))
		self._sugg_x_tip  = pg.ArrowItem(angle=0, headLen=12, tipAngle=30, brush=(0,200,0), pen=(0,200,0))
		self.drop_plot.addItem(self._sugg_x_line)
		self.drop_plot.addItem(self._sugg_x_tip)

		# Y-component arrow
		self._sugg_y_line = pg.PlotDataItem(pen=pg.mkPen(0,200,0, 220, width=2))
		self._sugg_y_tip  = pg.ArrowItem(angle=90, headLen=12, tipAngle=30, brush=(0,200,0), pen=(0,200,0))
		self.drop_plot.addItem(self._sugg_y_line)
		self.drop_plot.addItem(self._sugg_y_tip)

		# Rotation semi-arc + arrow + label
		self._sugg_rot_arc = pg.PlotDataItem(pen=pg.mkPen(255,180,90, 220, width=2))
		self._sugg_rot_tip = pg.ArrowItem(angle=0, headLen=10, tipAngle=30, brush=(255,180,90), pen=(255,180,90))
		self._sugg_rot_lbl = pg.TextItem("", color=(255,180,90))
		self.drop_plot.addItem(self._sugg_rot_arc)
		self.drop_plot.addItem(self._sugg_rot_tip)
		self.drop_plot.addItem(self._sugg_rot_lbl)

		# Plot items
		self._bounds_item = pg.PlotDataItem(pen=pg.mkPen(150,150,150,180, width=2))
		self.drop_plot.addItem(self._bounds_item)

		self._targets_item = pg.ScatterPlotItem(size=10, pen=pg.mkPen(255,255,255,200, width=2), brush=None)
		self.drop_plot.addItem(self._targets_item)

		self._samples_item = pg.ScatterPlotItem(size=4, pen=None, brush=pg.mkBrush(255,255,255,70))
		self.drop_plot.addItem(self._samples_item)

		self._centroids_item = pg.ScatterPlotItem(size=10, pen=pg.mkPen(None), brush=pg.mkBrush(255,0,0,255))
		self.drop_plot.addItem(self._centroids_item)
		self._centroid_labels = []

		# Corner "±x, ±y" labels (reused)
		self._corner_labels = {
			"bl": pg.TextItem("", color=(180,180,255), anchor=(1.0, 1.2)),
			"br": pg.TextItem("", color=(180,180,255), anchor=(-0.1, 1.2)),
			"tl": pg.TextItem("", color=(180,180,255), anchor=(1.0, -0.2)),
			"tr": pg.TextItem("", color=(180,180,255), anchor=(-0.1,-0.2)),
		}
		for it in self._corner_labels.values():
			self.drop_plot.addItem(it)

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
			ttl = QtWidgets.QLabel("CALIBRATION WIZARD")
			ttl.setObjectName("titleLabel")
			header.addWidget(ttl, 1, QtCore.Qt.AlignCenter)
			header.addWidget(QtWidgets.QLabel(" "), 0)
			pr.addLayout(header)

		card = CollapsibleCard("DROP TEST", parent=panel, start_collapsed=False)
		ev = card.content_layout()
		pr.addWidget(card)

		# Drop toggle + flips
		row1 = QtWidgets.QHBoxLayout()
		reset_button = QtWidgets.QPushButton("Reset")
		reset_button.pressed.connect(self.reset_mode)
		pr.addWidget(reset_button)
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

		pr.addItem(QtWidgets.QSpacerItem(0, 0, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding))

		default_targs = [[350,-350], [350,350], [-350,350], [-350,-350]]
		self._populate_targets(default_targs)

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
		self._update_corner_labels()
		self._update_errors_panel()
		self._redraw_plot()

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
		self._update_corner_labels()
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
		if self.worker is None or self.worker.plane is None:
			return 2000.0, 2000.0
		W = float(self.worker.plane.width_m)  * 1000.0
		L = float(self.worker.plane.length_m) * 1000.0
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
		self._update_corner_labels() 

	def _update_corner_labels(self):
		W, L = self._plane_dims_mm()
		xr, yr = 0.5*W, 0.5*L
		pos = {"bl": (-xr, -yr), "br": (xr, -yr), "tl": (-xr, yr), "tr": (xr, yr)}
		for k, (x,y) in pos.items():
			self._corner_labels[k].setPos(x, y)
		base = {"bl":("-x","-y"), "br":("+x","-y"), "tl":("-x","+y"), "tr":("+x","+y")}
		def flip_labs(xlab, ylab):
			if self.flip_swap_xy: xlab, ylab = ylab, xlab
			if self.flip_invert_x: xlab = "+x" if xlab=="-x" else "-x" if xlab=="+x" else xlab
			if self.flip_invert_y: ylab = "+y" if ylab=="-y" else "-y" if ylab=="+y" else ylab
			return f"{xlab},{ylab}"
		for k in base:
			self._corner_labels[k].setText(flip_labs(*base[k]))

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
			X, Y = self._apply_flips_xy(T[:,0].copy(), T[:,1].copy())
			self._targets_item.setData(X, Y)
		else:
			self._targets_item.setData([], [])

	def _on_targets_changed(self, *_):
		self._plot_targets()
		self._update_errors_panel()

	# ---------- Error computation ----------

	def _update_errors_panel(self):
		# Work in logical coords (no flips for the math)
		C = np.asarray(self._drop_centroids, float) if self._drop_centroids else np.empty((0,2), float)
		T = self._targets_np()
		if C.size == 0 or T.size == 0:
			col_dx, col_dy, col_th = self._update_error_bars(0, 0, 0)
			self._draw_suggestion_vectors(0, 0, 0, col_dx, col_dy, col_th) 
			return

		# Greedy nearest pairing T↔C (fast; ≤4 points)
		used = set(); pairs=[]
		for ci in range(len(C)):
			d2 = np.sum((T - C[ci])**2, axis=1)
			order = np.argsort(d2)
			ti = next((k for k in order if k not in used), order[0])
			used.add(ti); pairs.append((ti, ci))
			if len(used) == min(len(T), len(C)): break

		if len(pairs) == 0:
			col_dx, col_dy, col_th = self._update_error_bars(0, 0, 0)
			self._draw_suggestion_vectors(0, 0, 0, col_dx, col_dy, col_th) 
			return

		Tm = np.asarray([T[i] for i,_ in pairs], float)
		Cm = np.asarray([C[j] for _,j in pairs], float)

		# Best-fit rigid transform (2D Kabsch)
		Tbar = Tm.mean(axis=0, keepdims=True)
		Cbar = Cm.mean(axis=0, keepdims=True)
		Tc = Tm - Tbar
		Cc = Cm - Cbar
		if len(pairs) >= 2:
			H = Tc.T @ Cc
			U, _, Vt = np.linalg.svd(H)
			R = U @ Vt
			# enforce proper rotation (det=+1)
			if np.linalg.det(R) < 0:
				U[:,1] *= -1
				R = U @ Vt
		else:
			R = np.eye(2)

		# signed yaw (rad → deg), translation t so that R*T + t ≈ C
		yaw = math.atan2(R[1,0], R[0,0])
		t   = (Cbar.T - R @ Tbar.T).ravel()  # [tx, ty]
		tx, ty, yaw_deg = float(t[0]), float(t[1]), math.degrees(yaw)

		# Update bar plot + draw vectors on the plane plot
		col_dx, col_dy, col_th = self._update_error_bars(tx, ty, yaw_deg)
		self._draw_suggestion_vectors(tx, ty, yaw_deg, col_dx, col_dy, col_th)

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

	def _update_error_bars(self, tx, ty, yaw_deg):
		"""0-centered bars with per-metric color & autoscale."""
		# thresholds
		col_dx = self._metric_color(tx, green_thr=20.0, red_thr=50.0)
		col_dy = self._metric_color(ty, green_thr=20.0, red_thr=50.0)
		col_th = self._metric_color(yaw_deg, green_thr=5.0, red_thr=10.0)

		# update bars (y0=0 so negative values extend downward)
		self._bar_dx.setOpts(height=[tx], y0=[0], brush=pg.mkBrush(*col_dx))
		self._bar_dy.setOpts(height=[ty], y0=[0], brush=pg.mkBrush(*col_dy))
		self._bar_th.setOpts(height=[yaw_deg], y0=[0], brush=pg.mkBrush(*col_th))

		m = max(10.0, abs(tx), abs(ty), abs(yaw_deg))
		self.err_plot.setYRange(-1.2*m, 1.2*m, padding=0.05)

		# return colors so the plane vectors match
		return col_dx, col_dy, col_th

	def _suggest_anchor_display_xy(self):
		"""Compute the display-frame anchor: 100 mm right of rightmost TARGET, y=0."""
		T = self._targets_np()
		if T.size == 0:
			# fallback near right bound
			W, _ = self._plane_dims_mm()
			anchor_x_disp, anchor_y_disp = self._apply_flips_xy(np.array([0.4*W]), np.array([0.0]))
			return float(anchor_x_disp[0]), float(anchor_y_disp[0])

		# rightmost target in display frame
		Xd, Yd = self._apply_flips_xy(T[:,0].copy(), T[:,1].copy())
		x_right = float(np.max(Xd))
		anchor_x = x_right + 100.0  # +100 mm to the right
		anchor_y = 0.0
		return anchor_x, anchor_y

	def _draw_suggestion_vectors(self, tx, ty, yaw_deg, col_dx, col_dy, col_th):
		"""Draw x, y component arrows + rotation arc at the side of the plane plot."""
		ax, ay = self._suggest_anchor_display_xy()

		# Colors
		pen_x = pg.mkPen(*col_dx, 220, width=2)
		pen_y = pg.mkPen(*col_dy, 220, width=2)
		pen_t = pg.mkPen(*col_th, 220, width=2)

		# Convert logical tx,ty to display (respect flips for drawing)
		dx, dy = self._apply_flips_xy(np.array([tx]), np.array([ty]))
		dx = float(dx[0]); dy = float(dy[0])

		# X-component arrow along +x / -x
		self._sugg_x_line.setPen(pen_x)
		self._sugg_x_line.setData([ax, ax + dx], [ay, ay])
		ang_x = 0.0 if dx >= 0 else 180.0
		self._sugg_x_tip.setStyle(angle=ang_x)
		self._sugg_x_tip.setBrush(pg.mkBrush(*col_dx))
		self._sugg_x_tip.setPen(pg.mkPen(*col_dx))
		self._sugg_x_tip.setPos(ax + dx, ay)

		# Y-component arrow along +y / -y
		self._sugg_y_line.setPen(pen_y)
		self._sugg_y_line.setData([ax, ax], [ay, ay + dy])
		ang_y = 90.0 if dy >= 0 else -90.0
		self._sugg_y_tip.setStyle(angle=ang_y)
		self._sugg_y_tip.setBrush(pg.mkBrush(*col_dy))
		self._sugg_y_tip.setPen(pg.mkPen(*col_dy))
		self._sugg_y_tip.setPos(ax, ay + dy)

		# Invisible anchor dot (helps debugging placement)
		self._sugg_anchor_item.setData([ax], [ay])

		# Rotation semi-arc (±). Use fixed radius.
		self._sugg_rot_arc.setPen(pen_t)
		theta = math.radians(yaw_deg)
		if abs(theta) < 1e-3:
			self._sugg_rot_arc.setData([], [])
			self._sugg_rot_tip.setVisible(False)
			self._sugg_rot_lbl.setText("")
			return

		R = max(60.0, 0.3*max(abs(dx), abs(dy), 100.0))   # arc radius
		n = max(16, int(48 * min(1.0, abs(theta)/math.pi)))
		ths = np.linspace(0.0, theta, n)  # CCW if +θ, CW if −θ
		axs = ax + R * np.cos(ths)
		ays = ay + R * np.sin(ths)
		self._sugg_rot_arc.setData(axs, ays)

		# tip
		if len(axs) >= 2:
			ex, ey = float(axs[-1]), float(ays[-1])
			vx, vy = ex - float(axs[-2]), ey - float(ays[-2])
			a2 = math.degrees(math.atan2(vy, vx))
			self._sugg_rot_tip.setVisible(True)
			self._sugg_rot_tip.setStyle(angle=a2)
			self._sugg_rot_tip.setBrush(pg.mkBrush(*col_th))
			self._sugg_rot_tip.setPen(pg.mkPen(*col_th))
			self._sugg_rot_tip.setPos(ex, ey)
		else:
			self._sugg_rot_tip.setVisible(False)

		# label
		self._sugg_rot_lbl.setText(f"{yaw_deg:+.2f}°")
		self._sugg_rot_lbl.setPos(axs[-1]*1.02 - 0.02*ax, ays[-1]*1.02 - 0.02*ay)

	# ---------- LIGHTWEIGHT Detection data path ----------

	@QtCore.pyqtSlot(tuple)
	def on_detection_data(self, data):
		"""
		Receives lightweight detection data: (timestamp, x_mm, y_mm, xyz_cam)
		This runs the clustering logic WITHOUT heavy image processing
		"""
		t, x_mm, y_mm, xyz_cam = data
		
		# Store detection
		if self.worker and self.worker.plane:
			Wm = self.worker.plane.width_m * 1000.0
			Lm = self.worker.plane.length_m * 1000.0
			if abs(x_mm) < 0.65*Wm and abs(y_mm) < 0.65*Lm:
				self._drop_recent.append((t, x_mm, y_mm))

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
		
		# Update plot at reasonable rate (don't redraw every single detection)
		now = time.time()
		if now - self._last_display_time > 0.05:  # 20Hz plot updates
			self._last_display_time = now
			self._redraw_plot()

	@QtCore.pyqtSlot(QtGui.QImage)
	def on_visual_frame(self, qimg):
		"""
		Receives pre-rendered visual frames at throttled rate
		Worker only sends these occasionally (e.g., 10 FPS)
		"""
		self.camLabel.setImage(qimg)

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
			self._update_corner_labels()
			self._redraw_plot()
			self._update_errors_panel()

	# ---------- Clustering & publishing ----------

	def _maybe_form_centroid(self, now_ts: float):
		if (now_ts - self._drop_last_set_ts) < self.DROP_REFRACTORY_S:
			return None
		if len(self._drop_recent) < 5:
			return None
		last5 = list(self._drop_recent)[-5:]
		if (last5[-1][0] - last5[0][0]) > self.DROP_TIME_SPAN_S:
			return None
		R2 = self.DROP_RADIUS_MM**2
		for i in range(5):
			xi, yi = last5[i][1], last5[i][2]
			for j in range(i+1, 5):
				dx = xi-last5[j][1]; dy = yi-last5[j][2]
				if dx*dx + dy*dy > R2: return None
		cx = sum(p[1] for p in last5) / 5.0
		cy = sum(p[2] for p in last5) / 5.0
		if len(self._drop_centroids) < self.DROP_MAX_CLUSTERS:
			self._drop_centroids.append((cx, cy))
		else:
			d2 = [(cx-u)**2 + (cy-v)**2 for (u,v) in self._drop_centroids]
			self._drop_centroids[int(np.argmin(d2))] = (cx, cy)
		self._drop_last_set_ts = now_ts
		return (cx, cy)

	# ---------- Save / flip propagation ----------

	def _save(self):
		self.saved.emit({
			"flip_swap_xy": self.flip_swap_xy,
			"flip_invert_x": self.flip_invert_x,
			"flip_invert_y": self.flip_invert_y,
			"targets": self._targets_np().tolist(),
			"centroids": [list(c) for c in self._drop_centroids],
		})

	def reset_mode(self):
		self._drop_recent.clear()
		self._drop_centroids = []
		self.drop_px = []
		self.worker.update_sim_ui(self.flip_swap_xy, self.flip_invert_x, self.flip_invert_y)
		self._setup_bounds()
		self._update_corner_labels()
		self._update_errors_panel()
		self._redraw_plot()