import sys, os, time, json, math, cv2, serial
from dataclasses import dataclass
from collections import deque
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
import pyqtgraph.opengl as gl

from Ball_Tracking.graphics_objects import AspectImageView, CollapsibleCard, _apply_overlays, _apply_rotation, _roi_colouring, bgr_np_to_qimage, qimage_to_bgr_np
from Ball_Tracking.plane_math import _apply_axis_flips, overlay_plane_and_roi_on_bgr, project_points_px

PLANE_W = "Assets/PLANE_W.png"
PLAY_W = "Assets/PLAY_W.png"
WIZARD_W = "Assets/WIZARD_W.png"

class CalibrationWizard(QtWidgets.QWidget):
	saved = QtCore.pyqtSignal(dict)   # emits box dict on Save
	canceled = QtCore.pyqtSignal()    # emits on Cancel

	def __init__(self, worker=None, parent=None, config_path=None):
		super().__init__(parent)
		self.worker = worker

		self.drop_px = []

		# Drop-test parameters
		self.DROP_RADIUS_MM      = 50.0
		self.DROP_TIME_SPAN_S    = 0.5
		self.DROP_REFRACTORY_S   = 2.0
		self.DROP_MAX_CLUSTERS   = 4

		self._drop_recent   = deque(maxlen=50)
		self._drop_centroids = []              
		self._drop_last_set_ts = 0.0

		self.flip_swap_xy  = False   # button 1
		self.flip_invert_x = False   # button 2
		self.flip_invert_y = False   # button 3

		# Layout: GL on the left, controls on the right
		root = QtWidgets.QHBoxLayout(self)
		root.setContentsMargins(8,8,8,8)
		root.setSpacing(8)

		self.leftV = QtWidgets.QVBoxLayout()
		root.addLayout(self.leftV)
		self.leftV.setContentsMargins(0,0,0,0)

		# H box for plot and error indicators
		self.left_top_H = QtWidgets.QHBoxLayout()
		self.camLabel = AspectImageView(self)
		self.left_top_H.addWidget(self.camLabel, 1)

		# Add error indicators here
		# self.left_top_H.addWidget(self.error_ind, 1)

		self.leftV.addLayout(self.left_top_H)

		# --- Drop plane plot (2D) ---
		self.drop_plot = pg.PlotWidget(background='k')
		self.leftV.addWidget(self.drop_plot)

		# Drop Plot
		self.drop_plot.setAspectLocked(True)  # 1:1 aspect
		self.drop_plot.setMenuEnabled(False)
		self.drop_plot.showGrid(x=True, y=True, alpha=0.2)
		self.drop_plot.getAxis('left').setPen((200,200,200))
		self.drop_plot.getAxis('bottom').setPen((200,200,200))
		self.drop_plot.getAxis('left').setTextPen((220,220,220))
		self.drop_plot.getAxis('bottom').setTextPen((220,220,220))
		self.drop_plot.setLabel('bottom', 'Plane X (mm)')
		self.drop_plot.setLabel('left',   'Plane Y (mm)')
		self._drop_bounds_item = pg.PlotDataItem(pen=pg.mkPen(150,150,150,180, width=2))
		self.drop_plot.addItem(self._drop_bounds_item)
		self._drop_all_item = pg.ScatterPlotItem(size=4,
												pen=None,
												brush=pg.mkBrush(255,255,255,70))
		self.drop_plot.addItem(self._drop_all_item)
		self._drop_ctr_item = pg.ScatterPlotItem(size=10,
												pen=pg.mkPen(None),
												brush=pg.mkBrush(255,0,0,255))
		self.drop_plot.addItem(self._drop_ctr_item)
		self._drop_ctr_labels = []

		# ---------- Right panel ----------
		if 1:
			panel = QtWidgets.QFrame()
			panel.setObjectName("CaliRightPanel")
			panel_layout = QtWidgets.QVBoxLayout(panel)
			panel_layout.setContentsMargins(8, 8, 8, 8)
			panel_layout.setSpacing(6)
			root.addWidget(panel, 0)

			# Title
			if os.path.exists(WIZARD_W):
				small_logo = QtWidgets.QLabel()
				pm = QtGui.QPixmap(WIZARD_W).scaledToHeight(28, QtCore.Qt.SmoothTransformation)
				small_logo.setPixmap(pm)
				small_logo.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
				small_logo.setMinimumWidth(pm.width())
				spaced = QtWidgets.QHBoxLayout()
				for ch in " CALIBRATION WIZARD ":
					lbl = QtWidgets.QLabel(ch)
					lbl.setObjectName("titleLabel")
					spaced.addWidget(lbl, 1, QtCore.Qt.AlignCenter)
				spaced.addWidget(small_logo, 1, QtCore.Qt.AlignCenter) 
				spaced.addWidget(QtWidgets.QLabel(' '), 1, QtCore.Qt.AlignCenter) 
			panel_layout.addLayout(spaced)
		
			drop_card = CollapsibleCard("DROP TEST", parent=panel, start_collapsed=True)
			ev_layout = drop_card.content_layout()
			drop_card._button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
			drop_card._button.setStyleSheet(drop_card._button.styleSheet() + " text-align:center;")

			reset_button = QtWidgets.QPushButton("Reset")
			reset_button.pressed.connect(self.reset_mode)
			ev_layout.addWidget(reset_button)
			reset_button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
			reset_button.setStyleSheet(reset_button.styleSheet() + " text-align:center;")

			row_flip = QtWidgets.QHBoxLayout()

			self.chk_swap = QtWidgets.QCheckBox("Swap X/Y")
			self.chk_fx   = QtWidgets.QCheckBox("Invert X")
			self.chk_fy   = QtWidgets.QCheckBox("Invert Y")

			row_flip.addWidget(self.chk_swap)
			row_flip.addWidget(self.chk_fx)
			row_flip.addWidget(self.chk_fy)
			row_flip.addStretch(1)

			ev_layout.addLayout(row_flip)

			# Wire to worker
			self.chk_swap.toggled.connect(self._on_flip_changed)
			self.chk_fx.toggled.connect(self._on_flip_changed)
			self.chk_fy.toggled.connect(self._on_flip_changed)

			panel_layout.addWidget(drop_card)

			btn_row = QtWidgets.QHBoxLayout()
			self.btn_save    = QtWidgets.QPushButton("Save")
			self.btn_cancel  = QtWidgets.QPushButton("Cancel")
			btn_row.addWidget(self.btn_cancel)
			btn_row.addWidget(self.btn_save)
			panel_layout.addLayout(btn_row)

			self.btn_save.clicked.connect(self._save)
			self.btn_cancel.clicked.connect(self.canceled.emit)
	
	def _save(self):
		self.saved.emit([self.flip_swap_xy, self.flip_invert_x, self.flip_invert_y])
		
	def _on_flip_changed(self, _=None):
		# Push flags into the worker
		self.set_flip_swap_xy(self.chk_swap.isChecked())
		self.set_flip_invert_x(self.chk_fx.isChecked())
		self.set_flip_invert_y(self.chk_fy.isChecked())

		self._setup_drop_bounds()
		self._redraw_drop_plot_from_cache()
		self.worker.update_sim_ui(self.flip_swap_xy, self.flip_invert_x, self.flip_invert_y)

	def _apply_flips_to_xy(self, X, Y, flip_tuple=None):
		# flip_tuple comes from payload; if None, read from checkboxes
		if flip_tuple is None:
			swap = self.chk_swap.isChecked()
			fx   = self.chk_fx.isChecked()
			fy   = self.chk_fy.isChecked()
		else:
			swap, fx, fy = flip_tuple

		if swap:
			X, Y = Y, X
		if fx:
			X = -X
		if fy:
			Y = -Y
		return X, Y

	def _setup_drop_bounds(self):
		# plane dims in mm
		W = float(self.worker.plane.width_m)  * 1000.0
		L = float(self.worker.plane.length_m) * 1000.0

		# read the UI toggle (or use payload flip tuple if you prefer)
		swap = self.chk_swap.isChecked()
		if swap:
			W, L = L, W

		# draw a 0..W by 0..L rectangle
		bx = np.array([-W/2, W/2, W/2, -W/2, -W/2], float)
		by = np.array([-L/2, -L/2, L/2, L/2, -L/2], float)
		self._drop_bounds_item.setData(bx, by)

		# keep the view sane
		self.drop_plot.setXRange(-W*0.55, W*0.55, padding=0)
		self.drop_plot.setYRange(-L*0.55, L*0.55, padding=0)

		# (optional) annotate axis label so it's obvious
		lbl = "Plane X (mm)" + (" [swapped]" if swap else "")
		self.drop_plot.setLabel('bottom', lbl)
		self.drop_plot.setLabel('left',   "Plane Y (mm)")
	
	def _redraw_drop_plot_from_cache(self, _=None):
		if getattr(self, "_last_drop_payload", None):
			# Reuse the latest payload; UI will apply current checkbox flips
			p = dict(self._last_drop_payload)
			# override flip in payload with current UI state so redraw uses live buttons
			p["flip"] = (self.chk_swap.isChecked(), self.chk_fx.isChecked(), self.chk_fy.isChecked())
			self.on_drop_update(p)

	def on_drop_update(self, payload):
		self._last_drop_payload = payload

		smp = payload.get("samples")
		ctr = payload.get("centroids")
		flip = payload.get("flip")
		# Update all-sample scatter
		if smp is not None and smp.size:
			Xs, Ys = smp[:,0].copy(), smp[:,1].copy()
			Xs, Ys = self._apply_flips_to_xy(Xs, Ys, flip)
			self._drop_all_item.setData(Xs, Ys)
		else:
			self._drop_all_item.setData([], [])

		# Clear old labels
		for it in self._drop_ctr_labels:
			self.drop_plot.removeItem(it)
		self._drop_ctr_labels.clear()

		if ctr is not None and ctr.size:
			Cx, Cy = ctr[:,0].copy(), ctr[:,1].copy()
			Cx, Cy = self._apply_flips_to_xy(Cx, Cy, flip)
			self._drop_ctr_item.setData(Cx, Cy)
			for i, (x, y) in enumerate(zip(Cx[:4], Cy[:4])):
				lbl = pg.TextItem(text=f"#{i+1} x:{x:.1f} y:{y:.1f}", color=(255,255,255), anchor=(0,1))
				lbl.setPos(float(x)+6, float(y)+6)
				self.drop_plot.addItem(lbl)
				self._drop_ctr_labels.append(lbl)
		else:
			self._drop_ctr_item.setData([], [])

	def reset_mode(self):
		self._drop_recent.clear()
		self._drop_centroids = []
		self.drop_px = []
		self.worker.update_sim_ui(self.flip_swap_xy, self.flip_invert_x, self.flip_invert_y)

	def _project_xyz_to_plane_xy_mm(self, P_cam: np.ndarray):
		"""
		Project camera-space point to plane, then convert to local plane (u,v) in mm.
		Returns (x_mm, y_mm) in your plane's local coordinates.
		"""
		if self.worker.plane is None or P_cam is None:
			return None
	
		uvw = (P_cam - self.worker.plane.p0) @ self.worker.plane.R_w
		# Local “table” X/Y = uvw[0], uvw[1]; convert to millimetres
		x_mm = float(uvw[0] * 1000.0)
		y_mm = float(uvw[2] * 1000.0)
		return (x_mm, y_mm)

	def _drop_test_tick(self, depth_u16):
		# Reuse your global idle detector (fast blobs inside depth band / ROI).
		_, xyz_p = self.worker._global_detect(depth_u16)
		ts = time.time()

		if xyz_p is not None:
			xy_mm = self._project_xyz_to_plane_xy_mm(xyz_p)
			if (
				xy_mm is not None
				and abs(xy_mm[0]) < 0.65 * self.worker.plane.width_m * 1000.0
				and abs(xy_mm[1]) < 0.65 * self.worker.plane.length_m * 1000.0
			):
				self._drop_recent.append((ts, float(xy_mm[0]), float(xy_mm[1])))

			formed = self._form_drop_cluster(ts)
			if formed:
				# publish immediately to GantrySim and mark refractory
				cx, cy = formed
				x_out, y_out = _apply_axis_flips(self.flip_swap_xy, self.flip_invert_x, self.flip_invert_y, float(cx), float(cy))
				self.worker.output_drop(x_out, y_out)

				wrld_xyz = []
				for c in self._drop_centroids:
					cx_mm, cy_mm = c
					# local plane coords in METERS, with w=0 on the plane
					uvw_local = np.array([cx_mm / 1000.0, 0.0, cy_mm / 1000.0], dtype=float)
					# plane.R_w should map local->world; p0 is plane origin in world
					pw = (self.worker.plane.R_w @ uvw_local) + self.worker.plane.p0
					wrld_xyz.append(pw)

				if not wrld_xyz:
					return None

				wrld_xyz = np.vstack(wrld_xyz)  # (K,3)
				self.drop_px = project_points_px(wrld_xyz, self.worker.intrinsics)  # adapt if your function needs camera coords


	def _form_drop_cluster(self, now_ts: float):
		# Debounce
		if (now_ts - self._drop_last_set_ts) < self.DROP_REFRACTORY_S:
			return None

		if len(self._drop_recent) < 5:
			return None

		# Take the last 5 only (most recent last)
		last5 = list(self._drop_recent)[-4:]
		t0 = last5[0][0]
		t4 = last5[-1][0]
		if (t4 - t0) > self.DROP_TIME_SPAN_S:
			return None

		# Pairwise distance check within radius
		R2 = self.DROP_RADIUS_MM * self.DROP_RADIUS_MM
		for i in range(4):
			xi, yi = last5[i][1], last5[i][2]
			for j in range(i+1, 4):
				dx = xi - last5[j][1]
				dy = yi - last5[j][2]
				if (dx*dx + dy*dy) > R2:
					return None

		# All 5 are tight and recent → accept centroid
		cx = sum(p[1] for p in last5) / 4.0
		cy = sum(p[2] for p in last5) / 4.0

		# Maintain ≤ 4 centroids; on 5th, replace nearest
		if len(self._drop_centroids) < self.DROP_MAX_CLUSTERS:
			self._drop_centroids.append((cx, cy))
		else:
			# replace nearest existing centroid
			best_i, best_d2 = 0, float('inf')
			for i, (ux, uy) in enumerate(self._drop_centroids):
				dd = (cx-ux)*(cx-ux) + (cy-uy)*(cy-uy)
				if dd < best_d2:
					best_d2, best_i = dd, i
			self._drop_centroids[best_i] = (cx, cy)

		self._drop_last_set_ts = now_ts
		return (cx, cy)

	def _set_worker(self, worker):
		self.worker = worker
		if hasattr(worker, "bgr_for_cali"):
			worker.bgr_for_cali.connect(self.on_depth_frame)

	def set_flip_swap_xy(self, on: bool):  
		self.flip_swap_xy = bool(on)
		self.worker.update_sim_ui(self.flip_swap_xy, self.flip_invert_x, self.flip_invert_y)

	def set_flip_invert_x(self, on: bool): 
		self.flip_invert_x = bool(on)
		self.worker.update_sim_ui(self.flip_swap_xy, self.flip_invert_x, self.flip_invert_y)

	def set_flip_invert_y(self, on: bool): 
		self.flip_invert_y = bool(on)
		self.worker.update_sim_ui(self.flip_swap_xy, self.flip_invert_x, self.flip_invert_y)

	def resizeEvent(self, ev: QtGui.QResizeEvent):
		super().resizeEvent(ev)
		# Recompute once per resize
		if hasattr(self, "camLabel"):
			# Cache the *content* size available to the label (layout margins already handled by layouts)
			self._cam_target_size = self.camLabel.size()
	
	@QtCore.pyqtSlot(object)
	def on_depth_frame(self, depth_u16):
		self._drop_test_tick(depth_u16)

		cloud = self.worker._last_cloud
		po = self.worker.plane
		ro = self.worker.roi_dict
		xyz = self.worker.get_point_cloud_snapshot()
		
		d_img = _roi_colouring(depth_u16, None, None, None, "JET", None, self.worker.depth_scale, None, None, None)
		d_bgr = _apply_overlays(d_img, self.worker.intrinsics, po, True, False, ro)

		if depth_u16 is not None:

			if d_bgr is not None:
				cv2.putText(d_bgr, f"DROPS: {len(self._drop_centroids)}",
							(8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1, cv2.LINE_AA)
				for idx, c in enumerate(self._drop_centroids[:4]):
					x_mm, y_mm = c
					cv2.putText(d_bgr, f"#{idx+1} x:{x_mm:.1f} y:{y_mm:.1f}",
								(8, 18 + 14*(idx+1)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 1, cv2.LINE_AA)

				if len(self.drop_px) > 0:
					for (x, y) in self.drop_px:
						cv2.circle(d_bgr, (int(x), int(y)), 5, (0,0,255), 2)

			self.camLabel.setImage(bgr_np_to_qimage(d_bgr))
