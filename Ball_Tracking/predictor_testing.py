"""
Predictor Testing Tab for Review Wizard
Full tab with plots on left, controls embedded in right panel via context stack.
ENHANCED: Parameter sweep testing, ensemble averaging, PolyFit predictor support,
separate run/clear for each test type, color gradients for sweeps, 1m distance cap.
"""

import os, json
import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
from datetime import datetime
from collections import defaultdict
from Ball_Tracking.ekf import KalmanFilter3D, EKF3DDrag, BallisticLSQ, SimpleBallisticPolyfit
from Ball_Tracking.graphics_objects import _mask_radius_from_plane_center, CollapsibleCard
from Ball_Tracking.plane_wizard import _depth_to_points_decimate
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from collections import defaultdict

# Maximum distance to display (1 meter)
MAX_DISPLAY_DISTANCE = 1.0

config_path = os.path.join(os.path.dirname(__file__), "predictor_hyperparameters.json")
with open(config_path, "r", encoding="utf-8") as f:
	PREDICTOR_CONFIGS = json.load(f)

class PredictorTestTab(QtWidgets.QWidget):
	"""Tab for testing and comparing trajectory predictors."""
	
	def __init__(self, parent_wizard, parent=None):
		super().__init__(parent)
		self.wizard = parent_wizard
		
		# Test state
		self.is_running = False
		self.true_intercept = None  # User-set true interception point [u, v] in plane coordinates
		self.test_results = defaultdict(list)  # predictor_name -> [(iteration, point, distance)]
		self.predictors = {}  # predictor_name -> predictor_instance
		
		# Parameter sweep state
		self.param_sweep_results = {}  # {predictor_id: {param_value: [results]}}
		self.current_param_sweep = None  # {'predictor': id, 'param': name, 'values': [...]}
		self.param_sweep_plot_items = []  # Store plot items for param sweep
		# Parameter optimisation state
		self.optimisation_results = {}  # Store optimisation run data
		self.optimisation_best_params = {}  # Best parameters found
		self.optimisation_log = []  # Log of optimisation steps
		
		# Parameter optimisation state
		self.optimisation_results = {}  # Store optimisation run data
		self.optimisation_best_params = {}  # Best parameters found
		self.optimisation_log = []  # Log of optimisation steps
		
		# Ensemble state
		self.ensemble_predictors = set()  # Set of predictor IDs to ensemble
		self.ensemble_results = []  # List of results for ensemble average

		self.optimisation_score_history = defaultdict(lambda: defaultdict(list))
		self.predictor_score_distribution = defaultdict(list)
		
		# UI setup
		self._init_ui()
		
	def _init_ui(self):
		"""Initialise the UI layout - large square plot on left, thin vertical plot on right."""
		main_layout = QtWidgets.QHBoxLayout(self)
		main_layout.setContentsMargins(0, 0, 0, 0)
		main_layout.setSpacing(5)
		
		# LEFT: UV Plane heatmap (top-down view in plane coordinates) - LARGE SQUARE
		heatmap_group = QtWidgets.QGroupBox("UV Plane - Interception Points (Top-Down)")
		heatmap_layout = QtWidgets.QVBoxLayout(heatmap_group)
		
		self.plane_plot = pg.PlotWidget()
		self.plane_plot.setAspectLocked(True)
		self.plane_plot.setLabel('bottom', 'U (m)')
		self.plane_plot.setLabel('left', 'V (m)')
		self.plane_plot.setTitle('Double-click to set true interception point')
		self.plane_plot.showGrid(x=True, y=True, alpha=0.3)

		self.sp_uv = pg.ScatterPlotItem(size=3, pxMode=True)
		self.plane_plot.addItem(self.sp_uv)
		
		# Enable mouse interaction
		self.plane_plot.scene().sigMouseClicked.connect(self._on_plane_clicked)
		
		# Add crosshair for true intercept
		self.true_intercept_marker = pg.ScatterPlotItem(
			size=15, pen=pg.mkPen('w', width=2), 
			symbol='x', brush=None
		)
		self.plane_plot.addItem(self.true_intercept_marker)
		
		# Scatter plots for each predictor (including parameter sweep variations)
		self.predictor_scatters = {}
		self.predictor_lines = {}

		self.recorded_scatter = {}
		self.recorded_line = {}
		
		# Ensemble average scatter/line (white)
		self.ensemble_scatter = pg.ScatterPlotItem(
			size=10,
			pen=pg.mkPen((255, 255, 255), width=2),
			brush=pg.mkBrush(255, 255, 255, 200)
		)
		self.plane_plot.addItem(self.ensemble_scatter)
		
		self.ensemble_line = pg.PlotDataItem(
			pen=pg.mkPen((255, 255, 255), width=3, style=QtCore.Qt.SolidLine)
		)
		self.plane_plot.addItem(self.ensemble_line)
		
		# Setup plot items for each predictor
		for pred_id, config in PREDICTOR_CONFIGS.items():
			r, g, b = config['color']
			color = (r, g, b, 180)
			
			# Scatter plot for points
			scatter = pg.ScatterPlotItem(
				size=8,
				pen=pg.mkPen(color, width=1),
				brush=pg.mkBrush(color)
			)
			self.plane_plot.addItem(scatter)
			self.predictor_scatters[pred_id] = scatter
			
			# Line connecting points
			line = pg.PlotDataItem(
				pen=pg.mkPen(color, width=2, style=QtCore.Qt.DashLine)
			)
			self.plane_plot.addItem(line)
			self.predictor_lines[pred_id] = line
		
		# Legend for parameter sweep (will be added dynamically)
		self.param_legend_text = pg.TextItem(anchor=(0, 1))
		self.plane_plot.addItem(self.param_legend_text)
		self.param_legend_text.setVisible(False)
		
		heatmap_layout.addWidget(self.plane_plot)
		main_layout.addWidget(heatmap_group, stretch=3)
		
		# RIGHT: Distance plot - THIN VERTICAL with iterations starting at 0 on top left
		distance_group = QtWidgets.QGroupBox("Distance from True Intercept")
		distance_layout = QtWidgets.QVBoxLayout(distance_group)
		
		self.distance_plot = pg.PlotWidget()
		self.distance_plot.setLabel('left', 'Iteration')
		self.distance_plot.setLabel('bottom', 'Distance (m)')
		self.distance_plot.showGrid(x=True, y=True, alpha=0.3)
		self.distance_plot.invertY()  # Invert Y-axis so iteration 0 is at top
		
		# Set x-axis range to cap at 1m
		self.distance_plot.setXRange(0, MAX_DISPLAY_DISTANCE)
		
		# Line plots for each predictor
		self.distance_curves = {}
		
		# Ensemble distance curve (white)
		self.ensemble_distance_curve = self.distance_plot.plot(
			pen=pg.mkPen((255, 255, 255), width=3),
			name='Ensemble Average'
		)
		
		for pred_id, config in PREDICTOR_CONFIGS.items():
			r, g, b = config['color']
			color = (r, g, b)
			
			curve = self.distance_plot.plot(
				pen=pg.mkPen(color, width=2),
				name=config['name']
			)
			self.distance_curves[pred_id] = curve
		
		# Recorded intercept visualization (yellow/lime)
		self.recorded_line = pg.PlotDataItem(pen=pg.mkPen((255,255,100, 200), width=2.5, style=QtCore.Qt.DashLine))
		self.plane_plot.addItem(self.recorded_line)
		self.recorded_scatter = pg.ScatterPlotItem(size=8,pen=pg.mkPen((255,255,100, 200), width=1),brush=pg.mkBrush((255,255,100, 200)))
		self.plane_plot.addItem(self.recorded_scatter)
		self.recorded_curve = self.distance_plot.plot(pen=pg.mkPen((255,255,100, 200), width=2),name='Recorded Intercepts')
		self.recorded_scatter.setVisible(False)
		self.recorded_line.setVisible(False)
		self.recorded_curve.setVisible(False)

		distance_layout.addWidget(self.distance_plot)
		main_layout.addWidget(distance_group, stretch=1)
		
		# Draw plane boundary and projected points
		self._update_visualizations()
	
	def _update_visualizations(self):
		"""Update plane boundary and projected points."""
		# Draw plane boundary
		self._draw_plane_boundary()
		# Draw table points first
		self._draw_current_table()

		# Draw current ball on top if enabled
		if self.wizard and self.wizard.data:
			if hasattr(self, 'controls_panel') and hasattr(self.controls_panel, 'chk_show_ball'):
				if self.controls_panel.chk_show_ball.isChecked():
					self._draw_current_ball()
				else:
					self._clear_ball_visualization()
			if hasattr(self, 'controls_panel') and hasattr(self.controls_panel, 'chk_show_recorded'):
				if self.controls_panel.chk_show_recorded.isChecked():
					print('2')
					self._draw_recorded_intercept()
	
	def _world_to_uv(self, p_world):
		"""Convert world coordinates to UV (plane-local) coordinates."""
		if not self.wizard or not self.wizard.data or not self.wizard.data.table_plane:
			return None
		
		plane = self.wizard.data.table_plane
		p0 = np.array(plane.p0)
		
		# Get rotation matrix (rows are u, n, v)
		if hasattr(plane, 'R_w'):
			R = plane.R_w  # Already have it
		else:
			u = np.array(plane.u)
			n = np.array(plane.n)
			v = np.array(plane.v)
			R = np.stack([u, n, v], axis=0)  # Rows are [u, n, v]
		
		# Transform to local coordinates
		p_local = (p_world - p0) @ R
		
		# Return [u, v] (ignore n which is height above plane)
		return np.array([p_local[0], p_local[2]])
	
	def _uv_to_world(self, u, v):
		"""Convert UV (plane-local) coordinates to world coordinates."""
		if not self.wizard or not self.wizard.data or not self.wizard.data.table_plane:
			return None
		
		plane = self.wizard.data.table_plane
		p0 = np.array(plane.p0)
		
		# Get rotation matrix
		if hasattr(plane, 'R_w'):
			R = plane.R_w
		else:
			u_vec = np.array(plane.u)
			n_vec = np.array(plane.n)
			v_vec = np.array(plane.v)
			R = np.stack([u_vec, n_vec, v_vec], axis=0)
		
		# Create point in local coordinates [u, 0, v]
		p_local = np.array([u, 0, v])
		
		# Transform to world coordinates
		p_world = R.T @ p_local + p0
		
		return p_world
	
	def _draw_plane_boundary(self):
		"""Draw the table plane boundary on UV plot (centered at 0,0)."""
		if not self.wizard or not self.wizard.data or not self.wizard.data.table_plane:
			return
		
		plane = self.wizard.data.table_plane
		
		# Get plane dimensions
		if hasattr(plane, 'width_m') and hasattr(plane, 'length_m'):
			w = plane.width_m
			l = plane.length_m
			
			# Create rectangle in UV coordinates (centered at 0,0)
			u_coords = np.array([-w/2, w/2, w/2, -w/2, -w/2])
			v_coords = np.array([-l/2, -l/2, l/2, l/2, -l/2])
			
			# Update or create plane boundary
			if not hasattr(self, 'plane_boundary'):
				self.plane_boundary = self.plane_plot.plot(
					pen=pg.mkPen('w', width=2, style=QtCore.Qt.DashLine)
				)
			
			self.plane_boundary.setData(u_coords, v_coords)
	
	def _draw_recorded_intercept(self):
		"""Draw recorded intercept positions up to current timestamp."""
		if not self.wizard or not self.wizard.data:
			return
		
		# Get current timestamp
		idx = self.wizard.cur_idx
		current_time = self.wizard.data.meta[idx].get('ts')
		
		# Get all recorded intercepts up to current time
		intercepts = self._get_recorded_intercept_data()
		
		# Filter to only show intercepts up to current timestamp
		filtered_intercepts = [(t, p) for t, p in intercepts if t <= current_time]
		
		if not filtered_intercepts:
			# Clear the plots if no data
			self.recorded_scatter.setData([], [])
			self.recorded_line.setData([], [])
			self.recorded_curve.setData([], [])
			return
		
		# Convert world coordinates to UV coordinates
		points_uv = []
		timestamps = []
		for t, p_world in filtered_intercepts:
			p_uv = self._world_to_uv(p_world)
			if p_uv is not None:
				points_uv.append(p_uv)
				timestamps.append(t)
		
		if not points_uv:
			return
		
		points_uv = np.array(points_uv)
		u_coords = points_uv[:, 0]
		v_coords = points_uv[:, 1]
		
		# Calculate distances from true intercept if set, otherwise from origin
		if self.true_intercept is not None:
			distances = np.sqrt((u_coords - self.true_intercept[0])**2 + 
			                    (v_coords - self.true_intercept[1])**2)
		else:
			# If no true intercept set, show distance from origin
			distances = np.sqrt(u_coords**2 + v_coords**2)
		
		iterations = np.arange(len(distances))
		
		# Update UV plane scatter and line
		self.recorded_scatter.setData(u_coords, v_coords)
		self.recorded_line.setData(u_coords, v_coords)
		
		# Update error curve (distance vs iteration)
		self.recorded_curve.setData(distances, iterations)

	
	def _draw_current_ball(self):
		"""Draw current ball position and point cloud on UV plot."""
		if not self.wizard or not self.wizard.data:
			return
		
		# Get current frame index
		idx = self.wizard.cur_idx
		
		# Get ball state
		p_world, r_m, is_meas = self.wizard._ball_state_world(idx, global_r=False)
		
		if p_world is None:
			self._clear_ball_visualization()
			return
		
		# Convert to UV coordinates
		p_uv = self._world_to_uv(p_world)
		
		if p_uv is None:
			return
		
		# Draw ball marker (small and semi-transparent so it doesn't obscure table)
		if not hasattr(self, 'current_ball_marker'):
			self.current_ball_marker = pg.ScatterPlotItem(
				size=10,
				pen=pg.mkPen('y', width=2),
				brush=pg.mkBrush(255, 255, 0, 120),  # More transparent
				symbol='o'
			)
			# Add to plane plot - it will be on top due to order
			self.plane_plot.addItem(self.current_ball_marker)
		
		self.current_ball_marker.setData([p_uv[0]], [p_uv[1]])
	
	def _draw_current_table(self):
		idx = self.wizard.cur_idx
		depth_u16 = self.wizard.data.depth_frames[idx]
		intr  = self.wizard.data.intrinsics
		scale = float(self.wizard.data.depth_scale or 0.001)
		P = _depth_to_points_decimate(depth_u16, intr, scale, 3)

		pl = self.wizard.data.table_plane
		m8 = _mask_radius_from_plane_center(pl.p0, P, 2)
		P_w = P[m8]
		brushes = None

		print('3')

		if pl is not None and P_w is not None and P_w.size:
			D = P_w - pl.p0[None, :]
			UVN = D @ pl.R_w
			U, N, V = UVN[:, 0], UVN[:, 1], UVN[:, 2]

			rgba = np.ones((UVN.shape[0], 4), float)  # [0..1]

			z = P_w[:, 1].astype(np.float32)
			z0, z1 = np.percentile(z, [2.0, 98.0])
			z = np.clip((z - z0) / max(1e-6, (z1 - z0)), 0.0, 1.0)
			rgba[:, 0] = z
			rgba[:, 1] = 1.0 - np.abs(z - 0.5) * 2.0
			rgba[:, 2] = 1.0 - z
			rgba[:, 3] = 0.3 + 0.5*z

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

			self.sp_uv.setData(U, V, brush=brushes, pen=None, size=3)
			print('Drew points')
		else:
			print('didnt')
			for it in (self.sp_uv):
				it.setData([], [])
	
	def _on_plane_clicked(self, event):
		"""Handle mouse clicks on plane plot to set true intercept."""
		if event.double():
			pos = event.scenePos()
			mouse_point = self.plane_plot.plotItem.vb.mapSceneToView(pos)
			
			u = mouse_point.x()
			v = mouse_point.y()
			
			self.true_intercept = np.array([u, v])
			
			# Update marker
			self.true_intercept_marker.setData([u], [v])
			
			# Update display in controls
			if hasattr(self, 'controls_panel'):
				self.controls_panel.intercept_display.setText(
					f"U: {u:.4f} m\nV: {v:.4f} m"
				)
			
			print(f"True intercept set to: U={u:.4f}, V={v:.4f}")
	
	def _on_predictor_toggled(self, pred_id, state):
		"""Handle predictor enable/disable."""
		PREDICTOR_CONFIGS[pred_id]['enabled'] = (state == QtCore.Qt.Checked)
		print(f"Predictor {pred_id} enabled: {PREDICTOR_CONFIGS[pred_id]['enabled']}")
	
	def _on_viz_toggled(self, pred_id, state):
		"""Handle predictor visualization toggle."""
		visible = (state == QtCore.Qt.Checked)
		self.predictor_scatters[pred_id].setVisible(visible)
		self.predictor_lines[pred_id].setVisible(visible)
		self.distance_curves[pred_id].setVisible(visible)
		print(f"Predictor {pred_id} visualization: {visible}")
	
	def _create_predictor(self, pred_id, param_overrides=None):
		"""Create predictor instance with given parameters."""
		plane = self.wizard.data.table_plane
		n = np.array(plane.n, float)
		n /= (np.linalg.norm(n) + 1e-12)
		g = -9.81 * n
		
		# Get default params
		params = self._get_default_param_values(pred_id)

		# 2) Apply any overrides (names must match JSON param keys)
		if param_overrides:
			params.update(param_overrides)

		# 3) Build R_xyz tuple if present
		if any(k.startswith("R_xyz_") for k in params):
			R_xyz = (
				params.get("R_xyz_0", 5e-4),
				params.get("R_xyz_1", 5e-4),
				params.get("R_xyz_2", 1e-3),
			)
		else:
			print("ERROR")
		
		if pred_id == 'LSQ':
			return BallisticLSQ(
				g=g,
				gate_alpha=params['gate_alpha'],
				halflife_t=params['halflife_t'],
				R_xyz=R_xyz
			)
		elif pred_id == 'KF':
			return KalmanFilter3D(
				g=g,
				gamma=params['gamma'],
				Q_pos=params['Q_pos'],
				Q_vel=params['Q_vel'],
				R_xyz=R_xyz
			)
		elif pred_id == 'EKF':
			return EKF3DDrag(
				g=g,
				beta_drag=params['beta_drag'],
				Q_pos=params['Q_pos'],
				Q_vel=params['Q_vel'],
				R_xyz=R_xyz
			)
		elif pred_id == 'PolyFit':
			return SimpleBallisticPolyfit(
				g=g,
				R_xyz=R_xyz
			)
		else:
			raise ValueError(f"Unknown predictor: {pred_id}")
	
	def _run_comparative_test(self):
		if self.true_intercept is None:
			QtWidgets.QMessageBox.warning(self, "No true intercept", "Please set the true intercept (double-click on the UV plot) before running this test.")
			return
		
		"""Run comparative test with all selected predictors."""
		self.is_running = True
		self._clear_comparative_results()
		
		# Create predictors for each enabled configuration
		for pred_id, config in PREDICTOR_CONFIGS.items():
			if config['enabled']:
				self.predictors[pred_id] = self._create_predictor(pred_id)
		
		if len(self.predictors) == 0:
			QtWidgets.QMessageBox.warning(
				self, "No Predictors Selected",
				"Please enable at least one predictor for comparative testing."
			)
			self.is_running = False
			return
		
		# Get detection data
		detections = self._get_detection_data()
		
		if len(detections) < 3:
			QtWidgets.QMessageBox.warning(
				self, "Insufficient Data",
				f"Need at least 3 detections, found {len(detections)}."
			)
			self.is_running = False
			return
		
		# Initialise predictors
		init_mode_checked = hasattr(self, 'controls_panel') and \
							self.controls_panel.chk_init_mode.isChecked()
		
		self._initialise_predictors(detections, init_mode_checked)
		
		# Run prediction loop
		self._run_prediction_loop(detections)
		
		# Update visualizations
		self._update_plots()
		self._update_summary()
		
		self.is_running = False
		print("Comparative test complete")
	
	def _run_parameter_sweep(self):
		"""Run parameter sweep test."""
		if not hasattr(self, 'controls_panel'):
			return

		if self.true_intercept is None:
			QtWidgets.QMessageBox.warning(self, "No true intercept", "Please set the true intercept (double-click on the UV plot) before running this test.")
			return
		
		panel = self.controls_panel.param_test_panel
		
		# Get selected predictor and parameter
		pred_id = panel.predictor_combo.currentText()
		if pred_id == "Select Predictor":
			QtWidgets.QMessageBox.warning(
				self, "No Predictor Selected",
				"Please select a predictor for parameter testing."
			)
			return
		
		param_name = panel.param_combo.currentText()
		if param_name == "Select Parameter":
			QtWidgets.QMessageBox.warning(
				self, "No Parameter Selected",
				"Please select a parameter to test."
			)
			return
		
		# Get parameter range
		try:
			min_val = float(panel.min_input.text())
			max_val = float(panel.max_input.text())
			n_steps = int(panel.steps_input.text())
		except ValueError:
			QtWidgets.QMessageBox.warning(
				self, "Invalid Input",
				"Please enter valid numbers for min, max, and steps."
			)
			return
		
		if n_steps < 2:
			QtWidgets.QMessageBox.warning(
				self, "Invalid Steps",
				"Number of steps must be at least 2."
			)
			return
		
		# Generate parameter values
		param_values = np.linspace(min_val, max_val, n_steps)
		
		# Clear previous results
		self._clear_param_sweep_results()
		self.param_sweep_results[pred_id] = {}
		
		# Get detection data
		detections = self._get_detection_data()
		
		if len(detections) < 3:
			QtWidgets.QMessageBox.warning(
				self, "Insufficient Data",
				f"Need at least 3 detections, found {len(detections)}."
			)
			return
		
		# Run test for each parameter value
		panel.progress_bar.setVisible(True)
		panel.progress_bar.setMaximum(n_steps)
		
		for i, param_val in enumerate(param_values):
			# Create parameter override
			param_override = self._create_param_override(pred_id, param_name, param_val)
			
			# Create predictor with override
			predictor = self._create_predictor(pred_id, param_override)
			
			# Initialise predictor
			init_mode_checked = self.controls_panel.chk_init_mode.isChecked()
			if init_mode_checked:
				init_obs = [(detections[j][0], detections[j][1]) for j in range(min(3, len(detections)))]
			else:
				init_obs = [(detections[0][0], detections[0][1])]
			
			predictor.initialise(init_obs)
			
			# Run prediction loop for this parameter value
			results = []
			for j, (t, p_world, is_meas) in enumerate(detections):
				if j == 0:
					continue
				
				# Predict
				dt = t - detections[j-1][0]
				if hasattr(predictor, 'predict'):
					predictor.predict(dt)
				
				# Get intercept prediction
				intercept_world = self._predict_intercept(predictor)
				
				if intercept_world is not None:
					intercept_uv = self._world_to_uv(intercept_world)
					
					if intercept_uv is not None:
						distance = np.linalg.norm(intercept_uv - self.true_intercept)
						results.append({
							'iteration': j,
							'point': intercept_uv.copy(),
							'distance': min(distance, MAX_DISPLAY_DISTANCE)  # Cap at 1m
						})
				
				# Update with measurement
				if is_meas and hasattr(predictor, 'update_xyz'):
					predictor.update_xyz(p_world, t_abs=t)
			
			# Store results for this parameter value
			self.param_sweep_results[pred_id][param_val] = results
			
			# Update progress
			panel.progress_bar.setValue(i + 1)
			QtWidgets.QApplication.processEvents()
		
		panel.progress_bar.setVisible(False)
		
		# Store sweep info for legend
		self.current_param_sweep = {
			'predictor': pred_id,
			'param': param_name,
			'values': param_values
		}
		
		# Update visualizations with parameter sweep results
		self._update_plots_param_sweep(pred_id, param_values, param_name)
		self._update_summary_param_sweep(pred_id, param_values, param_name)
		
		print(f"Parameter sweep complete: {n_steps} values tested")
	
	def _run_ensemble_test(self):
		"""Run ensemble averaging test."""
		if self.true_intercept is None:
			QtWidgets.QMessageBox.warning(self, "No true intercept", "Please set the true intercept (double-click on the UV plot) before running this test.")
			return
		
		if len(self.ensemble_predictors) == 0:
			QtWidgets.QMessageBox.warning(self, "No Predictors Selected",	"Please select at least one predictor for ensemble averaging.")
			return
		
		self.is_running = True
		self._clear_ensemble_results()
		
		# Create predictors for ensemble
		ensemble_preds = {}
		for pred_id in self.ensemble_predictors:
			ensemble_preds[pred_id] = self._create_predictor(pred_id)
		
		# Get detection data
		detections = self._get_detection_data()
		
		if len(detections) < 3:
			QtWidgets.QMessageBox.warning(self, "Insufficient Data",f"Need at least 3 detections, found {len(detections)}.")
			self.is_running = False
			return
		
		# Initialise predictors
		init_mode_checked = hasattr(self, 'controls_panel') and \
							self.controls_panel.chk_init_mode.isChecked()
		
		if init_mode_checked:
			init_obs = [(detections[j][0], detections[j][1]) for j in range(min(3, len(detections)))]
		else:
			init_obs = [(detections[0][0], detections[0][1])]
		
		for pred in ensemble_preds.values():
			pred.initialise(init_obs)
		
		# Run prediction loop with ensemble averaging
		panel = self.controls_panel.ensemble_panel
		panel.progress_bar.setVisible(True)
		panel.progress_bar.setMaximum(len(detections))
		
		for i, (t, p_world, is_meas) in enumerate(detections):
			if i == 0:
				panel.progress_bar.setValue(i + 1)
				continue
			
			# Compute dt from previous detection
			dt = t - detections[i-1][0]
			
			# Collect predictions from all ensemble members
			intercepts_uv = []
			for pred_id, predictor in ensemble_preds.items():
				if hasattr(predictor, 'predict'):
					predictor.predict(dt)
				
				# Get intercept prediction
				intercept_world = self._predict_intercept(predictor)
				
				if intercept_world is not None:
					intercept_uv = self._world_to_uv(intercept_world)
					if intercept_uv is not None:
						intercepts_uv.append(intercept_uv)
			
			# Compute ensemble average
			if len(intercepts_uv) > 0:
				avg_intercept = np.mean(intercepts_uv, axis=0)
				distance = np.linalg.norm(avg_intercept - self.true_intercept)
				self.ensemble_results.append({
					'iteration': i,
					'point': avg_intercept.copy(),
					'distance': min(distance, MAX_DISPLAY_DISTANCE)  # Cap at 1m
				})
			
			# Update with measurement
			if is_meas:
				for predictor in ensemble_preds.values():
					if hasattr(predictor, 'update_xyz'):
						predictor.update_xyz(p_world, t_abs=t)
			
			# Update progress
			panel.progress_bar.setValue(i + 1)
			QtWidgets.QApplication.processEvents()
		
		panel.progress_bar.setVisible(False)
		
		# Update visualizations
		self._update_plots()
		self._update_ensemble_summary()
		
		self.is_running = False
		print(f"Ensemble test complete with {len(self.ensemble_predictors)} predictors")
	
	# def _create_param_override(self, pred_id, param_name, param_value):
	# 	"""Create parameter override dictionary."""
	# 	params = PREDICTOR_CONFIGS.copy()[pred_id]
		
	# 	# Handle R_xyz components
	# 	if param_name.startswith('R_xyz_'):
	# 		idx = int(param_name.split('_')[-1])
	# 		R_xyz = list(params['R_xyz'])
	# 		R_xyz[idx] = param_value
	# 		params['R_xyz'] = tuple(R_xyz)
	# 	else:
	# 		params[param_name] = param_value
		
	# 	return params
	def _create_param_override(self, pred_id, param_name, param_value):
		"""
		Create a parameter override dict keyed by JSON param names.

		Example: ("KF", "Q_pos", 1e-3) -> {"Q_pos": 1e-3}
				("KF", "R_xyz_0", 1e-2) -> {"R_xyz_0": 1e-2}
		"""
		return {param_name: param_value}

	def _get_default_param_values(self, pred_id: str) -> dict:
		"""Return a flat dict of {param_name: default_value} from the JSON config."""
		spec = PREDICTOR_CONFIGS.get(pred_id, {}).get("params", {})
		return {name: cfg["default"] for name, cfg in spec.items()}
	
	def _initialise_predictors(self, detections, init_mode_checked):
		"""Initialise all active predictors."""
		if init_mode_checked:
			# Initialise from first 3 detections
			init_obs = [(detections[i][0], detections[i][1]) for i in range(min(3, len(detections)))]
		else:
			# Initialise from first detection only
			init_obs = [(detections[0][0], detections[0][1])]
		
		for pred in self.predictors.values():
			pred.initialise(init_obs)
	
	def _run_prediction_loop(self, detections):
		"""Run the main prediction loop."""
		if not hasattr(self, 'controls_panel'):
			return
		
		panel = self.controls_panel
		panel.progress_bar.setVisible(True)
		panel.progress_bar.setMaximum(len(detections))
		
		for i, (t, p_world, is_meas) in enumerate(detections):
			if i == 0:
				panel.progress_bar.setValue(i + 1)
				continue
			
			# Compute dt from previous detection
			dt = t - detections[i-1][0]
			
			# Predict with each predictor
			for pred_id, predictor in self.predictors.items():
				if hasattr(predictor, 'predict'):
					predictor.predict(dt)
				
				# Get intercept prediction
				intercept_world = self._predict_intercept(predictor)
				
				if intercept_world is not None:
					intercept_uv = self._world_to_uv(intercept_world)
					
					if intercept_uv is not None:
						distance = np.linalg.norm(intercept_uv - self.true_intercept)
						self.test_results[pred_id].append({
							'iteration': i,
							'point': intercept_uv.copy(),
							'distance': min(distance, MAX_DISPLAY_DISTANCE)  # Cap at 1m
						})
			
			# Update with measurement
			if is_meas:
				for predictor in self.predictors.values():
					if hasattr(predictor, 'update_xyz'):
						predictor.update_xyz(p_world, t_abs=t)
			
			# Update progress
			panel.progress_bar.setValue(i + 1)
			QtWidgets.QApplication.processEvents()
		
		panel.progress_bar.setVisible(False)
	
	def _predict_intercept(self, predictor):
		"""Get intercept prediction from a predictor instance (world coords)."""
		if not self.wizard or not self.wizard.data or not self.wizard.data.table_plane:
			return None

		plane = self.wizard.data.table_plane
		n = np.array(plane.n, float)
		n /= (np.linalg.norm(n) + 1e-12)
		d = -np.dot(n, plane.p0)  # plane: n·x + d = 0

		try:
			if hasattr(predictor, "predict_intercept_with_plane"):
				# Same signature / behaviour as the old tester
				result = predictor.predict_intercept_with_plane(n, d, t_max=2.0, step=0.01)
				if result is not None:
					t_hit, p_hit = result
					if p_hit is not None:
						return np.asarray(p_hit[:3], float)

		except Exception as e:
			print(f"[PredictorTestTab] Intercept prediction failed: {e}")

		return None

	
	def _get_detection_data(self):
		"""Extract detection data from session."""
		detections = []
		
		for i, meta in enumerate(self.wizard.data.meta):
			if 'meas_xyz' in meta and meta['meas_xyz'] is not None:
				t = meta.get('ts')
				p_world = np.array(meta['meas_xyz'])
				detections.append((t, p_world, True))
		
		return detections
	
	def _get_recorded_intercept_data(self):
		"""Extract detection data from session."""
		intercepts = []
		
		for i, meta in enumerate(self.wizard.data.meta):
			if 'intercept_xyz' in meta and meta['intercept_xyz'] is not None:
				t = meta.get('ts')
				p_world = np.array(meta['intercept_xyz'])
				intercepts.append((t, p_world))
		return intercepts
	
	def _clear_comparative_results(self):
		"""Clear comparative test results only."""
		self.test_results.clear()
		
		# Clear comparative plots
		for scatter in self.predictor_scatters.values():
			scatter.clear()
		for line in self.predictor_lines.values():
			line.setData([], [])
		for curve in self.distance_curves.values():
			curve.setData([], [])
		
		print("Comparative results cleared")
	
	def _clear_param_sweep_results(self):
		"""Clear parameter sweep results only."""
		self.param_sweep_results.clear()
		self.current_param_sweep = None
		
		# Remove param sweep plot items
		for item in self.param_sweep_plot_items:
			try:
				self.plane_plot.removeItem(item)
			except:
				pass
			try:
				self.distance_plot.removeItem(item)
			except:
				pass
		self.param_sweep_plot_items.clear()
		
		# Hide legend
		self.param_legend_text.setVisible(False)
		
		print("Parameter sweep results cleared")
	
	def _clear_ensemble_results(self):
		"""Clear ensemble results only."""
		self.ensemble_results.clear()
		
		# Clear ensemble plots
		self.ensemble_scatter.clear()
		self.ensemble_line.setData([], [])
		self.ensemble_distance_curve.setData([], [])
		
		print("Ensemble results cleared")
	
	def _clear_all_results(self):
		"""Clear all test results."""
		self._clear_comparative_results()
		self._clear_param_sweep_results()
		self._clear_ensemble_results()
		self._clear_optimisation_results()
		
		# if hasattr(self, 'controls_panel'):
		# 	self.controls_panel.summary_text.setPlainText("No results yet.")
		
		print("All results cleared")
	
	def _update_plots(self):
		"""Update all plot visualizations."""
		for pred_id, results in self.test_results.items():
			if not results:
				continue
			
			# Filter out None values
			filtered_results = [r for r in results if r['point'] is not None]
			if not filtered_results:
				continue
			
			points_uv = np.array([r['point'] for r in filtered_results])
			iterations = np.array([r['iteration'] for r in filtered_results])
			distances = np.array([r['distance'] for r in filtered_results])
			
			# Update UV plane scatter
			u_coords = points_uv[:, 0]
			v_coords = points_uv[:, 1]
			
			# Create fading alpha values
			alphas = np.linspace(0.3, 1.0, len(points_uv))
			
			self.predictor_scatters[pred_id].setData(
				u_coords, v_coords,
				brush=[pg.mkBrush(*PREDICTOR_CONFIGS[pred_id]['color'], int(a * 255)) 
					for a in alphas]
			)
			
			# Update line
			self.predictor_lines[pred_id].setData(u_coords, v_coords)
			
			# Update distance plot (swap x and y for vertical orientation)
			self.distance_curves[pred_id].setData(distances, iterations)
		
		# Update ensemble plots
		if len(self.ensemble_results) > 0:
			points_uv = np.array([r['point'] for r in self.ensemble_results])
			iterations = np.array([r['iteration'] for r in self.ensemble_results])
			distances = np.array([r['distance'] for r in self.ensemble_results])
			
			u_coords = points_uv[:, 0]
			v_coords = points_uv[:, 1]
			
			alphas = np.linspace(0.3, 1.0, len(points_uv))
			self.ensemble_scatter.setData(
				u_coords, v_coords,
				brush=[pg.mkBrush(255, 255, 255, int(a * 255)) for a in alphas]
			)
			
			self.ensemble_line.setData(u_coords, v_coords)
			self.ensemble_distance_curve.setData(distances, iterations)
	
	def _update_plots_param_sweep(self, pred_id, param_values, param_name):
		"""Update plots for parameter sweep results with color gradient."""
		base_color = PREDICTOR_CONFIGS[pred_id]['color']
		n_values = len(param_values)
		
		# Create color gradient using matplotlib
		cmap = plt.get_cmap('viridis')
		norm = mcolors.Normalize(vmin=param_values[0], vmax=param_values[-1])
		
		for i, param_val in enumerate(param_values):
			results = self.param_sweep_results[pred_id].get(param_val, [])
			if not results:
				continue
			
			# Get color from gradient
			rgba = cmap(norm(param_val))
			color = (int(rgba[0]*255), int(rgba[1]*255), int(rgba[2]*255))
			
			points_uv = np.array([r['point'] for r in results])
			iterations = np.array([r['iteration'] for r in results])
			distances = np.array([r['distance'] for r in results])
			
			u_coords = points_uv[:, 0]
			v_coords = points_uv[:, 1]
			
			# Create scatter for this parameter value
			scatter = pg.ScatterPlotItem(
				size=6,
				pen=pg.mkPen(color, width=1),
				brush=pg.mkBrush(*color, 150)
			)
			scatter.setData(u_coords, v_coords)
			self.plane_plot.addItem(scatter)
			self.param_sweep_plot_items.append(scatter)
			
			# Create line for this parameter value
			line = pg.PlotDataItem(
				pen=pg.mkPen(color, width=1, style=QtCore.Qt.DotLine)
			)
			line.setData(u_coords, v_coords)
			self.plane_plot.addItem(line)
			self.param_sweep_plot_items.append(line)
			
			# Distance curve
			curve = self.distance_plot.plot(
				pen=pg.mkPen(color, width=1, style=QtCore.Qt.DotLine)
			)
			curve.setData(distances, iterations)
			self.param_sweep_plot_items.append(curve)
		
		# Create legend
		legend_html = f'<div style="background-color: rgba(0, 0, 0, 150); padding: 8px; border-radius: 4px;">'
		legend_html += f'<b>{param_name}</b><br>'
		legend_html += f'<span style="color: {self._rgb_to_hex(cmap(0.0))}">■</span> {param_values[0]:.4g}<br>'
		legend_html += f'<span style="color: {self._rgb_to_hex(cmap(0.5))}">■</span> {param_values[len(param_values)//2]:.4g}<br>'
		legend_html += f'<span style="color: {self._rgb_to_hex(cmap(1.0))}">■</span> {param_values[-1]:.4g}'
		legend_html += '</div>'
		
		self.param_legend_text.setHtml(legend_html)
		
		# Position legend in top-left corner
		plane_rect = self.plane_plot.viewRect()
		if plane_rect is not None:
			self.param_legend_text.setPos(plane_rect.left() + 0.05, plane_rect.top() - 0.05)
		
		self.param_legend_text.setVisible(True)
	
	def _rgb_to_hex(self, rgba):
		"""Convert matplotlib rgba to hex color string."""
		return f"#{int(rgba[0]*255):02x}{int(rgba[1]*255):02x}{int(rgba[2]*255):02x}"
	
	def _update_summary(self):
		"""Update the results summary text."""
		if not hasattr(self, 'controls_panel'):
			return
		
		if not self.test_results:
			# self.controls_panel.summary_text.setPlainText("No results yet.")
			return
		
		summary = "=== Comparative Test Results ===\n\n"
		
		for pred_id in sorted(self.test_results.keys()):
			results = self.test_results[pred_id]
			if not results:
				continue
			
			distances = [r['distance'] for r in results]
			
			final_dist = distances[-1]
			mean_dist = np.mean(distances)
			min_dist = np.min(distances)
			min_iteration = distances.index(min_dist)
			
			summary += f"{PREDICTOR_CONFIGS[pred_id]['name']}:\n"
			summary += f"  Final: {final_dist:.4f} m\n"
			summary += f"  Mean:  {mean_dist:.4f} m\n"
			summary += f"  Best:  {min_dist:.4f} m (iter {min_iteration})\n"
			summary += f"  Total: {len(results)}\n\n"
		
		# self.controls_panel.summary_text.setPlainText(summary)
		print(summary)
	
	def _update_ensemble_summary(self):
		"""Update summary for ensemble results."""
		if not hasattr(self, 'controls_panel'):
			return
		
		if len(self.ensemble_results) == 0:
			# self.controls_panel.summary_text.setPlainText("No ensemble results yet.")
			return
		
		summary = f"=== Ensemble Average ({len(self.ensemble_predictors)} predictors) ===\n\n"
		
		distances = [r['distance'] for r in self.ensemble_results]
		final_dist = distances[-1]
		mean_dist = np.mean(distances)
		min_dist = np.min(distances)
		min_iteration = distances.index(min_dist)
		
		summary += "Ensemble Performance:\n"
		summary += f"  Final: {final_dist:.4f} m\n"
		summary += f"  Mean:  {mean_dist:.4f} m\n"
		summary += f"  Best:  {min_dist:.4f} m (iter {min_iteration})\n"
		summary += f"  Total: {len(self.ensemble_results)}\n\n"
		
		summary += "Ensemble Members:\n"
		for pred_id in sorted(self.ensemble_predictors):
			summary += f"  - {PREDICTOR_CONFIGS[pred_id]['name']}\n"
		
		print(summary)
	
	def _update_summary_param_sweep(self, pred_id, param_values, param_name):
		"""Update summary for parameter sweep results."""
		if not hasattr(self, 'controls_panel'):
			return
		
		summary = f"=== Parameter Sweep: {PREDICTOR_CONFIGS[pred_id]['name']} ===\n"
		summary += f"Parameter: {param_name}\n"
		summary += f"Range: {param_values[0]:.6f} to {param_values[-1]:.6f}\n"
		summary += f"Steps: {len(param_values)}\n\n"
		
		best_param = None
		best_final_dist = float('inf')
		
		for param_val in param_values:
			results = self.param_sweep_results[pred_id].get(param_val, [])
			if not results:
				continue
			
			distances = [r['distance'] for r in results]
			final_dist = distances[-1]
			mean_dist = np.mean(distances)
			
			summary += f"{param_name}={param_val:.6f}:\n"
			summary += f"  Final: {final_dist:.4f} m\n"
			summary += f"  Mean:  {mean_dist:.4f} m\n\n"
			
			if final_dist < best_final_dist:
				best_final_dist = final_dist
				best_param = param_val
		
		if best_param is not None:
			summary += f"Best {param_name}: {best_param:.6f} (Final dist: {best_final_dist:.4f} m)\n"
		
		print(summary)
	
	def _clear_ball_visualization(self):
		"""Clear the ball marker and point cloud from the UV plot."""
		if hasattr(self, 'current_ball_marker'):
			self.current_ball_marker.clear()
		# if hasattr(self, 'sp_uv'):
		# 	self.sp_uv.clear()

	def _recorded_visualization(self, state):
		"""Handle predictor visualization toggle."""
		visible = (state == QtCore.Qt.Checked)
		self.recorded_scatter.setVisible(visible)
		self.recorded_line.setVisible(visible)
		self.recorded_curve.setVisible(visible)
	
	def _save_plots(self):
		"""Save plots as images."""
		timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
		
		# Create captures directory
		import os
		os.makedirs("captures", exist_ok=True)
		
		# Export plane plot
		plane_path = f"captures/predictor_test_plane_{timestamp}.png"
		exporter = pg.exporters.ImageExporter(self.plane_plot.plotItem)
		exporter.parameters()['width'] = 1200
		exporter.export(plane_path)
		
		# Export distance plot
		dist_path = f"captures/predictor_test_distance_{timestamp}.png"
		exporter = pg.exporters.ImageExporter(self.distance_plot.plotItem)
		exporter.parameters()['width'] = 1200
		exporter.export(dist_path)
		
		QtWidgets.QMessageBox.information(
			self, "Plots Saved",
			f"Plots saved to:\n{plane_path}\n{dist_path}"
		)
		
		print(f"Plots saved: {plane_path}, {dist_path}")
	
	def _run_parameter_optimisation(self):
		# Require a true intercept for scoring
		if self.true_intercept is None:
			QtWidgets.QMessageBox.warning(self,"No true intercept","Please double-click the UV plane to mark the true intercept before running optimisation.")
			return

		detections = self._get_detection_data()
		if not detections:
			QtWidgets.QMessageBox.warning(self, "No data", "Load a trajectory first.")
			return
		
		panel = self.controls_panel
		pred_id = panel.predictor_combo.currentText()
		if not pred_id:
			QtWidgets.QMessageBox.warning(self, "No predictor", "Select a predictor first.")
			return

		raw_params = PREDICTOR_CONFIGS[pred_id].get('params', {})

		# ── NEW: only keep params that actually have min/max in the JSON ──
		params = {
			name: info
			for name, info in raw_params.items()
			if isinstance(info, dict) and ('min' in info) and ('max' in info)
		}
		if not params:
			QtWidgets.QMessageBox.warning(
				self,
				"No tunable parameters",
				"No parameters with 'min' and 'max' ranges are defined for this predictor in predictor_hyperparameters.json."
			)
			return

		if self.optimisation_log is None:
			self.optimisation_log = {}
		
		
		# Clear previous results
		self._clear_optimisation_results()
		
		# Initialise optimisation log
		self.optimisation_log.clear()
		self.optimisation_log.append(f"=== Parameter Optimisation: {PREDICTOR_CONFIGS[pred_id]['name']} ===\n")
		self.optimisation_log.append(f"Starting optimisation with {len(params)} parameters\n\n")
		
		# Show progress
		panel.progress_bar.setVisible(True)
		panel.log_text.clear()
		
		# Stage 1: Coarse search
		self.optimisation_log.append("STAGE 1: Coarse Search (0.1 increments)\n")
		self.optimisation_log.append("-" * 50 + "\n")
		panel.log_text.setPlainText(''.join(self.optimisation_log))
		QtWidgets.QApplication.processEvents()
		
		best_params = self._optimise_stage_1(pred_id, params, detections, panel)
		
		if best_params is None:
			panel.progress_bar.setVisible(False)
			return
		
		# Stage 2: Fine search with edge re-testing
		self.optimisation_log.append("\n" + "=" * 50 + "\n")
		self.optimisation_log.append("STAGE 2: Fine Search (0.01 increments)\n")
		self.optimisation_log.append("-" * 50 + "\n")
		panel.log_text.setPlainText(''.join(self.optimisation_log))
		QtWidgets.QApplication.processEvents()
		
		refined_params = self._optimise_stage_2(pred_id, params, best_params, detections, panel)
		
		if refined_params is None:
			refined_params = best_params
		
		# Store final results
		self.optimisation_best_params = refined_params
		
		# Run final test with optimal parameters and display
		self.optimisation_log.append("\n" + "=" * 50 + "\n")
		self.optimisation_log.append("FINAL RESULTS\n")
		self.optimisation_log.append("-" * 50 + "\n")
		
		final_results = self._run_optimisation_test(pred_id, refined_params, detections)
		
		if final_results:
			self.optimisation_log.append(f"\nOptimal Parameters Found:\n")
			for param_name, param_value in refined_params.items():
				self.optimisation_log.append(f"  {param_name}: {param_value:.6g}\n")
			
			distances = [r['distance'] for r in final_results]
			conv_iter, conv_dist = self._find_convergence_iteration(final_results)
			
			self.optimisation_log.append(f"\nPerformance Metrics:\n")
			self.optimisation_log.append(f"  Convergence: Iteration {conv_iter} (dist: {conv_dist:.4f}m)\n")
			self.optimisation_log.append(f"  Final Distance: {distances[-1]:.4f}m\n")
			self.optimisation_log.append(f"  Mean Distance: {np.mean(distances):.4f}m\n")
			self.optimisation_log.append(f"  Min Distance: {np.min(distances):.4f}m\n")
			
			# Visualise the optimal run
			self._visualise_optimisation_result(pred_id, final_results, refined_params)
		
		panel.log_text.setPlainText(''.join(self.optimisation_log))
		panel.progress_bar.setVisible(False)
		
		self._plot_optimisation_param_effects(pred_id)
		print("Parameter optimisation complete")
	
	def _optimise_stage_1(self, pred_id, params, detections, panel):
		"""Stage 1: Coarse parameter search."""
		best_params = {}
		param_names = list(params.keys())
		
		# Total steps estimation
		total_steps = sum(11 for _ in param_names)  # 11 values per param (0.0 to 1.0 by 0.1)
		panel.progress_bar.setMaximum(total_steps)
		current_step = 0
		
		for param_idx, param_name in enumerate(param_names):
			param_info = params[param_name]
			min_val = param_info['min']
			max_val = param_info['max']
			
			self.optimisation_log.append(f"\nOptimising {param_name} (range: {min_val:.4g} to {max_val:.4g})\n")
			panel.log_text.setPlainText(''.join(self.optimisation_log))
			QtWidgets.QApplication.processEvents()
			
			# Coarse search: 0.0 to 1.0 normalised, 0.1 increments
			best_score = float('inf')
			best_value = min_val
			
			for norm_val in np.linspace(0.0, 1.0, 11):
				actual_val = min_val + norm_val * (max_val - min_val)

				test_params = best_params.copy()
				test_params[param_name] = actual_val
				param_override = self._create_param_override_from_dict(test_params)

				results = self._run_optimisation_test(pred_id, param_override, detections)

				if results:
					score = self._score_convergence(results)

					# Record for per-parameter plot (stage 1)
					self.optimisation_score_history[pred_id][param_name].append({
						"value": actual_val,
						"score": score,
						"stage": 1,
					})
					# Record for overall predictor ranking
					self.predictor_score_distribution[pred_id].append(score)

					# Actual optimisation: keep best
					if score < best_score:
						best_score = score
						best_value = actual_val

				current_step += 1
				panel.progress_bar.setValue(current_step)
				QtWidgets.QApplication.processEvents()
			
			best_params[param_name] = best_value
			self.optimisation_log.append(f"  Best {param_name}: {best_value:.6g} (score: {best_score:.4f})\n")
			panel.log_text.setPlainText(''.join(self.optimisation_log))
		
		return best_params
	
	def _optimise_stage_2(self, pred_id, params, coarse_params, detections, panel):
		"""Stage 2: Fine parameter search with edge re-testing."""
		refined_params = coarse_params.copy()
		param_names = list(params.keys())
		
		# Total steps estimation (21 values per param initially)
		total_steps = len(param_names) * 21
		panel.progress_bar.setMaximum(total_steps)
		current_step = 0
		
		max_retries = 3
		
		for param_idx, param_name in enumerate(param_names):
			param_info = params[param_name]
			min_val = param_info['min']
			max_val = param_info['max']
			current_best = coarse_params[param_name]
			
			self.optimisation_log.append(f"\nRefining {param_name} (coarse best: {current_best:.6g})\n")
			panel.log_text.setPlainText(''.join(self.optimisation_log))
			QtWidgets.QApplication.processEvents()
			
			retries = 0
			converged = False
			
			while retries < max_retries and not converged:
				# Fine search range
				search_range = 0.1 * (max_val - min_val)
				search_min = max(min_val, current_best - search_range)
				search_max = min(max_val, current_best + search_range)
				
				if retries > 0:
					self.optimisation_log.append(f"  Retry {retries}: searching {search_min:.6g} to {search_max:.6g}\n")
				
				best_score = float('inf')
				best_value = current_best
				at_edge = False
				
				# Fine search with 0.01 normalised increments
				test_values = np.linspace(search_min, search_max, 21)
				
				for actual_val in test_values:
					test_params = refined_params.copy()
					test_params[param_name] = actual_val
					param_override = self._create_param_override_from_dict(test_params)

					results = self._run_optimisation_test(pred_id, param_override, detections)

					if results:
						score = self._score_convergence(results)

						# Record every test value (stage 2)
						self.optimisation_score_history[pred_id][param_name].append({
							"value": actual_val,
							"score": score,
							"stage": 2,
						})
						self.predictor_score_distribution[pred_id].append(score)

						# Track current best
						if score < best_score:
							best_score = score
							best_value = actual_val
							at_edge = (
								(np.abs(actual_val - search_min) < 1e-9) or
								(np.abs(actual_val - search_max) < 1e-9)
							)

					current_step += 1
					panel.progress_bar.setValue(min(current_step, total_steps))
					QtWidgets.QApplication.processEvents()
				
				# Update best value
				old_best = current_best
				current_best = best_value
				refined_params[param_name] = best_value
				
				# Check if we need to retry
				if at_edge and np.abs(current_best - old_best) > 1e-9:
					retries += 1
					self.optimisation_log.append(f"  Best at edge: {current_best:.6g}, re-testing...\n")
					panel.log_text.setPlainText(''.join(self.optimisation_log))
				else:
					converged = True
			
			self.optimisation_log.append(f"  Refined {param_name}: {current_best:.6g} (score: {best_score:.4f})\n")
			panel.log_text.setPlainText(''.join(self.optimisation_log))
		
		return refined_params
	
	def _run_optimisation_test(self, pred_id, param_override, detections):
		"""Run a single optimisation test and return results."""
		predictor = self._create_predictor(pred_id, param_override)

		# --- initialisation: reuse the same pattern as the sweep ---
		init_mode_checked = hasattr(self, "controls_panel") and \
							self.controls_panel.chk_init_mode.isChecked()

		if init_mode_checked:
			n_init = min(3, len(detections))  # or 5 if you prefer
			init_obs = [(detections[j][0], detections[j][1]) for j in range(n_init)]
		else:
			init_obs = [(detections[0][0], detections[0][1])]

		predictor.initialise(init_obs)

		# --- main loop unchanged ---
		results = []
		for j, (t, p_world, is_meas) in enumerate(detections):
			if j == 0:
				continue

			dt = t - detections[j-1][0]
			if hasattr(predictor, "predict"):
				predictor.predict(dt)

			intercept_world = self._predict_intercept(predictor)
			if intercept_world is not None:
				intercept_uv = self._world_to_uv(intercept_world)
				if intercept_uv is not None and self.true_intercept is not None:
					distance = np.linalg.norm(intercept_uv - self.true_intercept)
					results.append({
						"iteration": j,
						"point": intercept_uv.copy(),
						"distance": min(distance, MAX_DISPLAY_DISTANCE),
					})

			if is_meas and hasattr(predictor, "update_xyz"):
				predictor.update_xyz(p_world, t_abs=t)

		return results

	def _score_convergence(self, results):
		"""
		Score based on convergence speed and accuracy.
		Lower score is better.

		`results` is the list of {'iteration', 'distance', ...}
		produced by _run_optimisation_test.
		"""
		if not results:
			return float('inf')

		distances = [r['distance']  for r in results]
		iters     = [r['iteration'] for r in results]

		conv_iter, conv_dist = self._find_convergence_iteration(results)

		if conv_iter == -1:
			# Never converged below thresholds:
			# Penalise both long duration and overall error.
			return iters[-1] + sum(distances)

		# Converged: reward early convergence and low remaining error.
		# Remaining error after convergence (using real iterations)
		remaining = [
			d for j, d in zip(iters, distances)
			if j >= conv_iter
		]
		remaining_error = sum(remaining)

		# Score = "when did we converge" + "how much error after that"
		return conv_iter + remaining_error

	
	def _find_convergence_iteration(self, results, threshold_1=0.05, threshold_2=0.1):
		"""
		Find the first *detection iteration* where distance drops below threshold
		and stays below for the rest of the sequence.

		`results` is a list of dicts: {'iteration': j, 'distance': d, ...}
		Returns (iteration_index, distance_at_convergence) or (-1, inf).
		"""
		if not results:
			return -1, float('inf')

		dists  = [r['distance']  for r in results]
		iters  = [r['iteration'] for r in results]

		# Strict threshold first (50 mm)
		for i, d in enumerate(dists):
			if d < threshold_1 and all(dd < threshold_1 for dd in dists[i:]):
				return iters[i], d  # <-- real detection index

		# Relaxed threshold (100 mm)
		for i, d in enumerate(dists):
			if d < threshold_2 and all(dd < threshold_2 for dd in dists[i:]):
				return iters[i], d

		return -1, float('inf')
		
	# 	return params
	def _create_param_override_from_dict(self, param_dict: dict):
		"""
		Convert a dict of {param_name: value} (JSON param names)
		into an override dict for _create_predictor.
		"""
		return dict(param_dict)
	
	def _visualise_optimisation_result(self, pred_id, results, best_params):
		"""Visualise the optimal parameter test results."""
		if not results:
			return
		
		# Store as optimisation results
		self.optimisation_results[pred_id] = results
		
		# Clear previous comparative/sweep results to show optimisation clearly
		for scatter in self.predictor_scatters.values():
			scatter.clear()
		for line in self.predictor_lines.values():
			line.setData([], [])
		for curve in self.distance_curves.values():
			curve.setData([], [])
		
		# Visualise the optimal result with the predictor's color
		points_uv = np.array([r['point'] for r in results])
		iterations = np.array([r['iteration'] for r in results])
		distances = np.array([r['distance'] for r in results])
		
		u_coords = points_uv[:, 0]
		v_coords = points_uv[:, 1]
		
		# Fading alpha
		alphas = np.linspace(0.3, 1.0, len(points_uv))
		
		# Use predictor's color
		color = PREDICTOR_CONFIGS[pred_id]['color']
		
		self.predictor_scatters[pred_id].setData(
			u_coords, v_coords,
			brush=[pg.mkBrush(*color, int(a * 255)) for a in alphas]
		)
		
		self.predictor_lines[pred_id].setData(u_coords, v_coords)
		self.distance_curves[pred_id].setData(distances, iterations)
		
		# Update summary
		self._update_optimisation_summary(pred_id, results, best_params)
	
	def _update_optimisation_summary(self, pred_id, results, best_params):
		"""Update summary with optimisation results."""
		if not hasattr(self, 'controls_panel'):
			return
		
		distances = [r['distance'] for r in results]
		conv_iter, conv_dist = self._find_convergence_iteration(results)
		
		summary = f"=== Optimised: {PREDICTOR_CONFIGS[pred_id]['name']} ===\n\n"
		
		summary += "Optimal Parameters:\n"
		for param_name, param_value in best_params.items():
			summary += f"  {param_name}: {param_value:.6g}\n"
		
		summary += f"\nPerformance:\n"
		if conv_iter != -1:
			summary += f"  Converged: Iteration {conv_iter} ({conv_dist:.4f}m)\n"
		else:
			summary += f"  Converged: No\n"
		summary += f"  Final: {distances[-1]:.4f}m\n"
		summary += f"  Mean:  {np.mean(distances):.4f}m\n"
		summary += f"  Min:   {np.min(distances):.4f}m\n"
		
		print(summary)
	
	def _clear_optimisation_results(self):
		"""Clear parameter optimisation results."""
		self.optimisation_results.clear()
		self.optimisation_best_params.clear()
		self.optimisation_log.clear()
		
		# Clear visualization
		for scatter in self.predictor_scatters.values():
			scatter.clear()
		for line in self.predictor_lines.values():
			line.setData([], [])
		for curve in self.distance_curves.values():
			curve.setData([], [])
		
		if hasattr(self, 'controls_panel') and hasattr(self.controls_panel, 'optimise_panel'):
			self.controls_panel.optimise_panel.log_text.clear()
		
		print("Optimisation results cleared")

	
	def _run_all_predictor_optimisation(self):
		# Require true intercept for meaningful scoring
		if self.true_intercept is None:
			QtWidgets.QMessageBox.warning(
				self,
				"No true intercept",
				"Please double-click the UV plane to mark the true intercept before running 'Optimise All'."
			)
			return

		detections = self._get_detection_data()
		if not detections:
			QtWidgets.QMessageBox.warning(self, "No data", "Load a trajectory first.")
			return

		panel = self.controls_panel

		# Clear previous global distributions
		self.predictor_score_distribution.clear()
		self.optimisation_score_history.clear()

		for pred_id, cfg in PREDICTOR_CONFIGS.items():
			if not cfg.get("params"):  # skip models with no tunable params
				continue

			# Set combo box so the UI shows what we're doing
			panel.predictor_combo.setCurrentText(pred_id)
			QtWidgets.QApplication.processEvents()

			# Run optimisation, which will fill score_distribution and per-param history
			self._run_parameter_optimisation()

		# After all are done, show ranking plot
		self._plot_predictor_ranking()

	def _plot_predictor_ranking(self):
		"""Show score distribution and mean score for each predictor."""
		if not self.predictor_score_distribution:
			print("[Ranking] No scores recorded; nothing to plot.")
			return

		pred_ids_all = sorted(self.predictor_score_distribution.keys())

		pred_ids = []
		means = []
		mins = []
		maxs = []

		# Filter to predictors that actually have finite scores
		for pid in pred_ids_all:
			scores = np.array(self.predictor_score_distribution[pid], float)
			# Keep only finite scores (dropping inf/NaN if any slipped in)
			scores = scores[np.isfinite(scores)]

			if scores.size == 0:
				print(f"[Ranking] Skipping {pid}: no finite scores.")
				continue

			pred_ids.append(pid)
			means.append(np.mean(scores))
			mins.append(np.min(scores))
			maxs.append(np.max(scores))

		if not pred_ids:
			print("[Ranking] No predictors with valid scores; nothing to plot.")
			return

		means = np.array(means)
		mins  = np.array(mins)
		maxs  = np.array(maxs)

		x = np.arange(len(pred_ids))

		plt.figure(figsize=(9, 5))

		# Bar at the mean, with errorbars from min–max
		lower = means - mins
		upper = maxs - means

		# Ensure non-negative and finite
		lower = np.clip(lower, 0.0, None)
		upper = np.clip(upper, 0.0, None)
		yerr = np.vstack([lower, upper])

		plt.bar(
			x, means,
			yerr=yerr,
			alpha=0.6,
			capsize=5,
			label="mean ± range"
		)

		# Overlay each individual test score as low-alpha scatter
		for i, pid in enumerate(pred_ids):
			scores = np.array(self.predictor_score_distribution[pid], float)
			scores = scores[np.isfinite(scores)]
			if scores.size == 0:
				continue

			jitter = (np.random.rand(scores.size) - 0.5) * 0.15
			plt.scatter(
				np.full_like(scores, x[i]) + jitter,
				scores,
				alpha=0.3,
				s=15,
				color="k"
			)

		plt.xticks(
			x,
			[PREDICTOR_CONFIGS[pid]["name"] for pid in pred_ids],
			rotation=20,
			ha="right"
		)
		plt.ylabel("Convergence score (lower = better)")
		plt.title("Predictor ranking across optimisation tests")
		plt.grid(axis="y", alpha=0.3)
		plt.tight_layout()
		plt.show()

	def _plot_optimisation_param_effects(self, pred_id):
		"""Show value vs score for every parameter tested in optimisation."""
		if pred_id not in self.optimisation_score_history:
			return

		plt.figure(figsize=(8, 5))

		for i, (param_name, samples) in enumerate(self.optimisation_score_history[pred_id].items()):
			vals   = [s["value"] for s in samples]
			scores = [s["score"] for s in samples]
			stages = [s["stage"] for s in samples]

			# Sort by value for nicer lines
			order = np.argsort(vals)
			vals   = np.array(vals)[order]
			scores = np.array(scores)[order]
			stages = np.array(stages)[order]

			# Colour per parameter, marker per stage
			marker_stage = {1: "o", 2: "x"}
			markers = [marker_stage.get(st, "o") for st in stages]

			# Simple: scatter, coloured per param
			color = plt.cm.tab10(i % 10)
			for v, sc, mk in zip(vals, scores, markers):
				plt.scatter(v, sc, color=color, marker=mk, alpha=0.8)

			# Optional: connect with a faint line
			plt.plot(vals, scores, color=color, alpha=0.3, label=param_name)

		plt.xlabel("Parameter value")
		plt.ylabel("Convergence score (lower = better)")
		plt.title(f"Hyper-parameter effects – {PREDICTOR_CONFIGS[pred_id]['name']}")
		plt.legend()
		plt.grid(True)
		plt.tight_layout()
		plt.show()


class PredictorControlsPanel(QtWidgets.QWidget):
	"""Controls panel for right side of review wizard."""
	
	def __init__(self, test_tab, parent=None):
		super().__init__(parent)
		self.test_tab = test_tab
		self._init_ui()
	
	def _init_ui(self):
		"""Initialise the control panel UI."""
		layout = QtWidgets.QVBoxLayout(self)
		layout.setContentsMargins(0, 0, 0, 0)
		layout.setSpacing(8)

		scroll = QtWidgets.QScrollArea()
		scroll.setWidgetResizable(True)
		layout.addWidget(scroll)

		right_host = QtWidgets.QWidget()
		right = QtWidgets.QVBoxLayout(right_host)
		right.setContentsMargins(0,0,0,0)
		right.setSpacing(12)
		scroll.setWidget(right_host)

		# Show ball
		self.chk_show_ball = QtWidgets.QCheckBox("Show Ball")
		self.chk_show_ball.setChecked(True)
		right.addWidget(self.chk_show_ball)
		self.chk_show_ball.stateChanged.connect(self._on_show_ball_toggled)

		# Show recorded detections
		self.chk_show_recorded = QtWidgets.QCheckBox("Show Recorded Intercepts")
		self.chk_show_recorded.setChecked(True)
		right.addWidget(self.chk_show_recorded)
		self.chk_show_recorded.stateChanged.connect(self._on_show_recorded_toggled)

		# Initialisation mode checkbox
		self.chk_init_mode = QtWidgets.QCheckBox("Initialise from first detection")
		self.chk_init_mode.setChecked(True)
		self.chk_init_mode.setToolTip(
			"When checked: Initialise predictors with first 3 detections\n"
			"When unchecked: Initialise when state transitions to TRACKING (matches real implementation)"
		)
		right.addWidget(self.chk_init_mode)
		
		# True intercept display
		intercept_box = QtWidgets.QHBoxLayout()
		intercept_label = QtWidgets.QLabel("True Intercept Point:")
		intercept_label.setStyleSheet("font-weight: bold;")
		intercept_box.addWidget(intercept_label)
		
		self.intercept_display = QtWidgets.QLabel("Please select.")
		self.intercept_display.setWordWrap(True)
		self.intercept_display.setStyleSheet("padding: 5px; background: #2a2a2a; border-radius: 3px;")
		intercept_box.addWidget(self.intercept_display)
		right.addLayout(intercept_box)



		
		# Test Controls Card (collapsible)
		if 1: 
			self.test_controls_card = CollapsibleCard("Comparative Analysis", start_collapsed=True)
			test_controls_layout = QtWidgets.QVBoxLayout()
			test_controls_layout.setSpacing(6)

			# Predictor selection
			selection_group = QtWidgets.QGroupBox("Predictor Selection")
			selection_layout = QtWidgets.QVBoxLayout(selection_group)
			selection_layout.setSpacing(4)
			
			for pred_id, config in PREDICTOR_CONFIGS.items():
				h_layout = QtWidgets.QHBoxLayout()
				
				# Enable checkbox
				enable_chk = QtWidgets.QCheckBox(config['name'])
				enable_chk.setChecked(config['enabled'])
				enable_chk.stateChanged.connect(lambda state, pid=pred_id: self.test_tab._on_predictor_toggled(pid, state))
				h_layout.addWidget(enable_chk)
				
				h_layout.addStretch()
				
				# Visualise checkbox
				viz_chk = QtWidgets.QCheckBox("Show")
				viz_chk.setChecked(True)
				viz_chk.stateChanged.connect(lambda state, pid=pred_id: self.test_tab._on_viz_toggled(pid, state))
				h_layout.addWidget(viz_chk)
				
				# Color indicator
				color_label = QtWidgets.QLabel()
				color_label.setFixedSize(20, 20)
				r, g, b = config['color']
				color_label.setStyleSheet(f"background-color: rgb({r},{g},{b}); border: 1px solid #555;")
				h_layout.addWidget(color_label)
				
				selection_layout.addLayout(h_layout)
			
			test_controls_layout.addWidget(selection_group)

			# Run button
			self.comp_run_btn = QtWidgets.QPushButton("Run Comparative Test")
			self.comp_run_btn.setStyleSheet("padding: 10px; font-weight: bold;")
			self.comp_run_btn.clicked.connect(self.test_tab._run_comparative_test)
			test_controls_layout.addWidget(self.comp_run_btn)
			
			# Progress bar
			self.progress_bar = QtWidgets.QProgressBar()
			self.progress_bar.setVisible(False)
			test_controls_layout.addWidget(self.progress_bar)
			
			# Clear button
			clear_btn = QtWidgets.QPushButton("Clear Comparative Results")
			clear_btn.clicked.connect(self.test_tab._clear_comparative_results)
			test_controls_layout.addWidget(clear_btn)
			
			test_layout = self.test_controls_card.content_layout()
			test_layout.addLayout(test_controls_layout)
			right.addWidget(self.test_controls_card)
		
		# Parameter Testing Card (collapsible)
		if 1:
			self.param_test_card = CollapsibleCard("Parameter Sweep Testing", start_collapsed=True)
			self.param_test_panel = ParameterTestPanel(self.test_tab)
			param_layout = QtWidgets.QVBoxLayout()
			param_layout.addWidget(self.param_test_panel)
			pt_layout = self.param_test_card.content_layout()
			pt_layout.addLayout(param_layout)

			# Run button
			self.param_run_btn = QtWidgets.QPushButton("Run Parameter Sweep")
			self.param_run_btn.setStyleSheet("padding: 10px; font-weight: bold;")
			self.param_run_btn.clicked.connect(self.test_tab._run_parameter_sweep)
			pt_layout.addWidget(self.param_run_btn)
			
			# Clear button
			clear_btn = QtWidgets.QPushButton("Clear Parameter Sweep")
			clear_btn.clicked.connect(self.test_tab._clear_param_sweep_results)
			pt_layout.addWidget(clear_btn)

			right.addWidget(self.param_test_card)

		if 1:
			# Parameter Optimisation Card (collapsible)
			self.optimise_card = CollapsibleCard("Automated Parameter Optimisation", start_collapsed=True)

			optimise_layout = QtWidgets.QVBoxLayout()
			o_layout = self.optimise_card.content_layout()
			o_layout.addLayout(optimise_layout)
			# Predictor selection
			pred_layout = QtWidgets.QHBoxLayout()
			pred_layout.addWidget(QtWidgets.QLabel("Predictor:"))
			
			self.predictor_combo = QtWidgets.QComboBox()
			self.predictor_combo.addItem("Select Predictor")
			for pred_id, config in PREDICTOR_CONFIGS.items():
				if config.get('params'):  # Only show predictors with params
					self.predictor_combo.addItem(pred_id)
			pred_layout.addWidget(self.predictor_combo)
			optimise_layout.addLayout(pred_layout)

			# Run button
			run_layout = QtWidgets.QHBoxLayout()
			self.optimise_run_btn = QtWidgets.QPushButton("Run Selected")
			self.optimise_run_btn.setStyleSheet(
				"padding: 10px; font-weight: bold; background-color: #2a5a2a;"
			)
			self.optimise_run_btn.clicked.connect(self.test_tab._run_parameter_optimisation)
			run_layout.addWidget(self.optimise_run_btn)
			# Run button
			self.optimise_run_btn = QtWidgets.QPushButton("Run All")
			self.optimise_run_btn.setStyleSheet(
				"padding: 10px; font-weight: bold; background-color: #2a5a2a;"
			)
			self.optimise_run_btn.clicked.connect(self.test_tab._run_all_predictor_optimisation)
			run_layout.addWidget(self.optimise_run_btn)
			optimise_layout.addLayout(run_layout)
			
			# Clear button
			clear_btn = QtWidgets.QPushButton("Clear Optimisation")
			clear_btn.clicked.connect(self.test_tab._clear_optimisation_results)
			optimise_layout.addWidget(clear_btn)

			# Progress bar
			self.progress_bar = QtWidgets.QProgressBar()
			self.progress_bar.setVisible(False)
			optimise_layout.addWidget(self.progress_bar)

			# Instructions
			info_label = QtWidgets.QLabel(
				"Automated 2-stage optimisation:\n"
				"• Stage 1: Coarse search (0.1 increments)\n"
				"• Stage 2: Fine search (0.01 increments)\n"
				"\n"
				"Optimises all parameters sequentially.\n"
				"Scoring based on convergence speed (<50mm).\n"
				"\n"
				"This may take 30-60 seconds depending on\n"
				"the number of parameters."
			)
			info_label.setWordWrap(True)
			info_label.setStyleSheet(
				"color: #888; font-size: 9px; padding: 8px; "
				"background: #2a2a2a; border-radius: 3px;"
			)
			optimise_layout.addWidget(info_label)

			# Log text area
			log_label = QtWidgets.QLabel("Optimisation Log:")
			log_label.setStyleSheet("font-weight: bold; margin-top: 10px;")
			optimise_layout.addWidget(log_label)
			self.log_text = QtWidgets.QTextEdit()
			self.log_text.setReadOnly(True)
			self.log_text.setMaximumHeight(200)
			self.log_text.setStyleSheet(
				"font-family: monospace; font-size: 9px; "
				"background: #1a1a1a; padding: 5px;"
			)
			optimise_layout.addWidget(self.log_text)
			
			
			right.addWidget(self.optimise_card)
		
		if 1:	
			# Ensemble Averaging Card (collapsible)
			self.ensemble_card = CollapsibleCard("Ensemble Averaging", start_collapsed=True)
			self.ensemble_panel = EnsemblePanel(self.test_tab)
			ensemble_layout = QtWidgets.QVBoxLayout()
			ensemble_layout.addWidget(self.ensemble_panel)
			e_layout = self.ensemble_card.content_layout()
			e_layout.addLayout(ensemble_layout)

			# Run button
			self.ensemble_run_btn = QtWidgets.QPushButton("Run Ensemble Test")
			self.ensemble_run_btn.setStyleSheet("padding: 10px; font-weight: bold;")
			self.ensemble_run_btn.clicked.connect(self.test_tab._run_ensemble_test)
			e_layout.addWidget(self.ensemble_run_btn)
			
			# Clear button
			clear_btn = QtWidgets.QPushButton("Clear Ensemble Results")
			clear_btn.clicked.connect(self.test_tab._clear_ensemble_results)
			e_layout.addWidget(clear_btn)
			
			right.addWidget(self.ensemble_card)

			
		# right.addWidget(summary_group)
		layout.addStretch()

		# Clear All button
		clear_all_btn = QtWidgets.QPushButton("Clear All Results")
		clear_all_btn.setStyleSheet("padding: 8px; background-color: #8B0000;")
		clear_all_btn.clicked.connect(self.test_tab._clear_all_results)
		layout.addWidget(clear_all_btn)
		
		# Save button
		save_btn = QtWidgets.QPushButton("Save Plots")
		save_btn.setStyleSheet("padding: 8px;")
		save_btn.clicked.connect(self.test_tab._save_plots)
		layout.addWidget(save_btn)
		
		

	def _on_show_ball_toggled(self, state):
		"""Handle show ball checkbox toggle."""
		if state:
			self.test_tab._draw_current_ball()
		else:
			self.test_tab._clear_ball_visualization()

	def _on_show_recorded_toggled(self, state):
		self.test_tab._recorded_visualization(state)


class ParameterTestPanel(QtWidgets.QWidget):
	"""Panel for parameter sweep testing."""
	
	def __init__(self, test_tab, parent=None):
		super().__init__(parent)
		self.test_tab = test_tab
		self._init_ui()
	
	def _init_ui(self):
		"""Initialise UI."""
		layout = QtWidgets.QVBoxLayout(self)
		layout.setContentsMargins(5, 5, 5, 5)
		layout.setSpacing(6)
		
		# Predictor selection
		pred_layout = QtWidgets.QHBoxLayout()
		pred_layout.addWidget(QtWidgets.QLabel("Predictor:"))
		
		self.predictor_combo = QtWidgets.QComboBox()
		self.predictor_combo.addItem("Select Predictor")
		for pred_id, config in PREDICTOR_CONFIGS.items():
			self.predictor_combo.addItem(pred_id)
		self.predictor_combo.currentTextChanged.connect(self._on_predictor_changed)
		pred_layout.addWidget(self.predictor_combo)
		layout.addLayout(pred_layout)
		
		# Parameter selection
		param_layout = QtWidgets.QHBoxLayout()
		param_layout.addWidget(QtWidgets.QLabel("Parameter:"))
		
		self.param_combo = QtWidgets.QComboBox()
		self.param_combo.addItem("Select Parameter")
		param_layout.addWidget(self.param_combo)
		layout.addLayout(param_layout)
		
		# Min value
		min_layout = QtWidgets.QHBoxLayout()
		min_layout.addWidget(QtWidgets.QLabel("Min Value:"))
		self.min_input = QtWidgets.QLineEdit("0.0")
		min_layout.addWidget(self.min_input)
		layout.addLayout(min_layout)
		
		# Max value
		max_layout = QtWidgets.QHBoxLayout()
		max_layout.addWidget(QtWidgets.QLabel("Max Value:"))
		self.max_input = QtWidgets.QLineEdit("0.1")
		max_layout.addWidget(self.max_input)
		layout.addLayout(max_layout)
		
		# Number of steps
		steps_layout = QtWidgets.QHBoxLayout()
		steps_layout.addWidget(QtWidgets.QLabel("Steps:"))
		self.steps_input = QtWidgets.QLineEdit("5")
		steps_layout.addWidget(self.steps_input)
		layout.addLayout(steps_layout)
		
		# Progress bar
		self.progress_bar = QtWidgets.QProgressBar()
		self.progress_bar.setVisible(False)
		layout.addWidget(self.progress_bar)
		
		# Help text
		help_text = QtWidgets.QLabel(
			"Select a predictor and parameter to test.\n"
			"The test will run with values linearly spaced\n"
			"between min and max. Results shown with color\n"
			"gradient (legend in plot corner)."
		)
		help_text.setWordWrap(True)
		help_text.setStyleSheet("color: #888; font-size: 9px; padding: 5px;")
		layout.addWidget(help_text)
	
	def _on_predictor_changed(self, pred_id):
		"""Update parameter combo when predictor changes."""
		self.param_combo.clear()
		self.param_combo.addItem("Select Parameter")
		
		if pred_id in PREDICTOR_CONFIGS:
			params = PREDICTOR_CONFIGS[pred_id].get('params', {})
			for param_name, param_info in params.items():
				if 'min' in param_info and 'max' in param_info:
					self.param_combo.addItem(param_name)
					
					# Set default min/max from config
					if self.param_combo.count() == 2:  # First real parameter
						self.min_input.setText(f"{param_info['min']:.6f}")
						self.max_input.setText(f"{param_info['max']:.6f}")


class EnsemblePanel(QtWidgets.QWidget):
	"""Panel for ensemble averaging."""
	
	def __init__(self, test_tab, parent=None):
		super().__init__(parent)
		self.test_tab = test_tab
		self._init_ui()
	
	def _init_ui(self):
		"""Initialise UI."""
		layout = QtWidgets.QVBoxLayout(self)
		layout.setContentsMargins(5, 5, 5, 5)
		layout.setSpacing(6)
		
		# Instructions
		info_label = QtWidgets.QLabel(
			"Select predictors to average together.\n"
			"Results will be shown in white on the plots."
		)
		info_label.setWordWrap(True)
		info_label.setStyleSheet("color: #888; font-size: 9px; padding: 5px;")
		layout.addWidget(info_label)
		
		# Checkboxes for each predictor
		self.checkboxes = {}
		for pred_id, config in PREDICTOR_CONFIGS.items():
			chk = QtWidgets.QCheckBox(config['name'])
			chk.stateChanged.connect(lambda state, pid=pred_id: self._on_ensemble_toggled(pid, state))
			layout.addWidget(chk)
			self.checkboxes[pred_id] = chk
		
		# Progress bar
		self.progress_bar = QtWidgets.QProgressBar()
		self.progress_bar.setVisible(False)
		layout.addWidget(self.progress_bar)
	
	def _on_ensemble_toggled(self, pred_id, state):
		"""Handle ensemble predictor toggle."""
		if state == QtCore.Qt.Checked:
			self.test_tab.ensemble_predictors.add(pred_id)
		else:
			self.test_tab.ensemble_predictors.discard(pred_id)
		
		print(f"Ensemble predictors: {self.test_tab.ensemble_predictors}")


def integrate_predictor_test_with_wizard(wizard):
	"""
	Integrate predictor testing into ReviewWizard.
	Creates the tab and adds controls to context_stack.
	"""
	# Import here to avoid circular dependency
	from Ball_Tracking.predictor_testing import PredictorTestTab, PredictorControlsPanel
	
	# Create the tab
	wizard.predictor_test_tab = PredictorTestTab(wizard)
	
	# Add controls panel to context_stack
	controls_panel = PredictorControlsPanel(wizard.predictor_test_tab)
	wizard.predictor_test_tab.controls_panel = controls_panel
	
	# Replace placeholder in context_stack (index 1)
	if hasattr(wizard, 'context_stack'):
		wizard.context_stack.removeWidget(wizard.predictor_test_placeholder)
		wizard.predictor_test_placeholder.deleteLater()
		wizard.context_stack.insertWidget(1, controls_panel)
	
	# Add the tab to tabs widget
	wizard.tabs.addTab(wizard.predictor_test_tab, "Predictor Test")
	
	# Connect scrubber to update visualizations AND plots
	if hasattr(wizard, 'scrub'):
		def update_on_scrub():
			wizard.predictor_test_tab._update_visualizations()
			wizard.predictor_test_tab._update_plots()

		wizard.scrub.valueChanged.connect(update_on_scrub)
	
	print("Predictor test tab integrated")

