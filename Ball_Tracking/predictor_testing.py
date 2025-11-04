"""
Predictor Testing Tab for Review Wizard
Full tab with plots on left, controls embedded in right panel via context stack.
ENHANCED: Parameter sweep testing, ensemble averaging, and PolyFit predictor support.
"""

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
from datetime import datetime
from collections import defaultdict
from Ball_Tracking.ekf import KalmanFilter3D, EKF3DDrag, BallisticLSQ, SimpleBallisticPolyfit
from Ball_Tracking.graphics_objects import _mask_radius_from_plane_center, CollapsibleCard
from Ball_Tracking.plane_wizard import _depth_to_points_decimate

# Predictor configuration
PREDICTOR_CONFIGS = {
	'LSQ': {
		'name': 'Least Squares',
		'color': (255, 0, 0),  # Red
		'enabled': True,
		'params': {}
	},
	'KF': {
		'name': 'Kalman Filter (No Drag)',
		'color': (0, 255, 0),  # Green
		'enabled': True,
		'params': {
			'Q_pos': {'default': 1e-4, 'min': 1e-6, 'max': 1e-2},
			'Q_vel': {'default': 1e-2, 'min': 1e-4, 'max': 1.0},
			'R_xyz_0': {'default': 5e-4, 'min': 1e-6, 'max': 1e-2},
			'R_xyz_1': {'default': 5e-4, 'min': 1e-6, 'max': 1e-2},
			'R_xyz_2': {'default': 1e-3, 'min': 1e-6, 'max': 1e-2},
		}
	},
	'KF-Drag': {
		'name': 'Kalman Filter (Linear Drag)',
		'color': (0, 0, 255),  # Blue
		'enabled': True,
		'params': {
			'gamma': {'default': 0.0355, 'min': 0.0, 'max': 0.2},
			'Q_pos': {'default': 1e-4, 'min': 1e-6, 'max': 1e-2},
			'Q_vel': {'default': 0.2, 'min': 1e-4, 'max': 1.0},
			'R_xyz_0': {'default': 1e-2, 'min': 1e-6, 'max': 1e-1},
			'R_xyz_1': {'default': 1e-2, 'min': 1e-6, 'max': 1e-1},
			'R_xyz_2': {'default': 3e-3, 'min': 1e-6, 'max': 1e-2},
		}
	},
	'EKF': {
		'name': 'Extended Kalman Filter',
		'color': (255, 165, 0),  # Orange
		'enabled': True,
		'params': {
			'beta': {'default': 0.0355, 'min': 0.0, 'max': 0.2},
			'Q_pos': {'default': 1e-4, 'min': 1e-6, 'max': 1e-2},
			'Q_vel': {'default': 5e-2, 'min': 1e-4, 'max': 1.0},
			'R_xyz_0': {'default': 3e-4, 'min': 1e-6, 'max': 1e-2},
			'R_xyz_1': {'default': 3e-4, 'min': 1e-6, 'max': 1e-2},
			'R_xyz_2': {'default': 3e-3, 'min': 1e-6, 'max': 1e-2},
		}
	},
	'PolyFit': {
		'name': 'Polynomial Fit',
		'color': (255, 0, 255),  # Magenta
		'enabled': True,
		'params': {
			'max_points': {'default': 64, 'min': 3, 'max': 200},
			'R_xyz_0': {'default': 5e-4, 'min': 1e-6, 'max': 1e-2},
			'R_xyz_1': {'default': 5e-4, 'min': 1e-6, 'max': 1e-2},
			'R_xyz_2': {'default': 1e-3, 'min': 1e-6, 'max': 1e-2},
		}
	}
}

# Default EKF/KF tuning parameters
DEFAULT_PARAMS = {
	'Q_pos': 1e-4,
	'Q_vel': 5e-2,
	'R_xyz': (3e-4, 3e-4, 3e-3),
	'beta': 0.0355,
	'gamma': 0.0355,
	'max_points': 64
}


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
		
		# Ensemble state
		self.ensemble_predictors = set()  # Set of predictor IDs to ensemble
		self.ensemble_results = []  # List of results for ensemble average
		
		# UI setup
		self._init_ui()
		
	def _init_ui(self):
		"""Initialize the UI layout - large square plot on left, thin vertical plot on right."""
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
		
		heatmap_layout.addWidget(self.plane_plot)
		main_layout.addWidget(heatmap_group, stretch=3)  # Large square plot gets more stretch
		
		# RIGHT: Distance plot - THIN VERTICAL with iterations starting at 0 on top left
		distance_group = QtWidgets.QGroupBox("Distance from True Intercept")
		distance_layout = QtWidgets.QVBoxLayout(distance_group)
		
		self.distance_plot = pg.PlotWidget()
		self.distance_plot.setLabel('left', 'Iteration')  # Swapped: iteration is now vertical
		self.distance_plot.setLabel('bottom', 'Distance (m)')  # Distance is now horizontal
		self.distance_plot.showGrid(x=True, y=True, alpha=0.3)
		self.distance_plot.invertY()  # Invert Y-axis so iteration 0 is at top
		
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
		
		distance_layout.addWidget(self.distance_plot)
		main_layout.addWidget(distance_group, stretch=1)  # Thin vertical plot gets less stretch
		
		# Draw plane boundary and projected points
		self._update_visualizations()
	
	def _update_visualizations(self):
		"""Update plane boundary and projected points."""
		# Draw plane boundary
		self._draw_plane_boundary()
		
		# Draw current ball if we have data
		if self.wizard and self.wizard.data:
			if hasattr(self, 'controls_panel') and hasattr(self.controls_panel, 'chk_show_ball'):
				if self.controls_panel.chk_show_ball.isChecked():
					self._draw_current_ball()
	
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
		
		# Draw ball marker
		if not hasattr(self, 'current_ball_marker'):
			self.current_ball_marker = pg.ScatterPlotItem(
				size=12,
				pen=pg.mkPen('y', width=2),
				brush=pg.mkBrush(255, 255, 0, 150),
				symbol='o'
			)
			self.plane_plot.addItem(self.current_ball_marker)
		
		self.current_ball_marker.setData([p_uv[0]], [p_uv[1]])
		
		# Draw point cloud if available
		self._draw_ball_point_cloud(idx)
	
	def _draw_ball_point_cloud(self, idx):
		"""Draw detected ball points as scatter plot in UV coordinates."""
		if not self.wizard or not self.wizard.data:
			return
		
		meta = self.wizard._meta_at(idx)
		if not meta or 'ball_pts' not in meta:
			return
		
		ball_pts = meta.get('ball_pts')
		if ball_pts is None or len(ball_pts) == 0:
			return
		
		# Convert ball points from world to UV coordinates
		pts_world = np.array(ball_pts)
		pts_uv = []
		
		for pt in pts_world:
			pt_uv = self._world_to_uv(pt)
			if pt_uv is not None:
				pts_uv.append(pt_uv)
		
		if len(pts_uv) == 0:
			return
		
		pts_uv = np.array(pts_uv)
		
		# Update scatter plot
		self.sp_uv.setData(
			pts_uv[:, 0], pts_uv[:, 1],
			pen=None,
			brush=pg.mkBrush(100, 200, 255, 100),
			size=3
		)
	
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
		g = np.array([0.0, 9.81, 0.0])
		
		# Get default params
		params = DEFAULT_PARAMS.copy()
		
		# Apply overrides if provided
		if param_overrides:
			params.update(param_overrides)
		
		if pred_id == 'LSQ':
			return BallisticLSQ(
				g=g,
				R_xyz=params['R_xyz']
			)
		elif pred_id == 'KF':
			return KalmanFilter3D(
				g=g,
				gamma=0.0,
				Q_pos=params['Q_pos'],
				Q_vel=params['Q_vel'],
				R_xyz=params['R_xyz']
			)
		elif pred_id == 'KF-Drag':
			return KalmanFilter3D(
				g=g,
				gamma=params['gamma'],
				Q_pos=params['Q_pos'],
				Q_vel=params['Q_vel'],
				R_xyz=params['R_xyz']
			)
		elif pred_id == 'EKF':
			return EKF3DDrag(
				g=g,
				beta_drag=params['beta'],
				Q_pos=params['Q_pos'],
				Q_vel=params['Q_vel'],
				R_xyz=params['R_xyz']
			)
		elif pred_id == 'PolyFit':
			return SimpleBallisticPolyfit(
				g=g,
				R_xyz=params['R_xyz'],
				max_points=int(params['max_points'])
			)
		else:
			raise ValueError(f"Unknown predictor: {pred_id}")
	
	def _run_test(self):
		"""Run the predictor test on current session data."""
		if self.true_intercept is None:
			QtWidgets.QMessageBox.warning(
				self, "No True Intercept",
				"Please double-click on the UV plane to set the true interception point."
			)
			return
		
		if not self.wizard or not self.wizard.data or not self.wizard.data.meta:
			QtWidgets.QMessageBox.warning(
				self, "No Data",
				"Please load a session first."
			)
			return
		
		# Check if parameter sweep is active
		if hasattr(self, 'controls_panel') and self.controls_panel.param_test_card._content.isVisible():
			self._run_parameter_sweep()
		else:
			self._run_single_test()
	
	def _run_single_test(self):
		"""Run test with current parameter values."""
		self.is_running = True
		self._clear_results()
		
		# Create predictors for each enabled configuration
		for pred_id, config in PREDICTOR_CONFIGS.items():
			if config['enabled']:
				self.predictors[pred_id] = self._create_predictor(pred_id)
		
		# Get detection data
		detections = self._get_detection_data()
		
		if len(detections) < 3:
			QtWidgets.QMessageBox.warning(
				self, "Insufficient Data",
				f"Need at least 3 detections, found {len(detections)}."
			)
			self.is_running = False
			return
		
		# Initialize predictors
		init_mode_checked = hasattr(self, 'controls_panel') and \
							self.controls_panel.chk_init_mode.isChecked()
		
		self._initialize_predictors(detections, init_mode_checked)
		
		# Run prediction loop
		self._run_prediction_loop(detections)
		
		# Check for ensemble averaging
		if hasattr(self, 'controls_panel') and len(self.ensemble_predictors) > 0:
			self._compute_ensemble_average()
		
		# Update visualizations
		self._update_plots()
		self._update_summary()
		
		self.is_running = False
		print("Test complete")
	
	def _run_parameter_sweep(self):
		"""Run parameter sweep test."""
		if not hasattr(self, 'controls_panel'):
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
		self._clear_results()
		self.param_sweep_results[pred_id] = {}
		
		# Get detection data
		detections = self._get_detection_data()
		
		if len(detections) < 3:
			QtWidgets.QMessageBox.warning(
				self, "Insufficient Data",
				f"Need at least 3 detections, found {len(detections)}."
			)
			if hasattr(self, 'controls_panel'):
				self.controls_panel.run_btn.setEnabled(True)
				self.controls_panel.progress_bar.setVisible(False)
			return
		
		# Run test for each parameter value
		panel.progress_bar.setVisible(True)
		panel.progress_bar.setMaximum(n_steps)
		
		for i, param_val in enumerate(param_values):
			# Create parameter override
			param_override = self._create_param_override(pred_id, param_name, param_val)
			
			# Create predictor with override
			predictor = self._create_predictor(pred_id, param_override)
			
			# Initialize predictor
			init_mode_checked = self.controls_panel.chk_init_mode.isChecked()
			if init_mode_checked:
				init_obs = [(detections[j][0], detections[j][1]) for j in range(min(3, len(detections)))]
			else:
				init_obs = [(detections[0][0], detections[0][1])]
			
			predictor.initialize(init_obs)
			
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
							'distance': distance
						})
				
				# Update with measurement
				if is_meas and hasattr(predictor, 'update_xyz'):
					predictor.update_xyz(p_world)
			
			# Store results for this parameter value
			self.param_sweep_results[pred_id][param_val] = results
			
			# Update progress
			panel.progress_bar.setValue(i + 1)
			QtWidgets.QApplication.processEvents()
		
		panel.progress_bar.setVisible(False)
		
		# Update visualizations with parameter sweep results
		self._update_plots_param_sweep(pred_id, param_values)
		self._update_summary_param_sweep(pred_id, param_values, param_name)
		
		print(f"Parameter sweep complete: {n_steps} values tested")
	
	def _create_param_override(self, pred_id, param_name, param_value):
		"""Create parameter override dictionary."""
		params = DEFAULT_PARAMS.copy()
		
		# Handle R_xyz components
		if param_name.startswith('R_xyz_'):
			idx = int(param_name.split('_')[-1])
			R_xyz = list(params['R_xyz'])
			R_xyz[idx] = param_value
			params['R_xyz'] = tuple(R_xyz)
		else:
			params[param_name] = param_value
		
		return params
	
	def _initialize_predictors(self, detections, init_mode_checked):
		"""Initialize all active predictors."""
		if init_mode_checked:
			# Initialize from first 3 detections
			init_obs = [(detections[i][0], detections[i][1]) for i in range(min(3, len(detections)))]
		else:
			# Initialize from first detection only
			init_obs = [(detections[0][0], detections[0][1])]
		
		for pred in self.predictors.values():
			pred.initialize(init_obs)
	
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
							'distance': distance
						})
			
			# Update with measurement
			if is_meas:
				for predictor in self.predictors.values():
					if hasattr(predictor, 'update_xyz'):
						predictor.update_xyz(p_world)
			
			# Update progress
			panel.progress_bar.setValue(i + 1)
			QtWidgets.QApplication.processEvents()
		
		panel.progress_bar.setVisible(False)
	
	def _compute_ensemble_average(self):
		"""Compute ensemble average of selected predictors."""
		if len(self.ensemble_predictors) == 0:
			return
		
		# Get results from ensemble predictors
		ensemble_data = []
		for pred_id in self.ensemble_predictors:
			if pred_id in self.test_results and len(self.test_results[pred_id]) > 0:
				ensemble_data.append(self.test_results[pred_id])
		
		if len(ensemble_data) == 0:
			return
		
		# Find common iterations
		min_len = min(len(results) for results in ensemble_data)
		
		# Compute averages
		self.ensemble_results = []
		for i in range(min_len):
			points = [results[i]['point'] for results in ensemble_data]
			avg_point = np.mean(points, axis=0)
			distance = np.linalg.norm(avg_point - self.true_intercept)
			
			self.ensemble_results.append({
				'iteration': ensemble_data[0][i]['iteration'],
				'point': avg_point,
				'distance': distance
			})
		
		print(f"Ensemble average computed from {len(self.ensemble_predictors)} predictors")
	
	def _predict_intercept(self, predictor):
		if not self.wizard or not self.wizard.data or not self.wizard.data.table_plane:
			return None

		plane = self.wizard.data.table_plane
		p0 = np.array(plane.p0)          # point on plane
		n  = np.array(plane.n, float)    # plane normal
		n /= np.linalg.norm(n) + 1e-12   # normalize

		# Compute d for plane equation n·p + d = 0
		d = plane.d

		# Use predictor's method correctly: (n, d) and unpack (t_hit, p_hit)
		if hasattr(predictor, 'predict_intercept_with_plane'):
			t_hit, p_hit = predictor.predict_intercept_with_plane(n, d)
			if p_hit is not None:
				return p_hit

		# Fallback (optional): simulate_trajectory API differs by class; handle common names
		if hasattr(predictor, 'simulate_trajectory'):
			# Kalman/EKF in ekf.py: simulate_trajectory(T, step, stop_on_plane=None, ...)
			try:
				traj = predictor.simulate_trajectory(2.0, step=0.01, stop_on_plane=(n, d))
			except TypeError:
				# Other implementations might use named args t_max/dt
				traj = predictor.simulate_trajectory(t_max=2.0, dt=0.01)
			if traj is not None and len(traj) > 0:
				# Return the first point that crosses the plane
				for pt in traj:
					if float(n @ pt + d) <= 0.0:
						return pt

		return None

	
	def _get_detection_data(self):
		"""Extract detection data from session."""
		detections = []
		
		for i, meta in enumerate(self.wizard.data.meta):
			if 'meas_xyz' in meta and meta['meas_xyz'] is not None:
				t = meta.get('timestamp', i / 90.0)
				p_world = np.array(meta['meas_xyz'])
				detections.append((t, p_world, True))
		
		return detections
	
	def _clear_results(self):
		"""Clear all test results."""
		self.test_results.clear()
		self.param_sweep_results.clear()
		self.ensemble_results.clear()
		
		# Clear plots
		for scatter in self.predictor_scatters.values():
			scatter.clear()
		for line in self.predictor_lines.values():
			line.setData([], [])
		for curve in self.distance_curves.values():
			curve.setData([], [])
		
		# Clear ensemble plots
		self.ensemble_scatter.clear()
		self.ensemble_line.setData([], [])
		self.ensemble_distance_curve.setData([], [])
		
		if hasattr(self, 'controls_panel'):
			self.controls_panel.summary_text.setPlainText("No results yet.")
		
		print("Results cleared")
	
	def _update_plots(self):
		"""Update all plot visualizations."""
		for pred_id, results in self.test_results.items():
			if not results:
				continue
			
			# Filter out None values
			filtered_results = [r for r in results if r['point'] is not None]
			if not filtered_results:
				# Clear the plots for this predictor
				self.predictor_scatters[pred_id].clear()
				self.predictor_lines[pred_id].clear()
				self.distance_curves[pred_id].clear()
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
	
	def _update_plots_param_sweep(self, pred_id, param_values):
		"""Update plots for parameter sweep results."""
		base_color = PREDICTOR_CONFIGS[pred_id]['color']
		
		# Generate color variations
		n_values = len(param_values)
		
		for i, param_val in enumerate(param_values):
			results = self.param_sweep_results[pred_id].get(param_val, [])
			if not results:
				continue
			
			# Color variation (darker to lighter)
			alpha_factor = 0.3 + 0.7 * (i / max(1, n_values - 1))
			r, g, b = base_color
			color = (int(r * alpha_factor), int(g * alpha_factor), int(b * alpha_factor))
			
			points_uv = np.array([r['point'] for r in results])
			iterations = np.array([r['iteration'] for r in results])
			distances = np.array([r['distance'] for r in results])
			
			u_coords = points_uv[:, 0]
			v_coords = points_uv[:, 1]
			
			# Create temporary scatter and line for this parameter value
			scatter = pg.ScatterPlotItem(
				size=6,
				pen=pg.mkPen(color, width=1),
				brush=pg.mkBrush(*color, 150)
			)
			scatter.setData(u_coords, v_coords)
			self.plane_plot.addItem(scatter)
			
			line = pg.PlotDataItem(
				pen=pg.mkPen(color, width=1, style=QtCore.Qt.DotLine)
			)
			line.setData(u_coords, v_coords)
			self.plane_plot.addItem(line)
			
			# Distance curve
			curve = self.distance_plot.plot(
				pen=pg.mkPen(color, width=1, style=QtCore.Qt.DotLine)
			)
			curve.setData(distances, iterations)
	
	def _update_summary(self):
		"""Update the results summary text."""
		if not hasattr(self, 'controls_panel'):
			return
		
		if not self.test_results and len(self.ensemble_results) == 0:
			self.controls_panel.summary_text.setPlainText("No results yet.")
			return
		
		summary = "=== Test Results ===\n\n"
		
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
		
		# Add ensemble summary
		if len(self.ensemble_results) > 0:
			distances = [r['distance'] for r in self.ensemble_results]
			final_dist = distances[-1]
			mean_dist = np.mean(distances)
			min_dist = np.min(distances)
			min_iteration = distances.index(min_dist)
			
			summary += f"Ensemble Average ({len(self.ensemble_predictors)} predictors):\n"
			summary += f"  Final: {final_dist:.4f} m\n"
			summary += f"  Mean:  {mean_dist:.4f} m\n"
			summary += f"  Best:  {min_dist:.4f} m (iter {min_iteration})\n"
			summary += f"  Total: {len(self.ensemble_results)}\n\n"
		
		self.controls_panel.summary_text.setPlainText(summary)
	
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
		
		self.controls_panel.summary_text.setPlainText(summary)
	
	def _clear_ball_visualization(self):
		"""Clear the ball marker and point cloud from the UV plot."""
		if hasattr(self, 'current_ball_marker'):
			self.current_ball_marker.clear()
		if hasattr(self, 'sp_uv'):
			self.sp_uv.clear()
	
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


class PredictorControlsPanel(QtWidgets.QWidget):
	"""Controls panel for right side of review wizard."""
	
	def __init__(self, test_tab, parent=None):
		super().__init__(parent)
		self.test_tab = test_tab
		self._init_ui()
	
	def _init_ui(self):
		"""Initialize the control panel UI."""
		layout = QtWidgets.QVBoxLayout(self)
		layout.setContentsMargins(0, 0, 0, 0)
		layout.setSpacing(8)
		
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
			
			# Visualize checkbox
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
		
		layout.addWidget(selection_group)
		
		# Test Controls Card (collapsible)
		self.test_controls_card = CollapsibleCard("Test Controls", start_collapsed=True)
		test_controls_layout = QtWidgets.QVBoxLayout()
		test_controls_layout.setSpacing(6)
		
		# Initialization mode checkbox
		self.chk_init_mode = QtWidgets.QCheckBox("Initialize from first detection")
		self.chk_init_mode.setChecked(True)
		self.chk_init_mode.setToolTip(
			"When checked: Initialize predictors with first 3 detections\n"
			"When unchecked: Initialize when state transitions to TRACKING (matches real implementation)"
		)
		test_controls_layout.addWidget(self.chk_init_mode)

		# Show ball
		self.chk_show_ball = QtWidgets.QCheckBox("Show Ball")
		self.chk_show_ball.setChecked(True)
		test_controls_layout.addWidget(self.chk_show_ball)
		self.chk_show_ball.stateChanged.connect(self._on_show_ball_toggled)
		
		# True intercept display
		intercept_box = QtWidgets.QHBoxLayout()
		intercept_label = QtWidgets.QLabel("True Intercept Point:")
		intercept_label.setStyleSheet("font-weight: bold;")
		intercept_box.addWidget(intercept_label)
		
		self.intercept_display = QtWidgets.QLabel("Please select.")
		self.intercept_display.setWordWrap(True)
		self.intercept_display.setStyleSheet("padding: 5px; background: #2a2a2a; border-radius: 3px;")
		intercept_box.addWidget(self.intercept_display)
		test_controls_layout.addLayout(intercept_box)

		# Run button
		self.run_btn = QtWidgets.QPushButton("Run Test")
		self.run_btn.setStyleSheet("padding: 10px; font-weight: bold;")
		self.run_btn.clicked.connect(self.test_tab._run_test)
		test_controls_layout.addWidget(self.run_btn)
		
		# Progress bar
		self.progress_bar = QtWidgets.QProgressBar()
		self.progress_bar.setVisible(False)
		test_controls_layout.addWidget(self.progress_bar)
		
		# Clear button
		clear_btn = QtWidgets.QPushButton("Clear Results")
		clear_btn.clicked.connect(self.test_tab._clear_results)
		test_controls_layout.addWidget(clear_btn)
		
		test_layout = self.test_controls_card.content_layout()
		test_layout.addLayout(test_controls_layout)
		layout.addWidget(self.test_controls_card)
		
		# Parameter Testing Card (collapsible)
		self.param_test_card = CollapsibleCard("Parameter Sweep Testing", start_collapsed=True)
		self.param_test_panel = ParameterTestPanel(self.test_tab)
		param_layout = QtWidgets.QVBoxLayout()
		param_layout.addWidget(self.param_test_panel)
		pt_layout = self.param_test_card.content_layout()
		pt_layout.addLayout(param_layout)
		layout.addWidget(self.param_test_card)
		
		# Ensemble Averaging Card (collapsible)
		self.ensemble_card = CollapsibleCard("Ensemble Averaging", start_collapsed=True)
		self.ensemble_panel = EnsemblePanel(self.test_tab)
		ensemble_layout = QtWidgets.QVBoxLayout()
		ensemble_layout.addWidget(self.ensemble_panel)
		e_layout = self.ensemble_card.content_layout()
		e_layout.addLayout(ensemble_layout)
		layout.addWidget(self.ensemble_card)
		
		# Results summary
		summary_group = QtWidgets.QGroupBox("Results Summary")
		summary_layout = QtWidgets.QVBoxLayout(summary_group)
		
		self.summary_text = QtWidgets.QTextEdit()
		self.summary_text.setReadOnly(True)
		self.summary_text.setMaximumHeight(150)
		self.summary_text.setStyleSheet("font-family: monospace; font-size: 10px;")
		summary_layout.addWidget(self.summary_text)
		
		layout.addWidget(summary_group)
		
		# Save button
		save_btn = QtWidgets.QPushButton("Save Plots")
		save_btn.setStyleSheet("padding: 8px;")
		save_btn.clicked.connect(self.test_tab._save_plots)
		layout.addWidget(save_btn)
		
		layout.addStretch()

	def _on_show_ball_toggled(self, state):
		"""Handle show ball checkbox toggle."""
		if state == QtCore.Qt.Checked:
			self.test_tab._draw_current_ball()
		else:
			self.test_tab._clear_ball_visualization()


class ParameterTestPanel(QtWidgets.QWidget):
	"""Panel for parameter sweep testing."""
	
	def __init__(self, test_tab, parent=None):
		super().__init__(parent)
		self.test_tab = test_tab
		self._init_ui()
	
	def _init_ui(self):
		"""Initialize UI."""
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
			"between min and max for the specified number of steps."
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
		"""Initialize UI."""
		layout = QtWidgets.QVBoxLayout(self)
		layout.setContentsMargins(5, 5, 5, 5)
		layout.setSpacing(6)

		regr_box = QtWidgets.QHBoxLayout()
		ekf_box = QtWidgets.QHBoxLayout()
		
		# Checkboxes for each predictor
		self.checkboxes = {}
		for i, (pred_id, config) in enumerate(PREDICTOR_CONFIGS.items()):
			chk = QtWidgets.QCheckBox(pred_id)
			chk.stateChanged.connect(lambda state, pid=pred_id: self._on_ensemble_toggled(pid, state))
			if i == 0 or i == 4:
				regr_box.addWidget(chk)
			else:
				ekf_box.addWidget(chk)
			self.checkboxes[pred_id] = chk
		layout.addLayout(regr_box)
		layout.addLayout(ekf_box)
	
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
			if wizard.predictor_test_tab.controls_panel.chk_show_ball.isChecked():
				wizard.predictor_test_tab._draw_current_ball()
			else:
				wizard.predictor_test_tab._clear_ball_visualization()
			wizard.predictor_test_tab._update_plots()
		
		wizard.scrub.valueChanged.connect(update_on_scrub)
	
	print("Predictor test tab integrated")