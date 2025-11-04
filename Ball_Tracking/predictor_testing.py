"""
Predictor Testing Tab for Review Wizard
Full tab with plots on left, controls embedded in right panel via context stack.
FIXED: Proper initialization, time stepping, and UV projection.
"""

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
from datetime import datetime
from collections import defaultdict
from Ball_Tracking.ekf import KalmanFilter3D, EKF3DDrag, BallisticLSQ
from Ball_Tracking.graphics_objects import _mask_radius_from_plane_center
from Ball_Tracking.plane_wizard import _depth_to_points_decimate

# Predictor configuration
PREDICTOR_CONFIGS = {
	'LSQ': {
		'name': 'Least Squares',
		'color': (255, 0, 0),  # Red
		'enabled': True
	},
	'KF': {
		'name': 'Kalman Filter (No Drag)',
		'color': (0, 255, 0),  # Green
		'enabled': True
	},
	'KF-Drag': {
		'name': 'Kalman Filter (Linear Drag)',
		'color': (0, 0, 255),  # Blue
		'enabled': True
	},
	'EKF': {
		'name': 'Extended Kalman Filter',
		'color': (255, 165, 0),  # Orange
		'enabled': True
	}
}

# EKF/KF tuning parameters (matching DEADSHOT.py)
Q_POS = 1e-4
# Q_VEL = 0.05
# R_XYZ = (3e-4, 3e-4, 1.0e-3)
R_XYZ       = (1e-2, 1e-2, 3e-3) 
Q_VEL = 0.2
BETA_DRAG = 0.0355

# EKF tuning
EKF_DT = 1/90.0
Q_POS       = 1e-4

# If no-drag undershoots:
Q_VEL = 5e-2   # Increase - let velocity adapt faster
# If predictions are jittery:
Q_VEL = 1e-2   # Decrease - smoother predictions
R_XYZ       = (3e-4, 3e-4, 3e-3) 
#If filter is too slow to respond:
R_XYZ = (1e-4, 1e-4, 5e-4)  # Trust measurements more
#If filter is too jittery:
# R_XYZ = (5e-4, 5e-4, 2e-3)  # Trust measurements less

GATE_ALPHA  = None 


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
		
		# Scatter plots for each predictor
		self.predictor_scatters = {}
		self.predictor_lines = {}
		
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
					print('Checked')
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
		"""Draw the current ball position on UV plot."""
		if not hasattr(self.wizard, 'cur_idx'):
			return
		
		idx = self.wizard.cur_idx
		if idx < 0 or idx >= len(self.wizard.data.meta):
			return
		
		meta = self.wizard.data.meta[idx]

		# Get ball state
		if hasattr(self.wizard, '_ball_state_world'):
			p_world, r_m, is_meas = self.wizard._ball_state_world(idx)
		else:
			# Fallback to meas_xyz
			meas_xyz = meta.get('meas_xyz')
			if meas_xyz:
				p_world = np.array(meas_xyz)
				is_meas = True
			else:
				p_world = None
				is_meas = False
		
		if p_world is None:
			# Clear marker if no ball
			if hasattr(self, 'current_ball_marker'):
				self.current_ball_marker.clear()
		else:
		
			# Convert to UV coordinates
			uv = self._world_to_uv(p_world)
			if uv is None:
				return
			
			# Create or update ball marker
			if not hasattr(self, 'current_ball_marker'):
				self.current_ball_marker = pg.ScatterPlotItem(
					size=12,
					pen=pg.mkPen('y', width=0),
					brush=pg.mkBrush(255, 255, 255, 150),
					symbol='o'
				)
				self.plane_plot.addItem(self.current_ball_marker)
			
			self.current_ball_marker.setData([uv[0]], [uv[1]])

		depth_u16 = self.wizard.data.depth_frames[idx]
		intr  = self.wizard.data.intrinsics
		scale = float(self.wizard.data.depth_scale or 0.001)
		P = _depth_to_points_decimate(depth_u16, intr, scale, 3)

		pl = self.wizard.data.table_plane
		m8 = _mask_radius_from_plane_center(pl.p0, P, 2)
		P_w = P[m8]
		brushes = None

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
			self.plane_plot.disableAutoRange(pg.ViewBox.XYAxes)
		else:
			for it in (self.sp_uv):
				it.setData([], [])
	
	def _on_plane_clicked(self, event):
		"""Handle double-click on plane plot to set true intercept."""
		if event.double():
			# Get click position in data coordinates (UV)
			pos = self.plane_plot.plotItem.vb.mapSceneToView(event.scenePos())
			u, v = pos.x(), pos.y()
			
			self.true_intercept = np.array([u, v])
			
			# Update display in controls panel
			if hasattr(self, 'controls_panel'):
				self.controls_panel.intercept_display.setText(
					f"U: {u:.3f} m, V: {v:.3f} m"
				)
			
			# Update marker
			self.true_intercept_marker.setData([u], [v])
	
	def _on_predictor_toggled(self, pred_id, state):
		"""Handle predictor enable/disable."""
		PREDICTOR_CONFIGS[pred_id]['enabled'] = bool(state)
		
	def _on_viz_toggled(self, pred_id, state):
		"""Handle predictor visualization toggle."""
		visible = bool(state)
		
		# Update scatter plot visibility
		if pred_id in self.predictor_scatters:
			self.predictor_scatters[pred_id].setVisible(visible)
		
		if pred_id in self.predictor_lines:
			self.predictor_lines[pred_id].setVisible(visible)
			
		# Update distance curve visibility
		if pred_id in self.distance_curves:
			self.distance_curves[pred_id].setVisible(visible)
	
	def _clear_results(self):
		"""Clear all test results."""
		self.test_results.clear()
		self.predictors.clear()
		
		# Clear plots
		for scatter in self.predictor_scatters.values():
			scatter.clear()
		for line in self.predictor_lines.values():
			line.clear()
		for curve in self.distance_curves.values():
			curve.clear()
		
		if hasattr(self, 'controls_panel'):
			self.controls_panel.summary_text.clear()
			self.controls_panel.progress_bar.setValue(0)
			self.controls_panel.progress_bar.setVisible(False)
		
		print("Results cleared")
	
	def _initialize_predictors(self):
		self.predictors.clear()
		
		# Get gravity vector from plane normal
		if self.wizard and self.wizard.data and self.wizard.data.table_plane:
			plane = self.wizard.data.table_plane
			n = np.array(plane.n, float)
			n /= (np.linalg.norm(n) + 1e-12)
			g_vec = -9.81 * n  # Gravity opposite to normal
			print(f"Gravity vector: {g_vec}")
		else:
			g_vec = np.array([0.0, -9.81, 0.0], float)
			print("Warning: Using default gravity (no plane)")
		
		# LSQ
		if PREDICTOR_CONFIGS['LSQ']['enabled']:
			self.predictors['LSQ'] = BallisticLSQ(g=g_vec, R_xyz=R_XYZ)
		
		# KF (No drag)
		if PREDICTOR_CONFIGS['KF']['enabled']:
			self.predictors['KF'] = KalmanFilter3D(g=g_vec, gamma=0.0, Q_pos=Q_POS, Q_vel=Q_VEL, R_xyz=R_XYZ)
		
		# KF-Drag (Linear drag)
		if PREDICTOR_CONFIGS['KF-Drag']['enabled']:
			gamma = 0.8  # Linear drag coefficient
			self.predictors['KF-Drag'] = KalmanFilter3D(g=g_vec, gamma=gamma, Q_pos=Q_POS, Q_vel=Q_VEL, R_xyz=R_XYZ)
		
		# EKF (Quadratic drag)
		if PREDICTOR_CONFIGS['EKF']['enabled']:
			BETA_DRAG = 0.1
			self.predictors['EKF'] = EKF3DDrag(g=g_vec, beta_drag=BETA_DRAG, Q_pos=Q_POS, Q_vel=Q_VEL, R_xyz=R_XYZ)
		
		print(f"Initialized {len(self.predictors)} predictors: {list(self.predictors.keys())}")
	
	def _run_test(self):
		"""Run the predictor test on loaded data."""
		if self.true_intercept is None:
			QtWidgets.QMessageBox.warning(
				self, "No True Intercept",
				"Please set the true interception point by double-clicking on the UV plane plot."
			)
			return
		
		# Check if data is loaded
		if not self.wizard.data or not self.wizard.data.meta:
			QtWidgets.QMessageBox.warning(
				self, "No Data",
				"Please load a session with detection data first."
			)
			return
		
		# Initialize predictors
		self._initialize_predictors()
		
		if not self.predictors:
			QtWidgets.QMessageBox.warning(
				self, "No Predictors",
				"Please enable at least one predictor."
			)
			return
		
		# Clear previous results
		self.test_results.clear()
		
		# Disable run button during test
		if hasattr(self, 'controls_panel'):
			self.controls_panel.run_btn.setEnabled(False)
			self.controls_panel.progress_bar.setVisible(True)
			self.controls_panel.progress_bar.setValue(0)
		
		# Run test
		QtCore.QTimer.singleShot(100, self._execute_test)
	
	def _execute_test(self):
		"""Execute the test by feeding detections to predictors."""
		meta_list = self.wizard.data.meta
		
		# Determine initialization mode
		init_immediately = True
		if hasattr(self, 'controls_panel') and hasattr(self.controls_panel, 'chk_init_mode'):
			init_immediately = self.controls_panel.chk_init_mode.isChecked()
		
		# Extract detections with timestamps and states
		detections = []
		tracking_start_idx = None
		for i, meta in enumerate(meta_list):
			meas_xyz = meta.get('meas_xyz')
			timestamp = meta.get('timestamp')
			state = meta.get('state', 'IDLE')  # Get tracking state if available
			
			if meas_xyz is not None:
				detection_data = {
					'index': i,
					'frame_idx': i,  # Store the actual frame index
					'position': np.array(meas_xyz, dtype=float),
					'timestamp': timestamp if timestamp is not None else i * 0.0111,  # ~90 Hz
					'state': state
				}
				detections.append(detection_data)
				
				# Find the transition to TRACKING state
				if tracking_start_idx is None and state == 'TRACKING':
					tracking_start_idx = len(detections) - 1
		
		if len(detections) < 3:
			QtWidgets.QMessageBox.warning(
				self, "Insufficient Data",
				f"Need at least 3 detections, found {len(detections)}."
			)
			if hasattr(self, 'controls_panel'):
				self.controls_panel.run_btn.setEnabled(True)
				self.controls_panel.progress_bar.setVisible(False)
			return
		
		print(f"Running test with {len(detections)} detections")
		print(f"Time range: {detections[0]['timestamp']:.3f} to {detections[-1]['timestamp']:.3f}")
		
		# Determine initialization point
		if init_immediately or tracking_start_idx is None:
			# Initialize with first 3 detections
			init_start = 0
			init_count = min(3, len(detections))
			print(f"Initializing immediately with first {init_count} detections")
		else:
			# Initialize when TRACKING starts
			init_start = tracking_start_idx
			init_count = min(3, len(detections) - tracking_start_idx)
			print(f"Initializing at TRACKING transition (detection {tracking_start_idx}, frame {detections[tracking_start_idx]['frame_idx']})")
		
		# Initialize all predictors
		init_obs = [(detections[i]['timestamp'], detections[i]['position']) 
					for i in range(init_start, init_start + init_count)]
		for pred_id, predictor in self.predictors.items():
			predictor.initialize(init_obs)
			print(f"{pred_id} initialized with {len(init_obs)} observations")
		
		# Process remaining detections
		total = len(detections)
		for iteration in range(init_start + init_count, total):
			det = detections[iteration]
			pos = det['position']
			t = det['timestamp']
			frame_idx = det['frame_idx']  # Use actual frame index
			
			# Update each predictor
			for pred_id, predictor in self.predictors.items():
				# Predict to current time
				predictor.predict(t_abs=t)
				
				# Update with measurement
				predictor.update_xyz(pos, t_abs=t)
				
				# Get interception prediction
				intercept_point_world = self._get_intercept_prediction(predictor, pred_id)
				
				if intercept_point_world is not None:
					# Convert to UV coordinates
					intercept_uv = self._world_to_uv(intercept_point_world)
					
					if intercept_uv is not None:
						# Calculate distance from true intercept (in UV space)
						distance = np.linalg.norm(intercept_uv - self.true_intercept)
						
						# Store result with FRAME index, not iteration
						self.test_results[pred_id].append({
							'iteration': iteration,
							'frame_idx': frame_idx,  # Store frame index for scrubber sync
							'point_uv': intercept_uv.copy(),
							'point_world': intercept_point_world.copy(),
							'distance': distance
						})
			
			# Update progress
			if hasattr(self, 'controls_panel'):
				progress = int((iteration + 1) / total * 100)
				self.controls_panel.progress_bar.setValue(progress)
				QtWidgets.QApplication.processEvents()
		
		# Update visualizations
		self._update_plots()
		self._update_summary()
		
		# Re-enable controls
		if hasattr(self, 'controls_panel'):
			self.controls_panel.run_btn.setEnabled(True)
			self.controls_panel.progress_bar.setVisible(False)
		
		print("Test complete")
	
	def _get_intercept_prediction(self, predictor, pred_id):
		"""Get intercept prediction from a predictor instance (in world coordinates)."""
		if not self.wizard or not self.wizard.data or not self.wizard.data.table_plane:
			return None
		
		plane = self.wizard.data.table_plane
		n = np.array(plane.n, float)
		n /= np.linalg.norm(n)
		d = -np.dot(n, plane.p0)  # Plane equation: n·x + d = 0
		
		try:
			# Use the proper plane intercept method
			if hasattr(predictor, 'predict_intercept_with_plane'):
				result = predictor.predict_intercept_with_plane(n, d, t_max=2.0, step=0.01)
				if result is not None:
					t_hit, p_hit = result
					if p_hit is not None:
						return np.array(p_hit[:3])  # [x, y, z] in world coords
			
			# Fallback: use current state projected to plane
			if hasattr(predictor, 'x'):
				state = predictor.x
				if len(state) >= 3:
					p = state[:3]
					# Project to plane along normal
					dist_to_plane = np.dot(n, p) + d
					p_on_plane = p - dist_to_plane * n
					return p_on_plane
					
		except Exception as e:
			print(f"Error getting intercept from {pred_id}: {e}")
		
		return None
	
	def _update_plots(self):
		"""Update all plots with test results, filtered by current scrub index."""
		# Get current scrub index if available
		current_idx = None
		if hasattr(self.wizard, 'cur_idx'):
			current_idx = self.wizard.cur_idx
		
		for pred_id, results in self.test_results.items():
			if not results:
				continue
			
			# Filter results up to current FRAME index (not iteration)
			if current_idx is not None:
				filtered_results = [r for r in results if r['frame_idx'] <= current_idx]
			else:
				filtered_results = results
			
			if not filtered_results:
				# Clear the plots for this predictor
				self.predictor_scatters[pred_id].clear()
				self.predictor_lines[pred_id].clear()
				self.distance_curves[pred_id].clear()
				continue
			
			# Extract data (UV coordinates)
			points_uv = np.array([r['point_uv'] for r in filtered_results])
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
	
	def _update_summary(self):
		"""Update the results summary text."""
		if not hasattr(self, 'controls_panel'):
			return
		
		if not self.test_results:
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
		
		# Test controls
		control_group = QtWidgets.QGroupBox("Test Controls")
		control_layout = QtWidgets.QVBoxLayout(control_group)
		control_layout.setSpacing(6)
		
		# Initialization mode checkbox
		self.chk_init_mode = QtWidgets.QCheckBox("Initialize from first detection")
		self.chk_init_mode.setChecked(True)
		self.chk_init_mode.setToolTip(
			"When checked: Initialize predictors with first 3 detections\n"
			"When unchecked: Initialize when state transitions to TRACKING (matches real implementation)"
		)
		control_layout.addWidget(self.chk_init_mode)

		# Show ball
		self.chk_show_ball = QtWidgets.QCheckBox("Show Ball")
		self.chk_show_ball.setChecked(True)
		control_layout.addWidget(self.chk_show_ball)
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
		control_layout.addLayout(intercept_box)

		# Run button
		self.run_btn = QtWidgets.QPushButton("Run Test")
		self.run_btn.setStyleSheet("padding: 10px; font-weight: bold;")
		self.run_btn.clicked.connect(self.test_tab._run_test)
		control_layout.addWidget(self.run_btn)
		
		# Progress bar
		self.progress_bar = QtWidgets.QProgressBar()
		self.progress_bar.setVisible(False)
		control_layout.addWidget(self.progress_bar)
		
		# Clear button
		clear_btn = QtWidgets.QPushButton("Clear Results")
		clear_btn.clicked.connect(self.test_tab._clear_results)
		control_layout.addWidget(clear_btn)
		
		layout.addWidget(control_group)
		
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