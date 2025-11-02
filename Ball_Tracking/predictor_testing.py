"""
Predictor Testing Tab for Review Wizard
This module adds a testing suite for comparing different ball trajectory predictors.
"""

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
from datetime import datetime
from collections import defaultdict

# Predictor configuration
PREDICTOR_CONFIGS = {
    'LSQ': {
        'name': 'Least Squares',
        'color': (255, 0, 0),  # Red
        'enabled': True
    },
    'KF': {
        'name': 'Kalman Filter (Linear)',
        'color': (0, 255, 0),  # Green
        'enabled': True
    },
    'KF-Drag': {
        'name': 'Kalman Filter (Drag)',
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
EKF_DT = 1/90.0
Q_POS = 1e-4
Q_VEL = 3e-2
R_XYZ = (3e-4, 3e-4, 1.0e-3)
BETA_DRAG = 0.02

class PredictorTestTab(QtWidgets.QWidget):
	"""Tab for testing and comparing trajectory predictors."""
	
	def __init__(self, parent_wizard, parent=None):
		super().__init__(parent)
		self.wizard = parent_wizard
		
		# Test state
		self.is_running = False
		self.true_intercept = None  # User-set true interception point [x, y, z]
		self.test_results = defaultdict(list)  # predictor_name -> [(iteration, point, distance)]
		self.predictors = {}  # predictor_name -> predictor_instance
		
		# UI setup
		self._init_ui()
		
	def _init_ui(self):
		"""Initialize the UI layout."""
		main_layout = QtWidgets.QHBoxLayout(self)
		
		# Left panel - visualizations
		left_panel = self._create_left_panel()
		main_layout.addWidget(left_panel, stretch=3)
		
	def _create_left_panel(self):
		"""Create the left panel with plots."""
		widget = QtWidgets.QWidget()
		layout = QtWidgets.QVBoxLayout(widget)
		
		# XZ Plane heatmap
		heatmap_group = QtWidgets.QGroupBox("XZ Plane - Interception Points")
		heatmap_layout = QtWidgets.QVBoxLayout(heatmap_group)
		
		self.plane_plot = pg.PlotWidget()
		self.plane_plot.setAspectLocked(True)
		self.plane_plot.setLabel('bottom', 'X (m)')
		self.plane_plot.setLabel('left', 'Z (m)')
		self.plane_plot.setTitle('Double-click to set true interception point')
		self.plane_plot.showGrid(x=True, y=True, alpha=0.3)
		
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
		
		heatmap_layout.addWidget(self.plane_plot)
		layout.addWidget(heatmap_group, stretch=1)
		
		# Distance plot
		distance_group = QtWidgets.QGroupBox("Distance from True Intercept")
		distance_layout = QtWidgets.QVBoxLayout(distance_group)
		
		self.distance_plot = pg.PlotWidget()
		self.distance_plot.setLabel('bottom', 'Iteration')
		self.distance_plot.setLabel('left', 'Distance (m)')
		self.distance_plot.showGrid(x=True, y=True, alpha=0.3)
		self.distance_plot.addLegend()
		
		# Line plots for each predictor
		self.distance_curves = {}
		
		distance_layout.addWidget(self.distance_plot)
		layout.addWidget(distance_group, stretch=1)
		
		return widget
	
	def _on_plane_clicked(self, event):
		"""Handle double-click on plane plot to set true intercept."""
		if event.double():
			# Get click position in data coordinates
			pos = self.plane_plot.plotItem.vb.mapSceneToView(event.scenePos())
			x, z = pos.x(), pos.y()
			
			# Set Y to plane height (0 for table surface)
			y = 0.0
			
			self.true_intercept = np.array([x, y, z])
			
			
			
			# Update marker
			self.true_intercept_marker.setData([x], [z])
			
			print(f"True intercept set to: [{x:.3f}, {y:.3f}, {z:.3f}]")
	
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
			
		self.summary_text.clear()
		self.progress_bar.setValue(0)
		self.progress_bar.setVisible(False)
		
		print("Results cleared")
	
	def _initialize_predictors(self):
		"""Initialize predictor instances based on enabled checkboxes."""
		from Ball_Tracking.ekf import KalmanFilter3D, EKF3DDrag, BallisticLSQ
		
		self.predictors.clear()

		if self.wizard.data.table_plane is not None:
			n = np.asarray(self.wizard.data.table_plane.n, float).reshape(3)
			n /= (np.linalg.norm(n) + 1e-12)
			g_vec = -9.81 * n
			print("g_vec: ", g_vec)
		else:
			g_vec = np.asarray([0.0, 9.81, 0.0], float) 
		
		# LSQ
		if PREDICTOR_CONFIGS['LSQ']['enabled']:
			self.predictors['LSQ'] = BallisticLSQ(g=g_vec, R_xyz=R_XYZ)
		
		# KF (Linear, no drag)
		if PREDICTOR_CONFIGS['KF']['enabled']:
			self.predictors['KF'] =  KalmanFilter3D(g=g_vec, gamma=0.0, Q_pos=Q_POS, Q_vel=Q_VEL, R_xyz=R_XYZ)
		
		# KF-Drag
		if PREDICTOR_CONFIGS['KF-Drag']['enabled']:
			gamma = 0.5
			self.predictors['KF-Drag'] = KalmanFilter3D(g=g_vec, gamma=gamma, Q_pos=Q_POS, Q_vel=Q_VEL, R_xyz=R_XYZ)
		
		# EKF (Quadratic drag)
		if PREDICTOR_CONFIGS['EKF']['enabled']:
			self.predictors['EKF'] = EKF3DDrag(g=g_vec, beta_drag=BETA_DRAG, Q_pos=Q_POS, Q_vel=Q_VEL, R_xyz=R_XYZ)
		
		print(f"Initialized {len(self.predictors)} predictors: {list(self.predictors.keys())}")
	
	def _setup_plot_items(self):
		"""Setup scatter and line plot items for each predictor."""
		# Clear existing
		for item in list(self.predictor_scatters.values()) + list(self.predictor_lines.values()):
			self.plane_plot.removeItem(item)
		for curve in self.distance_curves.values():
			self.distance_plot.removeItem(curve)
			
		self.predictor_scatters.clear()
		self.predictor_lines.clear()
		self.distance_curves.clear()
		
		# Create new items
		for pred_id in self.predictors.keys():
			config = PREDICTOR_CONFIGS[pred_id]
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
			
			# Distance curve
			curve = self.distance_plot.plot(
				pen=pg.mkPen(color, width=2),
				name=config['name']
			)
			self.distance_curves[pred_id] = curve
	
	def _run_test(self):
		"""Run the predictor test on loaded data."""
		if self.true_intercept is None:
			QtWidgets.QMessageBox.warning(
				self, "No True Intercept",
				"Please set the true interception point by double-clicking on the plane plot."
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
		
		# Setup plot items
		self._setup_plot_items()
		
		# Clear previous results
		self.test_results.clear()
		
		# Disable run button during test
		self.run_btn.setEnabled(False)
		self.progress_bar.setVisible(True)
		self.progress_bar.setValue(0)
		
		# Run test
		QtCore.QTimer.singleShot(100, self._execute_test)
	
	def _execute_test(self):
		"""Execute the test by feeding detections to predictors."""
		meta_list = self.wizard.data.meta
		
		# Extract detections with timestamps
		detections = []
		for i, meta in enumerate(meta_list):
			meas_xyz = meta.get('meas_xyz')
			if meas_xyz is not None:
				detections.append({
					'index': i,
					'position': np.array(meas_xyz, dtype=float),
					'timestamp': meta.get('timestamp', i * EKF_DT)
				})
		
		if len(detections) < 3:
			QtWidgets.QMessageBox.warning(
				self, "Insufficient Data",
				f"Need at least 3 detections, found {len(detections)}."
			)
			self.run_btn.setEnabled(True)
			self.progress_bar.setVisible(False)
			return
		
		print(f"Running test with {len(detections)} detections")
		
		# Process detections
		total = len(detections)
		for iteration, det in enumerate(detections):
			pos = det['position']
			
			# Update each predictor
			for pred_id, predictor in self.predictors.items():
				# Feed measurement
				if hasattr(predictor, 'update'):
					predictor.update(pos)
				elif hasattr(predictor, 'add_measurement'):
					predictor.add_measurement(pos)
				
				# Get interception prediction
				intercept_point = self._get_intercept_prediction(predictor, pred_id)
				
				if intercept_point is not None:
					# Calculate distance from true intercept
					distance = np.linalg.norm(intercept_point - self.true_intercept)
					
					# Store result
					self.test_results[pred_id].append({
						'iteration': iteration,
						'point': intercept_point.copy(),
						'distance': distance
					})
			
			# Update progress
			progress = int((iteration + 1) / total * 100)
			self.progress_bar.setValue(progress)
			QtWidgets.QApplication.processEvents()
		
		# Update visualizations
		self._update_plots()
		self._update_summary()
		
		# Re-enable controls
		self.run_btn.setEnabled(True)
		self.progress_bar.setVisible(False)
		
		print("Test complete")
	
	def _get_intercept_prediction(self, predictor, pred_id):
		"""Get intercept prediction from a predictor instance."""
		plane_y = 0.0  # Table plane at y=0
		
		try:
			# For LSQ
			if pred_id == 'LSQ':
				if hasattr(predictor, 'predict_trajectory'):
					traj = predictor.predict_trajectory(t_max=2.0, dt=0.01)
					if traj is not None and len(traj) > 0:
						# Find first point at or below plane
						for pt in traj:
							if pt[1] <= plane_y:
								return pt
						# If no intersection, return last point
						return traj[-1]
				return None
			
			# For KF/EKF
			if hasattr(predictor, 'predict_intercept'):
				intercept = predictor.predict_intercept(plane_y=plane_y)
				if intercept is not None:
					return np.array(intercept[:3])  # [x, y, z]
			
			# Fallback: use current state
			if hasattr(predictor, 'x'):
				state = predictor.x
				if len(state) >= 3:
					return np.array([state[0], state[1], state[2]])
					
		except Exception as e:
			print(f"Error getting intercept from {pred_id}: {e}")
		
		return None
	
	def _update_plots(self):
		"""Update all plots with test results."""
		for pred_id, results in self.test_results.items():
			if not results:
				continue
				
			# Extract data
			points = np.array([r['point'] for r in results])
			iterations = np.array([r['iteration'] for r in results])
			distances = np.array([r['distance'] for r in results])
			
			# Update XZ plane scatter
			x_coords = points[:, 0]
			z_coords = points[:, 2]
			
			# Create fading alpha values
			alphas = np.linspace(0.3, 1.0, len(points))
			
			self.predictor_scatters[pred_id].setData(
				x_coords, z_coords,
				brush=[pg.mkBrush(*PREDICTOR_CONFIGS[pred_id]['color'], int(a * 255)) 
					for a in alphas]
			)
			
			# Update line
			self.predictor_lines[pred_id].setData(x_coords, z_coords)
			
			# Update distance plot
			self.distance_curves[pred_id].setData(iterations, distances)
		
		# Draw plane boundaries if available
		self._draw_plane_boundary()
	
	def _draw_plane_boundary(self):
		"""Draw the table plane boundary on XZ plot."""
		if self.wizard.data.table_plane is None:
			return
		
		plane = self.wizard.data.table_plane
		
		# Get plane corners in world coordinates
		if hasattr(plane, 'width_m') and hasattr(plane, 'length_m'):
			w = plane.width_m
			l = plane.length_m
			
			# Create rectangle
			corners_local = np.array([
				[-w/2, 0, -l/2],
				[w/2, 0, -l/2],
				[w/2, 0, l/2],
				[-w/2, 0, l/2],
				[-w/2, 0, -l/2]  # Close the loop
			])
			
			# Transform to world coordinates
			R = np.eye(3)
			if hasattr(plane, 'R_w'):
				R = plane.R_w.T
			elif hasattr(plane, 'u') and hasattr(plane, 'v') and hasattr(plane, 'n'):
				u = np.array(plane.u)
				v = np.array(plane.v)
				n = np.array(plane.n)
				R = np.column_stack([u, n, v])
			
			corners_world = corners_local @ R + plane.p0
			
			# Draw boundary
			if not hasattr(self, 'plane_boundary'):
				self.plane_boundary = self.plane_plot.plot(
					pen=pg.mkPen('w', width=2, style=QtCore.Qt.DashLine)
				)
			
			self.plane_boundary.setData(corners_world[:, 0], corners_world[:, 2])
	
	def _update_summary(self):
		"""Update the results summary text."""
		if not self.test_results:
			self.summary_text.setPlainText("No results yet.")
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
			min_iteration = distances.index(min_dist) + 1
			
			summary += f"{PREDICTOR_CONFIGS[pred_id]['name']}:\n"
			summary += f"  Final Distance: {final_dist:.4f} m\n"
			summary += f"  Mean Distance: {mean_dist:.4f} m\n"
			summary += f"  Best Distance: {min_dist:.4f} m (iter {min_iteration})\n"
			summary += f"  Total Iterations: {len(results)}\n\n"
		
		self.summary_text.setPlainText(summary)
	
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


class PredictorTestPanel(QtWidgets.QWidget):
    """Right panel for predictor testing controls."""
    
    def __init__(self, parent_wizard, parent=None):
        super().__init__(parent)
        self.wizard = parent_wizard
        
        # Test state
        self.is_running = False
        self.true_intercept = None  # User-set true interception point [x, y, z]
        self.test_results = defaultdict(list)  # predictor_name -> [(iteration, point, distance)]
        self.predictors = {}  # predictor_name -> predictor_instance
        
        # UI setup
        self._init_ui()
        
    def _init_ui(self):
        """Initialize the UI layout."""
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)
        
        # Header (keep existing style)
        header_layout = QtWidgets.QHBoxLayout()
        title = QtWidgets.QLabel("Predictor Test")
        title.setStyleSheet("font-weight: bold; font-size: 14px;")
        header_layout.addWidget(title)
        header_layout.addStretch()
        layout.addLayout(header_layout)
        
        # Predictor selection (replaces Display Options)
        selection_group = QtWidgets.QGroupBox("Predictor Selection")
        selection_layout = QtWidgets.QVBoxLayout(selection_group)
        selection_layout.setSpacing(4)
        
        self.predictor_checkboxes = {}
        self.viz_checkboxes = {}
        
        for pred_id, config in PREDICTOR_CONFIGS.items():
            h_layout = QtWidgets.QHBoxLayout()
            
            # Enable checkbox
            enable_chk = QtWidgets.QCheckBox(config['name'])
            enable_chk.setChecked(config['enabled'])
            enable_chk.stateChanged.connect(lambda state, pid=pred_id: self._on_predictor_toggled(pid, state))
            self.predictor_checkboxes[pred_id] = enable_chk
            h_layout.addWidget(enable_chk)
            
            h_layout.addStretch()
            
            # Visualize checkbox
            viz_chk = QtWidgets.QCheckBox("Show")
            viz_chk.setChecked(True)
            viz_chk.stateChanged.connect(lambda state, pid=pred_id: self._on_viz_toggled(pid, state))
            self.viz_checkboxes[pred_id] = viz_chk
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
        
        # True intercept display
        intercept_label = QtWidgets.QLabel("True Intercept Point:")
        intercept_label.setStyleSheet("font-weight: bold;")
        control_layout.addWidget(intercept_label)
        
        self.intercept_display = QtWidgets.QLabel("Not set\n(double-click on XZ plane)")
        self.intercept_display.setWordWrap(True)
        self.intercept_display.setStyleSheet("padding: 5px; background: #2a2a2a; border-radius: 3px;")
        control_layout.addWidget(self.intercept_display)
        
        # Run button
        self.run_btn = QtWidgets.QPushButton("Run Test")
        self.run_btn.setStyleSheet("padding: 10px; font-weight: bold;")
        self.run_btn.clicked.connect(self._run_test)
        control_layout.addWidget(self.run_btn)
        
        # Progress bar
        self.progress_bar = QtWidgets.QProgressBar()
        self.progress_bar.setVisible(False)
        control_layout.addWidget(self.progress_bar)
        
        # Clear button
        clear_btn = QtWidgets.QPushButton("Clear Results")
        clear_btn.clicked.connect(self._clear_results)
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
        save_btn.clicked.connect(self._save_plots)
        layout.addWidget(save_btn)
        
        layout.addStretch()
    
    def set_true_intercept(self, x, z):
        """Set true intercept from XZ plane coordinates."""
        y = 0.0  # Table plane at y=0
        self.true_intercept = np.array([x, y, z])
        
        # Update display
        self.intercept_display.setText(
            f"X: {x:.3f} m\nY: {y:.3f} m\nZ: {z:.3f} m"
        )
        
        print(f"True intercept set to: [{x:.3f}, {y:.3f}, {z:.3f}]")
    
    def _on_predictor_toggled(self, pred_id, state):
        """Handle predictor enable/disable."""
        PREDICTOR_CONFIGS[pred_id]['enabled'] = bool(state)
        
    def _on_viz_toggled(self, pred_id, state):
        """Handle predictor visualization toggle."""
        visible = bool(state)
        
        # Update visibility in main wizard plots
        if hasattr(self.wizard, 'predictor_scatters') and pred_id in self.wizard.predictor_scatters:
            self.wizard.predictor_scatters[pred_id].setVisible(visible)
        
        if hasattr(self.wizard, 'predictor_lines') and pred_id in self.wizard.predictor_lines:
            self.wizard.predictor_lines[pred_id].setVisible(visible)
            
        if hasattr(self.wizard, 'distance_curves') and pred_id in self.wizard.distance_curves:
            self.wizard.distance_curves[pred_id].setVisible(visible)
    
    def _clear_results(self):
        """Clear all test results."""
        self.test_results.clear()
        self.predictors.clear()
        
        # Clear plots in wizard
        if hasattr(self.wizard, '_clear_predictor_plots'):
            self.wizard._clear_predictor_plots()
            
        self.summary_text.clear()
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        
        print("Results cleared")
    
    def _initialize_predictors(self):
        """Initialize predictor instances based on enabled checkboxes."""
        try:
            from Ball_Tracking.ekf import KalmanFilter3D, EKF3DDrag, BallisticLSQ
        except ImportError:
            print("Warning: Could not import predictors from Ball_Tracking.ekf")
            return
        
        self.predictors.clear()

        if self.wizard.data.table_plane is not None:
            n = np.asarray(self.wizard.data.table_plane.n, float).reshape(3)
            n /= (np.linalg.norm(n) + 1e-12)
            g_vec = -9.81 * n
            print("g_vec: ", g_vec)
        else:
            g_vec = np.asarray([0.0, 9.81, 0.0], float) 
        
        # LSQ
        if PREDICTOR_CONFIGS['LSQ']['enabled']:
            self.predictors['LSQ'] = BallisticLSQ(g=g_vec, R_xyz=R_XYZ)
        
        # KF (Linear, no drag)
        if PREDICTOR_CONFIGS['KF']['enabled']:
            self.predictors['KF'] =  KalmanFilter3D(g=g_vec, gamma=0.0, Q_pos=Q_POS, Q_vel=Q_VEL, R_xyz=R_XYZ)
        
        # KF-Drag
        if PREDICTOR_CONFIGS['KF-Drag']['enabled']:
            gamma = 0.5
            self.predictors['KF-Drag'] = KalmanFilter3D(g=g_vec, gamma=gamma, Q_pos=Q_POS, Q_vel=Q_VEL, R_xyz=R_XYZ)
        
        # EKF (Quadratic drag)
        if PREDICTOR_CONFIGS['EKF']['enabled']:
            self.predictors['EKF'] = EKF3DDrag(g=g_vec, beta_drag=BETA_DRAG, Q_pos=Q_POS, Q_vel=Q_VEL, R_xyz=R_XYZ)
            
        print(f"Initialized {len(self.predictors)} predictors: {list(self.predictors.keys())}")
    
    def _run_test(self):
        """Run the predictor test on loaded data."""
        if self.true_intercept is None:
            QtWidgets.QMessageBox.warning(
                self, "No True Intercept",
                "Please set the true interception point by double-clicking on the XZ plane plot."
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
        
        # Setup plot items in wizard
        if hasattr(self.wizard, '_setup_predictor_plots'):
            self.wizard._setup_predictor_plots()
        
        # Clear previous results
        self.test_results.clear()
        
        # Disable run button during test
        self.run_btn.setEnabled(False)
        self.progress_bar.setVisible(True)
        self.progress_bar.setValue(0)
        
        # Run test
        QtCore.QTimer.singleShot(100, self._execute_test)
    
    def _execute_test(self):
        """Execute the test by feeding detections to predictors."""
        meta_list = self.wizard.data.meta
        
        # Extract detections with timestamps
        detections = []
        for i, meta in enumerate(meta_list):
            meas_xyz = meta.get('meas_xyz')
            if meas_xyz is not None:
                detections.append({
                    'index': i,
                    'position': np.array(meas_xyz, dtype=float),
                    'timestamp': meta.get('timestamp', i * EKF_DT)
                })
        
        if len(detections) < 3:
            QtWidgets.QMessageBox.warning(
                self, "Insufficient Data",
                f"Need at least 3 detections, found {len(detections)}."
            )
            self.run_btn.setEnabled(True)
            self.progress_bar.setVisible(False)
            return
        
        print(f"Running test with {len(detections)} detections")
        
        # Process detections
        total = len(detections)
        for iteration, det in enumerate(detections):
            pos = det['position']
            
            # Update each predictor
            for pred_id, predictor in self.predictors.items():
                # Feed measurement
                if hasattr(predictor, 'update'):
                    predictor.update(pos)
                elif hasattr(predictor, 'add_measurement'):
                    predictor.add_measurement(pos)
                
                # Get interception prediction
                intercept_point = self._get_intercept_prediction(predictor, pred_id)
                
                if intercept_point is not None:
                    # Calculate distance from true intercept
                    distance = np.linalg.norm(intercept_point - self.true_intercept)
                    
                    # Store result
                    self.test_results[pred_id].append({
                        'iteration': iteration,
                        'point': intercept_point.copy(),
                        'distance': distance
                    })
            
            # Update progress
            progress = int((iteration + 1) / total * 100)
            self.progress_bar.setValue(progress)
            QtWidgets.QApplication.processEvents()
        
        # Update visualizations
        if hasattr(self.wizard, '_update_predictor_plots'):
            self.wizard._update_predictor_plots(self.test_results, self.true_intercept)
        
        self._update_summary()
        
        # Re-enable controls
        self.run_btn.setEnabled(True)
        self.progress_bar.setVisible(False)
        
        print("Test complete")
    
    def _get_intercept_prediction(self, predictor, pred_id):
        """Get intercept prediction from a predictor instance."""
        plane_y = 0.0  # Table plane at y=0
        
        try:
            # For LSQ
            if pred_id == 'LSQ':
                if hasattr(predictor, 'predict_trajectory'):
                    traj = predictor.predict_trajectory(t_max=2.0, dt=0.01)
                    if traj is not None and len(traj) > 0:
                        # Find first point at or below plane
                        for pt in traj:
                            if pt[1] <= plane_y:
                                return pt
                        # If no intersection, return last point
                        return traj[-1]
                return None
            
            # For KF/EKF
            if hasattr(predictor, 'predict_intercept'):
                intercept = predictor.predict_intercept(plane_y=plane_y)
                if intercept is not None:
                    return np.array(intercept[:3])  # [x, y, z]
            
            # Fallback: use current state
            if hasattr(predictor, 'x'):
                state = predictor.x
                if len(state) >= 3:
                    return np.array([state[0], state[1], state[2]])
                    
        except Exception as e:
            print(f"Error getting intercept from {pred_id}: {e}")
        
        return None
    
    def _update_summary(self):
        """Update the results summary text."""
        if not self.test_results:
            self.summary_text.setPlainText("No results yet.")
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
            min_iteration = distances.index(min_dist) + 1
            
            summary += f"{PREDICTOR_CONFIGS[pred_id]['name']}:\n"
            summary += f"  Final: {final_dist:.4f} m\n"
            summary += f"  Mean:  {mean_dist:.4f} m\n"
            summary += f"  Best:  {min_dist:.4f} m (iter {min_iteration})\n"
            summary += f"  Total: {len(results)}\n\n"
        
        self.summary_text.setPlainText(summary)
    
    def _save_plots(self):
        """Save plots as images."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Create captures directory
        import os
        os.makedirs("captures", exist_ok=True)
        
        # Export UV plot (XZ plane)
        if hasattr(self.wizard, 'plot_uv'):
            plane_path = f"captures/predictor_test_plane_{timestamp}.png"
            exporter = pg.exporters.ImageExporter(self.wizard.plot_uv.plotItem)
            exporter.parameters()['width'] = 1200
            exporter.export(plane_path)
            print(f"Saved plane plot: {plane_path}")
        
        # Export distance plot if we add one
        # dist_path = f"captures/predictor_test_distance_{timestamp}.png"
        
        QtWidgets.QMessageBox.information(
            self, "Plot Saved",
            f"XZ plane plot saved to captures/"
        )


def integrate_predictor_test_with_wizard(wizard):
    """
    Integrate predictor testing into ReviewWizard's existing layout.
    Call this after ReviewWizard.__init__() completes.
    """
    # Create predictor test panel
    wizard.predictor_panel = PredictorTestPanel(wizard)
    
    # Replace the placeholder in context_stack (index 1)
    if hasattr(wizard, 'context_stack'):
        wizard.context_stack.removeWidget(wizard.predictor_test_placeholder)
        wizard.predictor_test_placeholder.deleteLater()
        wizard.context_stack.insertWidget(1, wizard.predictor_panel)
    else:
        print("Warning: context_stack not found in wizard")
        return
    
    # Initialize predictor visualization on UV plot
    _setup_predictor_visualization(wizard)
    
    print("Predictor test panel integrated into right panel (UV tab)")


def _setup_predictor_visualization(wizard):
    """Setup predictor visualization items on the UV plot (XZ plane)."""
    
    # Add true intercept marker
    wizard.true_intercept_marker = pg.ScatterPlotItem(
        size=15, pen=pg.mkPen('w', width=2), 
        symbol='x', brush=None
    )
    wizard.plot_uv.addItem(wizard.true_intercept_marker)
    
    # Scatter plots and lines for each predictor
    wizard.predictor_scatters = {}
    wizard.predictor_lines = {}
    
    for pred_id, config in PREDICTOR_CONFIGS.items():
        r, g, b = config['color']
        color = (r, g, b, 180)
        
        # Scatter plot for points
        scatter = pg.ScatterPlotItem(
            size=8,
            pen=pg.mkPen(color, width=1),
            brush=pg.mkBrush(color)
        )
        wizard.plot_uv.addItem(scatter)
        wizard.predictor_scatters[pred_id] = scatter
        
        # Line connecting points
        line = pg.PlotDataItem(
            pen=pg.mkPen(color, width=2, style=QtCore.Qt.DashLine)
        )
        wizard.plot_uv.addItem(line)
        wizard.predictor_lines[pred_id] = line
    
    # Add methods to wizard for updating plots
    wizard._setup_predictor_plots = lambda: None  # Already done
    wizard._clear_predictor_plots = _make_clear_function(wizard)
    wizard._update_predictor_plots = _make_update_function(wizard)
    
    # Connect double-click handler to UV plot
    wizard.plot_uv.scene().sigMouseClicked.connect(
        lambda event: _on_uv_plot_clicked(wizard, event)
    )
    
    # Connect scrubber to show current detection
    if hasattr(wizard, 'scrub'):
        wizard.scrub.valueChanged.connect(lambda: _update_current_detection(wizard))


def _on_uv_plot_clicked(wizard, event):
    """Handle double-click on UV plot to set true intercept."""
    if event.double():
        # Get click position in data coordinates
        pos = wizard.plot_uv.plotItem.vb.mapSceneToView(event.scenePos())
        x, z = pos.x(), pos.y()
        
        # Set in predictor panel
        if hasattr(wizard, 'predictor_panel'):
            wizard.predictor_panel.set_true_intercept(x, z)
            
            # Update marker
            wizard.true_intercept_marker.setData([x], [z])


def _make_clear_function(wizard):
    """Create clear function for wizard."""
    def clear():
        for scatter in wizard.predictor_scatters.values():
            scatter.clear()
        for line in wizard.predictor_lines.values():
            line.clear()
    return clear


def _make_update_function(wizard):
    """Create update function for wizard."""
    def update(test_results, true_intercept):
        # Draw plane boundary
        _draw_plane_boundary(wizard)
        
        # Update true intercept marker
        if true_intercept is not None:
            wizard.true_intercept_marker.setData([true_intercept[0]], [true_intercept[2]])
        
        # Update predictor results
        for pred_id, results in test_results.items():
            if not results:
                continue
                
            # Extract data
            points = np.array([r['point'] for r in results])
            
            # Project to UV (XZ plane)
            x_coords = points[:, 0]
            z_coords = points[:, 2]
            
            # Create fading alpha values
            alphas = np.linspace(0.3, 1.0, len(points))
            
            wizard.predictor_scatters[pred_id].setData(
                x_coords, z_coords,
                brush=[pg.mkBrush(*PREDICTOR_CONFIGS[pred_id]['color'], int(a * 255)) 
                    for a in alphas]
            )
            
            # Update line
            wizard.predictor_lines[pred_id].setData(x_coords, z_coords)
    
    return update


def _draw_plane_boundary(wizard):
    """Draw the table plane boundary on UV plot."""
    if wizard.data.table_plane is None:
        return
    
    plane = wizard.data.table_plane
    
    # Get plane corners in world coordinates
    if hasattr(plane, 'width_m') and hasattr(plane, 'length_m'):
        w = plane.width_m
        l = plane.length_m
        
        # Create rectangle in local coordinates
        corners_local = np.array([
            [-w/2, 0, -l/2],
            [w/2, 0, -l/2],
            [w/2, 0, l/2],
            [-w/2, 0, l/2],
            [-w/2, 0, -l/2]  # Close the loop
        ])
        
        # Transform to world coordinates
        R = np.eye(3)
        if hasattr(plane, 'R_w'):
            R = plane.R_w.T
        elif hasattr(plane, 'u') and hasattr(plane, 'v') and hasattr(plane, 'n'):
            u = np.array(plane.u)
            v = np.array(plane.v)
            n = np.array(plane.n)
            R = np.column_stack([u, n, v])
        
        corners_world = corners_local @ R + plane.p0
        
        # Update or create plane boundary
        if not hasattr(wizard, 'plane_boundary_uv'):
            wizard.plane_boundary_uv = wizard.plot_uv.plot(
                pen=pg.mkPen('w', width=2, style=QtCore.Qt.DashLine)
            )
        
        wizard.plane_boundary_uv.setData(corners_world[:, 0], corners_world[:, 2])


def _update_current_detection(wizard):
    """Update the current detection point on scrubbing."""
    if not wizard.data or not wizard.data.meta:
        return
    
    idx = wizard.scrub.value()
    if idx >= len(wizard.data.meta):
        return
    
    meta = wizard.data.meta[idx]
    meas_xyz = meta.get('meas_xyz')
    
    if meas_xyz is not None:
        # Add a marker for current detection
        if not hasattr(wizard, 'current_detection_marker'):
            wizard.current_detection_marker = pg.ScatterPlotItem(
                size=12,
                pen=pg.mkPen('y', width=2),
                brush=pg.mkBrush(255, 255, 0, 150),
                symbol='o'
            )
            wizard.plot_uv.addItem(wizard.current_detection_marker)
        
        x, y, z = meas_xyz
        wizard.current_detection_marker.setData([x], [z])
    else:
        # Clear marker if no detection
        if hasattr(wizard, 'current_detection_marker'):
            wizard.current_detection_marker.clear()