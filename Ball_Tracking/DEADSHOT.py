# tracker_gui.py
# PyQt5 GUI that integrates RealSense + EKF(+drag) tracker
# IPC (ControlListener/InterceptPublisher) and Arduino serial
# ReviewCapture (pre/post ring buffer with mp4 + meta.json)

from copy import deepcopy
import sys, os, time, json, math, threading
import subprocess, pathlib
from dataclasses import dataclass
from collections import deque
import numpy as np
import cv2
from PyQt5 import QtCore, QtGui, QtWidgets
import pyrealsense2 as rs
import pyqtgraph as pg
from PyQt5 import QtMultimedia

from Ball_Tracking.calibration_wizard import CalibrationWizard
from Ball_Tracking.ekf import KalmanFilter3D, EKF3DDrag, BallisticLSQ, SimpleBallisticPolyfit
from Ball_Tracking.review_wizard import ReviewWizard, ReviewCapture
from Ball_Tracking.plane_wizard import PlaneSetupWizard, TablePlane
from Ball_Tracking.graphics_objects import AspectImageView, BackgroundLogo, CollapsibleCard, RangeSlider, _apply_overlays, _apply_rotation, _as_np, _compute_cloud, _hstack_same_height, _map_px_for_display, _valid_frame, apply_dark_theme, make_card, bgr_np_to_qimage, _roi_colouring, qimage_to_bgr_np
from Ball_Tracking.plane_math import _apply_axis_flips, _roi_mask_extended_h, _roi_mask_points_world, backproject_px_to_cam, depth_px_to_world, overlay_plane_and_roi_on_bgr, overlay_plane_and_roi_on_bgr_po, colourise_depth, plane_poly_px_from_overlay, project_points_px, roi_mask_points_world
from Communications.ipc import ControlListener, InterceptPublisher, UiStatusPublisher
from Communications.gantry_comm import Gantry

# =========================== CONFIG ===========================
SEND_TO_ARDUINO_DEFAULT = False
SERIAL_PORT = "COM3"
SERIAL_BAUD = 115200

# Detection
DEPTH_TOLERANCE_MM = 15
INIT_MIN_RADIUS_PX = 5
INIT_SEARCH_CIRCLE_PX = 70
SEARCH_RADIUS_PX = 30

PINGPONG_RADIUS_MM = 20.0  # 40mm diameter

# IPC rate limit - OPtimisED FOR SPARSE UPDATES
IPC_MIN_PERIOD_S = 0.05  # 20Hz max during descent (was 30Hz always)
DESCENT_SEND_INTERVAL_S = 0.1  # Send every 100ms during descent for smooth tracking
POSTBUFFER_SEC = 0.5

REVIEW_OUT_DIR = "captures"
B_LOGO_PATH  = "Assets/BULLSEYE.png"
W_LOGO_PATH  = "Assets/BULLSEYE_W.png"
FAST_IM = "Assets/FAST_MODE.png"
SEARCH_IM = "Assets/SEARCHING.png"
PLANE_W = "Assets/PLANE_W.png"
PLAY_W = "Assets/PLAY_W.png"
ARM_W = "Assets/ARM_W.png"
GANTRY_W = "Assets/GANTRY_W.png"
WIZARD_W = "Assets/WIZARD_W.png"

_PREDICTOR_CONFIGS = {}
_PRED_KEY_MAP = {
    "lsq": "LSQ",
    "polyfit": "PolyFit",
    "kf_nodrag": "KF",
    "kf_linear": "KF",
    "ekf_quadratic": "EKF",
}

def _load_predictor_configs():
	"""Load predictor_hyperparameters.json and seed global gating from LSQ."""
	global _PREDICTOR_CONFIGS, GATE_ALPHA
	cfg_path = os.path.join(os.path.dirname(__file__), "predictor_hyperparameters.json")
	try:
		with open(cfg_path, "r", encoding="utf-8") as f:
			_PREDICTOR_CONFIGS = json.load(f)
	except Exception as e:
		print(f"[PRED] Failed to load predictor_hyperparameters.json: {e}")
		_PREDICTOR_CONFIGS = {}

	# Optionally seed GATE_ALPHA from LSQ config
	try:
		lsq_params = _PREDICTOR_CONFIGS.get("LSQ", {}).get("params", {})
		ga = lsq_params.get("gate_alpha")
		if isinstance(ga, dict):
			ga_val = ga.get("value", ga.get("default"))
		else:
			ga_val = ga
		if ga_val is not None:
			GATE_ALPHA = float(ga_val)
	except Exception:
		pass


# ============================================================


# =================== Core tracking worker (QThread) ===============
class CameraWorker(QtCore.QThread):
	frame = QtCore.pyqtSignal(QtGui.QImage)     # live frame for display
	status = QtCore.pyqtSignal(str)             # status line
	arduino_status = QtCore.pyqtSignal(str) 
	event = QtCore.pyqtSignal(str)              # log events
	camera_ok = QtCore.pyqtSignal(bool)         # camera connection
	fast_ok = QtCore.pyqtSignal(bool)         	# fast connection
	rgb_for_wizard = QtCore.pyqtSignal(QtGui.QImage)
	cali_detection = QtCore.pyqtSignal(tuple)
	cali_visual = QtCore.pyqtSignal(QtGui.QImage)
	fast_status = QtCore.pyqtSignal(bool, bool, bool)

	def __init__(self, parent=None):
		super().__init__(parent)
		self._running = True

		# View mode
		self.req_depth = True
		self.req_rgb = False
		self.req_fast = False
		self.track = True

		# Reconfig trigger
		self._reconfig_requested = False

		# FPS tracking
		self._fps = 0.0
		self._last_tick = None
		self._fps_ema = None
		self._last_ts = None

		self.view_mode = "Depth"
		self.fast_mode = False
		self.enable_record = False

		self.depth_to_disparity = None
		self.disparity_to_depth = None
		self.spatial = None
		self.temporal = None
		self.hole_fill = None
		self.rot_k = 0

		# Interest region controls
		self.roi_dict = {}

		# Plane setup
		self.search_box = None
		self._last_cloud = None
		self._cloud_lock = threading.Lock()
		self._cloud_stride = 4
		self._cloud_every = 3
		self._cloud_counter = 0
		self.pc = None
		self.enable_pointcloud = False
		self.display_hz = 25.0      # UI refresh cap (Hz)
		self._last_emit_ts = 0.0

		self.draw_roi = False
		self.draw_plane = True
		self.colour_by = 'Depth Band'

		self.plane = None
		self.depth_band = [0,10]
		self.target_mm = None
		self.tol_mm = 50

		# IPC / authority
		self.ctrl = ControlListener() if ControlListener else None
		self.itc_pub = InterceptPublisher() if InterceptPublisher else None
		self.last_pub_ts = 0.0

		# Arduino direct communication (mimics simulator setup)
		self.send_to_arduino = SEND_TO_ARDUINO_DEFAULT
		self.hw = None
		self.hw_port = SERIAL_PORT
		self.hw_baud = SERIAL_BAUD
		self._last_hw_tx = 0.0
		self._hw_min_period = 1.0 / 90.0  # 60Hz max send rate
		self._last_hw_cmd = None
		self._hw_initialised = False
		
		# Try to connect to Arduino if send_to_arduino is enabled
		if self.send_to_arduino:
			try:
				self._connect_arduino()
			except Exception as e:
				print(f"[HW] Initial Arduino connection failed: {e}")
		
		self.status_pub = UiStatusPublisher()

		# RealSense pipeline
		self.pipeline = None
		self.depth_scale = 0.001
		self.intrinsics = None
		self.color_intrinsics = None
		self.has_rgb = False

		# EKF & detection state
		self.detector_mode = "Standard"
		self.predictor_mode = "lsq"  # Options: "kf_linear", "kf_nodrag", "ekf_quadratic", "lsq"
		self.tracker = None
		self.tracker_observations = deque(maxlen=32)
		self.validated_detection = False
		self.tracker_initialised = False
		self.ball_centers_px = []
		self.trajectory_points = [] 
		self.intercepts = deque(maxlen=32)
		self.ball_depth_mm = 0.0
		self.calib_radius_px = None
		self.calib_depth_mm = None
		self.arduino_sync_ms = None
		self.arduino_sync_host_ts = None

		self.det_state = "IDLE"      	# "IDLE" | "PENDING" | "ASCENDING" | "APEX" | "DESCENDING" | "INTERCEPTED"
		self.hit_streak = 0          	# consecutive confirmed hits
		self.miss_streak = 0         	# consecutive misses (resets on hit)
		self.detect_started_t = 0.0  	# when we entered PENDING
		self.v_hist = deque(maxlen=16)
		self.pos_hist = deque(maxlen=16)  # keep a short trail for velocity/validation
		self.VALIDATION_MIN_HITS = 3      # require 3 consecutive hits to validate
		self.PENDING_TIMEOUT_S = 1.0      # if not validated within 1.0 s, reset
		self.LOSE_AFTER_MISSES = 30        # misses to drop TRACKING
		self.PENDING_MISS_LIMIT = 4       # misses to drop PENDING

		self.INTERCEPT_CONV_WINDOW = 5          # last N intercepts
		self.INTERCEPT_CONV_THRESH_MM = 10.0    # max spread (mm) to treat as converged

		# Load configs once at import
		_load_predictor_configs()

		# Adaptive search region parameters
		self.search_radius_base = 25      # Initial tight search radius (px)
		self.search_radius_current = 25   # Current search radius (grows on misses)
		self.search_radius_max = 100      # Maximum search radius
		self.search_radius_growth = 5    # Pixels to add per miss
		self.depth_tol_base = 100         # Fixed depth tolerance (mm)
		self.consecutive_misses = 0       # Track misses to grow search region
		
		# Flight phase timing constraints
		self.phase_start_time = {}        # Track when each phase started
		self.MAX_ASCENDING_TIME = 0.8     # Max time in ascending (seconds)
		self.MAX_APEX_TIME = 0.8          # Max time at apex (seconds)
		self.MAX_DESCENDING_TIME = 0.8    # Max time in descending (seconds)
		self.MIN_POSITION_CHANGE = 0.02   # Min movement in 0.2s (meters)
		self.last_position_check_time = 0.0
		self.last_position_check_xyz = None
		
		# Out-of-frame tracking
		self.ball_out_of_frame = False    # Flag when ball prediction is out of frame
		self.out_of_frame_pred_xyz = None # Last known predicted XYZ when out of frame
		self.do_blob_expansion = False

		# Review
		self.save_detection_debug = True
		self.review = None
		
		# --- Review pre/post buffers (±1s) ---
		self._prebuf = deque(maxlen=int(30)) 
		self._postroll_until = 0.0

		self.SEARCH_CARD = cv2.imread(SEARCH_IM)
		
		self.first_descent_sent = False
		self.last_descent_send_time = 0.0
		self.intercept_detected = False
		self.last_z_velocity = 0.0  # Track vertical velocity to detect apex
		self.consecutive_descent_frames = 0  # Count frames to confirm descent
		self.review_has_intercept = False

		# ----- Drop Test Mode -----
		self.calibration_mode = False
		self._last_cali_visual_ts = 0.0
		self._cali_visual_interval = 0.1 

		self.flip_swap_xy  = True   # button 1
		self.flip_invert_x = True   # button 2
		self.flip_invert_y = True   # button 3

		# --- I/O metrics & polling ---
		self._poll_timer = QtCore.QTimer(self)
		self._poll_timer.setInterval(50)  # 20 Hz
		self._poll_timer.timeout.connect(self._poll_arduino)
		self._poll_timer.start()

		self.arduino_stats = []
		self._last_q_ts = 0.0
		self._io_rate_ts = time.time()
		self._tx_since = 0
		self._rx_since = 0
		self._io_tx_rate = 0.0
		self._io_rx_rate = 0.0
		self._last_q_latency_ms = None

		# History of all recent detections (pending + tracking)
		self._meas_history = deque(maxlen=20)
		self._backfill_done = False
		self._backfill_force_intercept_send = False
		self.PENDING_BACKFILL_MAX_LOOKBACK_S = 0.5   
		self.PENDING_BACKFILL_MAX_ERR_M      = 0.2

	# ---------- Public setters from UI ----------

	def set_send_arduino(self, port_in=None, baud_in=None):
		"""Toggle Arduino direct communication"""
		self.send_to_arduino = True
		
		if self.send_to_arduino:
			# Connect to Arduino
			try:
				self._connect_arduino(port_in, baud_in)
			except Exception as e:
				print(f"[HW] Connection failed: {e}")
				self.send_to_arduino = False
		else:
			# Disconnect from Arduino
			self._disconnect_arduino()
		
		self.update_sim_ui(self.flip_swap_xy, self.flip_invert_x, self.flip_invert_y)
	
	def _connect_arduino(self, port_in=None, baud_in=None):
		"""Connect to Arduino using Gantry communication class"""
		try:
			if self.hw and hasattr(self.hw, "close"):
				self.hw.close()
		except Exception:
			pass
		
		if port_in is not None and baud_in is not None:
			self.hw = Gantry(port=port_in, baud=baud_in)
			self.hw_port, self.hw_baud = port_in, baud_in  # keep fields in sync
		else:
			self.hw = Gantry(port=self.hw_port, baud=self.hw_baud)

		time.sleep(0.2)
		try:
			# Drain any existing output so we start from a clean state
			self.hw.poll_print(max_lines=50)
		except Exception:
			pass

		# Do a one-time init batch (mirrors Gantry Wizard)
		if not getattr(self, "_hw_initialized", False):
			for line in [
				f"P,MAX_V,{1200*0.6:.1f}",
				f"P,MAX_A,{2000:.1f}",
				f"P,MAX_X,{getattr(self.plane, 'width_m')*1000:.1f}",
				f"P,MAX_Y,{getattr(self.plane, 'length_m')*1000:.1f}",
				"P,ASSUME_C,1",
				f"P,SOFT_M,{20.0:.1f}",
				"P,ASSUME_C,1",
				"TS,0.0,0.0"
			]:
				self._hw_send(line, force=True)
				time.sleep(0.1)
			self._hw_initialized = True
		print(f"[HW] Connected to Arduino: {self.hw_port} @ {self.hw_baud}")
	
	def _disconnect_arduino(self):
		"""Hard-close the serial port and drop the wrapper so the SIM can connect."""
		try:
			# Try to stop any motion, but don't block on errors
			try:
				self._hw_send("X", force=True)
			except Exception:
				pass

			# Give the MCU a brief moment
			import time
			time.sleep(0.02)

			# Close Gantry wrapper
			try:
				if self.hw and hasattr(self.hw, "close"):
					self.hw.close()
			except Exception:
				pass

			# Defensively close underlying pyserial if exposed
			try:
				if self.hw and hasattr(self.hw, "serial") and getattr(self.hw.serial, "is_open", False):
					self.hw.serial.close()
			except Exception:
				pass

		finally:
			self.hw = None
			self.send_to_arduino = False  # Reset flag so reconnection works
			self._hw_initialized = False   # Reset initialization state
			self.update_sim_ui(self.flip_swap_xy, self.flip_invert_x, self.flip_invert_y)
			print("[HW] Disconnected from Arduino (port released)")

	def _poll_arduino(self):
		"""Non-blocking hardware poll at ~20 Hz: query pose and update I/O metrics."""
		now = time.time()

		if self.send_to_arduino and self.hw:
			try:
				lines = self.hw.poll_print(5)
			except Exception:
				lines = []

			for line in lines:
				if line.startswith("POS,"):
					self._rx_since += 1
				elif line.startswith("ACK_T,"):
					# print(line)
					self._rx_since += 1
					parts = line.split(",")
					if len(parts) >= 4:
						x_ack = float(parts[1])
						y_ack = float(parts[2])
						ack_ms = float(parts[3])
					
						# delta in milliseconds since sync
						delta_ms = ack_ms - self.arduino_sync_ms

						# (optional) handle millis() wrap-around on 32-bit Arduinos
						MAX_MILLIS = 2**32
						if delta_ms < -MAX_MILLIS/2:delta_ms += MAX_MILLIS
						elif delta_ms > MAX_MILLIS/2:delta_ms -= MAX_MILLIS

						# Approximate host time when Arduino sent this ACK_T
						t_arduino_host = self.arduino_sync_host_ts + (delta_ms / 1000.0)

						# If we stored send_ts for the last command, compute latency
						send_ts = getattr(self, "_last_hw_tx", None)
						if send_ts is not None:
							lat_ms = (t_arduino_host - send_ts) * 1000.0
							# self.event.emit(
							# 	f"[LATENCY] ACK_T for ({x_ack:.1f},{y_ack:.1f}) "
							# 	f"after {lat_ms:.1f} ms (Arduino time-mapped)"
							# )
							self.arduino_stats.append([x_ack, y_ack, ack_ms, lat_ms, send_ts, self.arduino_sync_ms, self.arduino_sync_host_ts])
						

				elif line.startswith("ACK_TS,"):
					# Here you can compute latency from send -> ACK
					self._rx_since += 1
					
					parts = line.split(",")
					if len(parts) >= 2:
						self.arduino_sync_ms = float(parts[1])
					
					if self.arduino_sync_ms is not None:
						self.arduino_sync_host_ts = time.time()
					
					print("Time SYNC Arduino: ", self.arduino_sync_ms, self.arduino_sync_host_ts)

		# 2) Update per-second I/O rates and UI label
		if (now - self._io_rate_ts) >= 1.0:
			dt = now - self._io_rate_ts
			self._io_tx_rate = self._tx_since / max(dt, 1e-3)
			self._io_rx_rate = self._rx_since / max(dt, 1e-3)
			self._io_rate_ts = now
			self._tx_since = 0
			self._rx_since = 0

			txt = f"HW I/O: TX {self._io_tx_rate:4.0f}/s  RX {self._io_rx_rate:4.0f}/s"
			# You can drop RT, or repurpose it later for intercept latency
			self.arduino_status.emit(txt)


	# in CameraWorker
	def _hw_send(self, cmd: str, force: bool = False):
		"""Send command to Arduino with a true fast path for intercepts."""
		if not self.hw:
			return

		is_intercept = cmd.startswith("T,") or cmd.startswith("U,")

		# For non-intercept commands we still dedupe; for intercepts we don't.
		if (not force) and (not is_intercept) and (cmd == self._last_hw_cmd):
			return

		try:
			# --- FAST PATH FOR GANTRY-LIKE DEVICES ---
			# Use Gantry internals if present
			if hasattr(self.hw, "_try_write_now") and hasattr(self.hw, "_enqueue") and hasattr(self.hw, "_tx_lo"):
				if is_intercept:
					# Direct write; if buffer is briefly full, enqueue as HI
					if not self.hw._try_write_now(cmd):
						# Hi priority, coalesced 'pose' channel, no dedupe
						self.hw._enqueue(cmd, priority="hi", tag="pose", dedupe=False)
				else:
					# Non-critical commands stay LO priority and can be deduped
					self.hw._enqueue(
						cmd if cmd.endswith("\n") else cmd + "\n",
						priority="lo",
						dedupe=not force
					)

			# --- GENERIC FALLBACK (e.g. SIM) ---
			elif hasattr(self.hw, "write"):
				line = cmd if cmd.endswith("\n") else cmd + "\n"
				self.hw.write(line.encode("ascii", "replace"))

			self._last_hw_cmd = cmd
			self._tx_since += 1

		except Exception as e:
			print(f"[HW] Send failed: {e}")

		
	def update_sim_ui(self, xy, x, y):

		self.flip_swap_xy  = xy
		self.flip_invert_x = x
		self.flip_invert_y = y

		if self.plane is not None:
			if not self.flip_swap_xy:
				output_w=self.plane.length_m*1000
				output_l=self.plane.width_m*1000
			else:
				output_l=self.plane.length_m*1000
				output_w=self.plane.width_m*1000

			self.status_pub.publish(
				send_to_arduino=self.send_to_arduino,
				mirror_mode=self.send_to_arduino,
				plane_w_mm=output_w, 
				plane_l_mm=output_l,
				flip_swap_xy=self.flip_swap_xy,
				flip_invert_x=self.flip_invert_x,
				flip_invert_y=self.flip_invert_y)
	
	def _should_send_intercept(self, now):
		"""
		Determine if we should send an intercept update based on flight phase
		"""
		# Don't send if already intercepted
		if self.intercept_detected:
			return False
		
		if len(self.intercepts) < self.INTERCEPT_CONV_WINDOW:
			return False

		recent = list(self.intercepts)[-self.INTERCEPT_CONV_WINDOW:]
		xs = np.array([r[0] for r in recent], dtype=float)
		ys = np.array([r[1] for r in recent], dtype=float)

		dx = xs.max() - xs.min()
		dy = ys.max() - ys.min()
		spread = math.hypot(dx, dy)

		if spread <= self.INTERCEPT_CONV_THRESH_MM and not self.first_descent_sent:
			self.first_descent_sent = True
			self.event.emit(f"Intercept converged (spread {spread:.1f}mm)")
			return True
		
		# Send at climax or descent
		if self.det_state not in ["DESCENDING", "CLIMAX"]:
			return False
		
		# Send first descent prediction immediately
		if not self.first_descent_sent:
			self.first_descent_sent = True
			return True
		
		# Then send at controlled intervals
		time_since_last = now - self.last_descent_send_time
		return time_since_last >= DESCENT_SEND_INTERVAL_S

	def _check_for_intercept(self, now):

		# Need a plane and at least 5 positions
		if self.plane is None or len(self.v_hist) < 5:
			return False

		# Last 5 positions in plane coordinates
		last_xyz = list(self.v_hist)[-5:]
		heights = []
		for xyz in last_xyz:
			plane_xyz = (xyz - self.plane.p0) @ self.plane.R_w
			heights.append(float(plane_xyz[1]))  # height above plane

		deltas = [heights[i + 1] - heights[i] for i in range(len(heights) - 1)]
		median_delta = float(np.median(deltas))
		current_height = heights[-1]
		current_xyz = last_xyz[-1]

		# Thresholds
		ASCENDING_THRESH   = 0.005   # 5 mm upward movement
		DESCENDING_THRESH  = -0.005  # 5 mm downward movement
		INTERCEPT_HEIGHT   = 0.05    # 50 mm above plane

		# Decide phase from height change
		if current_height <= INTERCEPT_HEIGHT:
			new_phase = "INTERCEPTED"
		elif median_delta > ASCENDING_THRESH:
			new_phase = "ASCENDING"
		elif median_delta < DESCENDING_THRESH:
			new_phase = "DESCENDING"
		else:
			new_phase = "CLIMAX"

		# One-way ordering
		phase_order = {
			"ASCENDING":   1,
			"CLIMAX":      2,
			"DESCENDING":  3,
			"INTERCEPTED": 4,
		}

		old_phase = self.det_state or "ASCENDING"

		if old_phase in phase_order and new_phase in phase_order:
			# Don't allow going "backwards"
			if phase_order[new_phase] < phase_order[old_phase]:
				new_phase = old_phase

		# Apply phase transition
		if new_phase != old_phase:
			self.phase_start_time[new_phase] = now
			self.det_state = new_phase
			# if self.debug_predictor:
			# 	self.event.emit(f"Phase: {old_phase} -> {new_phase}")
		else:
			# Ensure we have a start time for the current phase
			self.phase_start_time.setdefault(self.det_state, now)

		# --- Phase timing constraints ---
		if self.det_state == "ASCENDING":
			phase_duration = now - self.phase_start_time.get("ASCENDING", now)
			if phase_duration > self.MAX_ASCENDING_TIME:
				self.event.emit(f"Ascending timeout ({phase_duration:.2f}s)")
				return "TIMEOUT"

		elif self.det_state == "CLIMAX":
			phase_duration = now - self.phase_start_time.get("CLIMAX", now)
			if phase_duration > self.MAX_APEX_TIME:
				self.event.emit(f"Apex timeout ({phase_duration:.2f}s)")
				return "TIMEOUT"

		elif self.det_state == "DESCENDING":
			phase_duration = now - self.phase_start_time.get("DESCENDING", now)
			if phase_duration > self.MAX_DESCENDING_TIME:
				self.event.emit(f"Descending timeout ({phase_duration:.2f}s)")
				return "TIMEOUT"

		# --- Minimum movement check (every 0.2 s) ---
		if now - self.last_position_check_time > 0.2:
			if self.last_position_check_xyz is not None:
				movement = float(np.linalg.norm(current_xyz - self.last_position_check_xyz))
				if movement < self.MIN_POSITION_CHANGE:
					self.event.emit(f"Insufficient movement ({movement*1000:.1f}mm)")
					return "TIMEOUT"
			self.last_position_check_time = now
			self.last_position_check_xyz = current_xyz.copy()

		# --- Erratic transitions (optional) ---
		if len(self.phase_start_time) > 3:
			recent_times = sorted(self.phase_start_time.values(), reverse=True)[:3]
			if recent_times[0] - recent_times[2] < 0.15:
				self.event.emit("Erratic phase changes detected")
				return "TIMEOUT"

		# Final intercept check
		if self.det_state == "INTERCEPTED":
			return True

		return False


	# ---------- Main loop ----------
	def run(self):
		# initial open based on defaults
		ok = False
		if not self.req_fast and self._device_present():
			ok = self._open_camera(self.req_depth, self.req_rgb)
		self.camera_ok.emit(ok)

		while self._running:
			# Handle reconfig request
			if self._reconfig_requested:
				self._reconfig_requested = False
				try:
					if self.enable_record and self.review and self.review.active:
						self.review.stop_and_render()
				except Exception:
					pass
				self._close_camera()
				ok = self._open_camera(self.req_depth, self.req_rgb)
				self.camera_ok.emit(ok)
				if self.req_fast:
					self.frame.emit(bgr_np_to_qimage(cv2.imread(FAST_IM)))

			# authority = "LIVE" if (self.ctrl and self.ctrl.live_enabled) else "SIM"
			authority = "LIVE"
			
			if not ok:
				now = time.time()
				# backoff: retry every 2s
				next_try = getattr(self, "_next_reopen_ts", 0.0)
				if now >= next_try:
					# self.frame.emit(qimage_from_bgr(self.SEARCH_CARD))
					self.status.emit("Camera: DISCONNECTED")
					# try reopen
					ok = self._open_camera(self.req_depth, self.req_rgb)
					self.camera_ok.emit(ok)
					# set next retry time
					self._next_reopen_ts = now + 5.0
				time.sleep(0.02)
				continue

			try:
				frames = self.pipeline.wait_for_frames(5000)
			except Exception:
				self.event.emit("Frame grab timeout.")
				ok = False
				self._close_camera()
				self.camera_ok.emit(False)
				continue

			depth_frame  = None
			colour_frame = None
			
			if self.req_fast:
				depth_frame = frames.get_depth_frame()
				if not _valid_frame(depth_frame):
					self.event.emit("Depth frame missing this cycle.")
					continue
				self.view_mode = "Fast"
			else:
				if self.req_depth:
					depth_frame = frames.get_depth_frame()
					if not _valid_frame(depth_frame):
						self.event.emit("Depth frame missing this cycle.")
						continue
				if self.req_rgb:
					colour_frame = frames.get_color_frame()
					if not _valid_frame(colour_frame):
						# colour often needs a cycle or two after restart
						self.event.emit("Color frame missing this cycle.")

				if self.req_depth and self.req_rgb: self.view_mode = "Both"
				if self.req_depth and not self.req_rgb: self.view_mode = "Depth"
				if not self.req_depth and self.req_rgb: self.view_mode = "RGB"

			# Apply RS filters with depth-to-disparity transform
			try:
				if self.depth_to_disparity is not None:
					depth_frame = self.depth_to_disparity.process(depth_frame)
					if self.spatial:
						depth_frame = self.spatial.process(depth_frame)
					if self.temporal:
						depth_frame = self.temporal.process(depth_frame)
					if self.disparity_to_depth:
						depth_frame = self.disparity_to_depth.process(depth_frame)
					if self.hole_fill:
						depth_frame = self.hole_fill.process(depth_frame)
			except Exception as e:
				self.event.emit(f"Filtering failed: {e}")
				continue 

			# Compose Frames
			if depth_frame is not None:
				show_bgr = None
				c_bgr = None
				po = self.plane
				ro = self.roi_dict
				cloud = self._last_cloud

				if self.view_mode == "Fast" or self.calibration_mode:
					depth_u16 = np.asanyarray(depth_frame.get_data())

				elif self.view_mode == "Depth":
					depth_u16 = _as_np(depth_frame)
					if depth_u16 is None:
						continue
					cloud = _compute_cloud(depth_frame, cloud, self.colour_by)
					d_img = _roi_colouring(depth_u16, self.intrinsics, cloud, po, self.colour_by, ro, self.depth_scale, self.target_mm, self.tol_mm, self.depth_band)
					d_bgr = _apply_overlays(d_img, self.intrinsics, po, self.draw_plane, self.draw_roi, ro)
					d_bgr = _apply_rotation(self.rot_k, d_bgr)
					show_bgr = d_bgr

				elif self.view_mode == "Both":
					depth_u16 = _as_np(depth_frame)
					if depth_u16 is None:
						continue

					# Depth side
					cloud = _compute_cloud(depth_frame, cloud, self.colour_by)
					d_img = _roi_colouring(depth_u16, self.intrinsics, cloud, po, self.colour_by, ro, self.depth_scale, self.target_mm, self.tol_mm, self.depth_band)
					d_bgr = _apply_overlays(d_img, self.intrinsics, po, self.draw_plane, self.draw_roi, ro)
					d_bgr = _apply_rotation(self.rot_k, d_bgr)

					# RGB side
					if _valid_frame(colour_frame):
						c_raw = _as_np(colour_frame)
						if c_raw is not None:
							c_tmp = _apply_overlays(c_raw, self.color_intrinsics, po, self.draw_plane, self.draw_roi, ro) \
									if self.color_intrinsics is not None else c_raw
							c_bgr = _apply_rotation(self.rot_k, c_tmp)

					# Compose (depth | rgb) if both exist
					show_bgr = _hstack_same_height(d_bgr, c_bgr)

				elif self.view_mode == "RGB" and _valid_frame(colour_frame):
					c_raw = _as_np(colour_frame)
					if c_raw is None:
						continue
					c_tmp = _apply_overlays(c_raw, self.color_intrinsics, po, self.draw_plane, self.draw_roi, ro) \
							if self.color_intrinsics is not None else c_raw
					c_bgr = _apply_rotation(self.rot_k, c_tmp)
					show_bgr = c_bgr
				
				base_h, base_w = depth_u16.shape

			# If RGB only, no tracking
			if self.view_mode != "RGB":
				# Point cloud
				if self.pc is not None and self.enable_pointcloud:
					self._cloud_counter = (self._cloud_counter + 1) % self._cloud_every
					if self._cloud_counter == 0:
						try:
							points = self.pc.calculate(depth_frame)
							v = np.asanyarray(points.get_vertices())
							xyz = np.asarray(v.tolist()).reshape(-1, 3)
							m = np.isfinite(xyz).all(axis=1) & (xyz[:,2] > 0)
							xyz = xyz[m][::self._cloud_stride]
							with self._cloud_lock:
								self._last_cloud = xyz
						except Exception:
							pass
					
					if colour_frame is not None:
						try:
							self.rgb_for_wizard.emit(bgr_np_to_qimage(_as_np(colour_frame)))
						except Exception as e:
							print(e)
							pass
				
				# Meta per-frame (for review)
				meta = {
					"ts": time.time(),
					"pred_px": None,
					"pred_depth": None,
					"meas_px": None,
					"meas_r": None,
					"meas_xyz": None,
					"meas_depth": None,
					"height": None,

					"intercept_t": None,
					"intercept_xyz": None,
					"sent_intercept": False,

					"tracker_state": None,
					"ekf_pred": None,
					"trajectory_px": None,
					"ball_out_of_frame": False,

					"state": None,
					"backfill_added": None,
					"backfill_reject": None,
					"phase_start_time": None,
					"_last_hw_tx": None,

					"debug": {} if self.save_detection_debug else None
				}

				debug_dict = {} if self.save_detection_debug else None

				if self.calibration_mode:
					now = time.time()
					self._global_detect(depth_u16=depth_u16)
					if now - self._last_cali_visual_ts >= self._cali_visual_interval:
						self._last_cali_visual_ts = now

						d_colored = colourise_depth(depth_u16, self.depth_scale)

						# Convert to QImage and emit
						qimg = bgr_np_to_qimage(d_colored)
						self.cali_visual.emit(qimg)
				
				elif self.track:
					# ---- STATE: IDLE ----
					if self.det_state == "IDLE":
						# Reset flight tracking when idle
						self.flight_phase = "NONE"
						self.first_descent_sent = False
						self.intercept_detected = False
						self.consecutive_descent_frames = 0
						self.phase_start_time.clear()
						self.arduino_stats.clear()
						
						# try to seed
						if self.save_detection_debug:
							debug_dict = {
								"depth_band": list(self.depth_band),
								"search_params": {
									"init_search_circle_px": INIT_SEARCH_CIRCLE_PX,
									"init_min_radius_px": INIT_MIN_RADIUS_PX
								}
							}

						seed, xyz_p = self._global_detect(depth_u16)
						if seed is not None:
							now = time.time()
							(cx, cy), r_px, depth_mm = seed
							self.calib_radius_px = int(r_px)
							self.ball_depth_mm   = float(depth_mm)
							self.calib_depth_mm  = float(depth_mm)
							self.pos_hist.clear()
							self.v_hist.clear()
							self.trajectory_points = []
							self.intercepts.clear()
							self.pos_hist.append((cx, cy))
							xyz_np = np.array(xyz_p, dtype=float, copy=True)
							self._meas_history.append((now, xyz_np))
							self.v_hist.append(xyz_np)

							# Enter PENDING (do NOT start recording yet)
							self.det_state = "PENDING"
							self.hit_streak = 1
							self.miss_streak = 0
							self.detect_started_t = time.time()

							# Visual cue only (no review.start here)
							meta["meas_px"] = (cx, cy)
							meta["meas_r"] = r_px
							meta["meas_xyz"] = xyz_p
							meta["meas_depth"] = depth_mm
							meta["debug"] = debug_dict 
							
					# ---- STATE: PENDING (build confidence + initialise EKF) ----
					elif self.det_state == "PENDING":
						# pixel-velocity prediction from last 2 positions
						pred = self.fallback_pixel_vel()

						# generous search/tolerance while pending
						debug_dict = {
							"prediction": pred,
							"pos_history": list(self.pos_hist[-1]),
							"ball_depth_mm": self.ball_depth_mm,
							"calib_radius_px": self.calib_radius_px,
							"stages":  []
						} if self.save_detection_debug else None
						
						# Refine this
						for i in range(1):
							stage_debug = {} if debug_dict is not None else None

							search_radius_px=40*(i+1) 
							depth_tol_mm=80*(i+1)
							cxy, depth_mm, exp_r, xyz_p = self._pending_detector(depth_u16, self.pos_hist[-1], pred, self.ball_depth_mm, self.v_hist[-1], self.calib_radius_px, search_radius_px, depth_tol_mm)
							
							if debug_dict is not None:
								stage_debug["stage_number"] = i
								stage_debug["params"] = {"search_radius_px": search_radius_px, "depth_band": self.depth_band, 
						   				"depth_tol_mm": depth_tol_mm, "pred_depth_mm": self.ball_depth_mm, "tight_banding": False}
								debug_dict["stages"].append(stage_debug)

							if cxy is not None: break

						if exp_r is not None: 
							self.calib_radius_px = exp_r

						if debug_dict and meta.get("debug") is not None:
							meta["debug"] = debug_dict

						if cxy is not None and depth_mm is not None:
							cx, cy = cxy
							self.ball_depth_mm = float(depth_mm)
							self.pos_hist.append((cx, cy))

							v_snapshot = np.array(xyz_p, dtype=float, copy=True)
							self.v_hist.append(v_snapshot)

							now = time.time()
							if xyz_p is not None:
								xyz_np = np.array(xyz_p, dtype=float, copy=True)
								self.tracker_observations.append((now, xyz_np))
								self._meas_history.append((now, xyz_np))
							
							self.hit_streak += 1
							self.miss_streak = 0

							meta["meas_px"] = (cx, cy)
							meta["pred_px"] = pred
							meta["meas_r"] = exp_r
							meta["meas_xyz"] = xyz_p
							meta["meas_depth"] = depth_mm
							meta["debug"] = debug_dict 

							if show_bgr is not None and self.view_mode != "Fast":
								dx, dy = _map_px_for_display(self.rot_k, cx, cy, base_w, base_h)
								cv2.circle(show_bgr, (int(dx), int(dy)), int(exp_r or 20), (255,0,0), 2)

							# Can progress to TRACKING after 3 consecutive or 4 'upwards' detections
							if len(self.pos_hist) > 3:
								ok_consecutive = (self.hit_streak >= 3)
								ok_any4 = self._looks_like_upward_arc(list(self.tracker_observations), min_span_s=0.12, min_pts=4)

								if (ok_consecutive or ok_any4) and not self.tracker_initialised:
									if self._initialise_tracker_from_observations():
										now = time.time()
										self.det_state = "ASCENDING"
										self.phase_start_time.clear()
										self.phase_start_time["ASCENDING"] = now
										self.validated_detection = True
										
										# Start review if recording enabled
										if self.enable_record and self.review and (not self.review.active):
											self.review.start()
											try:
												print(f"[REVIEW] Backfilling {len(self._prebuf)} pre-roll frames")
												for (db_u16, db_meta) in list(self._prebuf):
													self.review.tick(db_u16, deepcopy(db_meta))
											except Exception:
												pass
										
										self.event.emit("BALL DETECTED! Tracker ACTIVE")
									else:
										print("INIT FAILED")
						else:
							self.miss_streak += 1

						# Time out PENDING if we haven't validated in time or too many misses
						if (time.time() - self.detect_started_t) > self.PENDING_TIMEOUT_S or self.miss_streak >= self.PENDING_MISS_LIMIT:
							self.det_state = "IDLE"
							self.validated_detection = False
							self.tracker_initialised = False
							self.hit_streak = 0
							self.miss_streak = 0
							self.phase_start_time.clear()
							self.pos_hist.clear()
							self.intercepts.clear()
							self.v_hist.clear()
							self.tracker_observations.clear()
							self.trajectory_points = []

					# ---- STATE: TRACKING (validated, tracker active) ----
					elif self.det_state == "ASCENDING" or self.det_state == "CLIMAX" or self.det_state == "DESCENDING":
						pred_depth_mm = None
						now = time.time()

						if self.tracker is not None:
							if 1: # PREDICTION
								try:
									self.tracker.predict(t_abs=now)
									p_pred = self.tracker.x[:3]
									meta["ekf_pred"] = p_pred.tolist()
									meta["tracker_state"] = self.tracker.x.tolist()
									pred_depth_mm = 1000.0 * float(p_pred[2])
									
									# Project to pixels
									if not np.isfinite(p_pred).all() or p_pred[2] < 0.05 or p_pred[2] > 10.0:
										pred_px = self.fallback_pixel_vel()
									else:
										pred_px = rs.rs2_project_point_to_pixel(self.intrinsics, p_pred.tolist())
										pred_px = (int(np.clip(pred_px[0], 0, base_w-1)), 
												int(np.clip(pred_px[1], 0, base_h-1)))
								except Exception as e:
									print(e)
									# Fallback to simple pixel velocity
									pred_px = self.fallback_pixel_vel()
								
								meta["pred_px"] = pred_px

								# Check if prediction is out of frame or near top
								pred_y_ratio = pred_px[1] / base_h
								if pred_px[0] < 0 or pred_px[0] >= base_w or pred_px[1] < 0 or pred_px[1] >= base_h or pred_y_ratio < 0.01:
									self.ball_out_of_frame = True
									meta["ball_out_of_frame"] = True
									self.out_of_frame_pred_xyz = p_pred.copy()
									# Don't increment miss streak - ball is expected to be out of frame
									if self.det_state == "ASCENDING":
										# Ball went out of top - prepare for descent
										meta["out_of_frame"] = "top"
									else:
										meta["out_of_frame"] = "edge"
								else:
									self.ball_out_of_frame = False

								meta["pred_r"] = self.calib_radius_px
								meta["pred_depth"] = pred_depth_mm
								debug_dict = {
									"pos_history": list(self.pos_hist[-1]),
									"ball_depth": self.ball_depth_mm,

								} if self.save_detection_debug else None
						else:
							# No EKF yet, use simple prediction
							pred_px = self.fallback_pixel_vel()
							meta["pred_px"] = (int(pred_px[0]), int(pred_px[1]))

						# Focused Extraction from Depth Feed
						cxy, depth_mm, exp_r, xyz_p, debug_dict = self._tracking_detector_adaptive(depth_u16, self.pos_hist[-1], self.v_hist[-1], pred_px, self.ball_depth_mm,  pred_depth_mm, base_w, base_h, debug_dict=debug_dict)
						if debug_dict:
							meta["debug"] = debug_dict
						# print("exp_r: ", exp_r)

						if exp_r is not None: 
							self.calib_radius_px = exp_r
						
						if cxy is not None and depth_mm is not None:
							cx, cy = cxy
							depth_m = depth_mm / 1000.0

							xyz_np = np.array(xyz_p, dtype=float, copy=True)
							self._meas_history.append((now, xyz_np))

							# Update tracker with measurement
							if self.tracker is not None: 
								try:
									meas_p3d = np.array(xyz_p, dtype=float, copy=True)
									if isinstance(self.tracker, BallisticLSQ):
										self.tracker.update_xyz(meas_p3d, t_abs=now)
									else:
										self.tracker.update_xyz(meas_p3d, gate_alpha=GATE_ALPHA, t_abs=now)
								except Exception as e:
									self.event.emit(f"Predictor update failed: {e}")

							self.ball_depth_mm = float(depth_mm)
							self.pos_hist.append((cx, cy))

							v_snapshot = np.array(xyz_p, dtype=float, copy=True)
							self.v_hist.append(v_snapshot)

							self.miss_streak = 0

							meta["meas_px"] = (cx, cy)
							meta["meas_r"] = exp_r
							meta["meas_xyz"] = xyz_p
							meta["height"] = float(xyz_p[1])
							
							# Draw detection and trajectory
							if show_bgr is not None and self.view_mode != "Fast":
								dx, dy = _map_px_for_display(self.rot_k, cx, cy, base_w, base_h)
								cv2.circle(show_bgr, (int(dx), int(dy)), int(exp_r or 20), (0,255,0), 2)
								
								# Draw EKF prediction circle
								if meta.get("pred_px"):
									px, py = meta["pred_px"]
									dpx, dpy = _map_px_for_display(self.rot_k, px, py, base_w, base_h)
									cv2.circle(show_bgr, (int(dpx), int(dpy)), 5, (255, 255, 255), 1, cv2.LINE_AA)
						else:
							# Only increment miss streak if not expected to be out of frame
							if not self.ball_out_of_frame:
								self.miss_streak += 1
							else:
								# Ball is expected to be out of frame, don't penalise
								pass
							p_snapshot = np.array(p_pred, dtype=float, copy=True)
							self.v_hist.append(p_snapshot)
							meta["height"] = float(p_snapshot[1])
							# self.pos_hist.append((pred_px[0], pred_px[1]))
							
							if self.miss_streak >= self.LOSE_AFTER_MISSES:
								# start post-roll then drop back to IDLE
								if self.enable_record and self.review and self.review.active:
									self._postroll_until = time.time() + POSTBUFFER_SEC
								self.det_state = "IDLE"
								self.validated_detection = False
								self.tracker_initialised = False
								self.tracker = None
								self._meas_history.clear()
								self._backfill_done = False
								self._backfill_force_intercept_send = False
								self.hit_streak = 0
								self.miss_streak = 0
								self.pos_hist.clear()
								self.v_hist.clear()
								self.intercepts.clear()
								self.trajectory_points = []

						if self.tracker is not None: # TRAJECTORY + INTERCEPT (with smart phase detection)

							if self.tracker is not None and not self._backfill_done:
								added, rejected = self._maybe_backfill_measurements(now, meta)
								meta["backfill_added"] = added
								meta["backfill_reject"] = rejected

							# Compute and store trajectory
							stop_on_plane = None      
							if self.plane is not None:
								stop_on_plane = (np.asarray(self.plane.n, float).reshape(3),
												float(self.plane.d))
							traj = self.tracker.simulate_trajectory(T=2.0, step=0.05, stop_on_plane=stop_on_plane, return_on_cross=True)
							# meta["trajectory_px"] = self.trajectory_points.copy()
							
							# Predict intercept with plane
							p_hit = None
							if self.plane is not None:
								n_use = np.asarray(self.plane.n, float).reshape(3)
								d_use = float(self.plane.d)
								t_hit, p_hit = self.tracker.predict_intercept_with_plane(n_use, d_use, t_max=2.0)
								
								if t_hit is not None and p_hit is not None:
									
									# Calculate plane coordinates
									intercept_uv = (p_hit - self.plane.p0) @ self.plane.R_w
									x_mm = float(intercept_uv[0]*1000.0)
									y_mm = float(intercept_uv[2]*1000.0)
									self.intercepts.append((now, x_mm, y_mm))
									
									meta["intercept_t"] = float(t_hit)
									meta["intercept_xyz"] = [float(p_hit[0]), float(p_hit[1]), float(p_hit[2])]
									
									# SPARSE SENDING LOGIC - Only send during descent at controlled rate
									if authority == "LIVE" and x_mm is not None and y_mm is not None:
										if abs(x_mm) < 0.55*self.plane.width_m*1000 and abs(y_mm) < 0.55*self.plane.length_m*1000:
											should_send = self._should_send_intercept(now)
											
											if should_send:
												x_out, y_out = _apply_axis_flips(self.flip_swap_xy, self.flip_invert_x, self.flip_invert_y, x_mm, y_mm)
											
												# Send to Arduino (if enabled)
												if self.send_to_arduino and self.hw and (now - self._last_hw_tx) >= self._hw_min_period:
													try:
														self._last_hw_tx = now
														cmd = f"T,{int(x_out)},{int(y_out)}"
														self._hw_send(cmd)

														meta["sent_intercept"] = True
														meta["_last_hw_tx"] = self._last_hw_tx
														det_ts = meta.get("ts", now)   # fall back to now if missing
														send_ts = time.time()
														lat_ms = (send_ts - det_ts) * 1000.0
														self.event.emit(f"[LATENCY] intercept cmd sent {lat_ms:.1f} ms after frame")
														
														# self.hw.poll_print(2)
														self.event.emit(f"Descent intercept: ({x_out:.1f}, {y_out:.1f})")
														
													except Exception as e:
														self.event.emit(f"[HW] Arduino send failed: {e}")

													# Send to simulation at same times we send to arduino
													if self.itc_pub:
														try:
															corner_x = x_out+self.plane.width_m*1000/2
															corner_y = y_out+self.plane.length_m*1000/2
															self.itc_pub.publish(x_mm=corner_x, y_mm=corner_y, t_hit_s=float(t_hit), source="tracker")
															self.last_pub_ts = now
															self.last_descent_send_time = now
															
														except Exception as e:
															self.event.emit(f"[IPC] publish failed: {e}")

							# 2) If we have a refined hit, snap last trajectory point to it
							if p_hit is not None and traj is not None and len(traj) > 0:
								traj = np.asarray(traj, float)
								traj[-1, :] = np.asarray(p_hit, float)

							self.trajectory_points = traj
							if self.trajectory_points is not None:
								meta["trajectory_px"] = self.trajectory_points.copy()

						# After updates, check for intercept and update the flight stage state
						# Check for intercept and handle timeouts
						intercept_result = self._check_for_intercept(now)

						if intercept_result == "TIMEOUT":
							# Invalid trajectory - reset to IDLE
							self.det_state = "IDLE"
							self.validated_detection = False
							self.tracker_initialised = False
							self.tracker = None
							self._meas_history.clear()
							self._backfill_done = False
							self._backfill_force_intercept_send = False
							self.hit_streak = 0
							self.miss_streak = 0
							self.pos_hist.clear()
							self.v_hist.clear()
							self.intercepts.clear()
							self.phase_start_time.clear()
							self.trajectory_points = []

							# Only mark as failed trajectory here
							if self.enable_record and self.review and self.review.active:
								self._postroll_until = time.time() + POSTBUFFER_SEC
								self.event.emit("Trajectory validation failed - RESET")

						elif intercept_result is True:
							# We’ve hit the plane
							self.det_state = "INTERCEPTED"
							self.intercept_detected = True

							# Optionally also trigger post-roll on a *successful* intercept
							if self.enable_record and self.review and self.review.active:
								self._postroll_until = time.time() + POSTBUFFER_SEC


					# Intercepted, return to "IDLE" after 5 second cool down
					elif self.det_state == "INTERCEPTED":
						intercept_time = time.time()
						self.review_has_intercept = True
						
						# Send final interception message with actual impact timestamp
						if self.itc_pub:
							try:
								t_hit, x_mm, y_mm = self.intercepts[-1]  # last recorded intercept
								
								x_out, y_out = _apply_axis_flips(self.flip_swap_xy, self.flip_invert_x, self.flip_invert_y, x_mm, y_mm)
								x_out += self.plane.width_m*1000.0/2.0
								y_out += self.plane.length_m*1000.0/2.0
								self.itc_pub.publish(
									x_mm=x_out,
									y_mm=y_out,
									t_hit_s=t_hit,
									source="FINAL_IMPACT",
									impact_timestamp=intercept_time
								)
								self.event.emit(f"Final impact at ({x_mm:.1f}, {y_mm:.1f})")
							except Exception as e:
								self.event.emit(f"[IPC] final impact publish failed: {e}")
					
						self.det_state = "PAUSE"
						self.validated_detection = False
						self.tracker_initialised = False
						self.hit_streak = 0
						self.miss_streak = 0
						self.pos_hist.clear()
						self.v_hist.clear()
						self.tracker = None
						self._meas_history.clear()
						self._backfill_done = False
						self._backfill_force_intercept_send = False
						self.tracker_observations.clear()
						self.intercepts.clear()
						self.trajectory_points = []
						# Trigger post-roll to save the successful intercept
						if self.enable_record and self.review and self.review.active:
							self._postroll_until = time.time() + POSTBUFFER_SEC

					else:
						if time.time() - intercept_time > 5:
							self.det_state = "IDLE"
							self._hw_send("I", force=True)
							self.itc_pub.publish(x_mm=0.0,y_mm=0.0,t_hit_s=0.0,source="IDLE")

					meta["state"] = self.det_state
					meta["phase_start_time"] = self.phase_start_time.copy()
					# Continue with prebuffer and review logic...
					self._prebuf.append((depth_u16.copy(), meta.copy()))

					# Review tick
					if self.enable_record:
						# If a post-roll is active, keep ticking until deadline
						if self._postroll_until > 0.0:
							if time.time() <= self._postroll_until:
								self.review.tick(depth_u16, meta)
							else:
								try:
									# Check that this was a "real" intercept flight
									# phases = self.phase_start_time.keys()
									# has_full_pipeline = (
									# 	self.review_has_intercept and
									# 	("ASCENDING"  in phases) and
									# 	("CLIMAX"     in phases) and
									# 	("DESCENDING" in phases) and
									# 	("INTERCEPTED" in phases)
									# )

									if self.review_has_intercept:
										# Keep this one
										self.review.stop_and_render(self.arduino_stats, predictor=self.predictor_mode)
										self.review_has_intercept = False
									else:
										# Discard the noisy / partial run
										if self.review:
											print("CLEARING THE RUBBISH!")
											# Hard reset buffers without writing to disk
											self.review.frames.clear()
											self.review.meta.clear()
											self.review.detected_frame_count = 0
											self.review.active = False
											self.review._prebuffer_copied = False
								except Exception:
									pass

								self._postroll_until = 0.0
						else:
							# normal ticking while recording (during pre/detect/track)
							if self.review and self.review.active:
								self.review.tick(depth_u16, meta)
				
				pend = self.det_state == "PENDING"
				self.fast_status.emit(True, pend, self.validated_detection)
			
			if (show_bgr is not None) and (self.view_mode != "Fast") and not self.calibration_mode:
				now_emit = time.time()
				if (now_emit - self._last_emit_ts) >= (1.0 / self.display_hz):
					self._last_emit_ts = now_emit
					self.frame.emit(bgr_np_to_qimage(show_bgr))		

			# FPS Calculation
			now = time.time()
			if self._last_ts is None:
				self._last_ts = now
			else:
				dt = now - self._last_ts
				self._last_ts = now
				if dt <= 0 or dt > 2.0:  # guard against bad timestamps and long stalls
					pass
				else:
					inst_fps = 1.0 / dt
					alpha = 0.15
					self._fps_ema = inst_fps if self._fps_ema is None else (1-alpha)*self._fps_ema + alpha*inst_fps

			# Add flight phase to status
			phase_str = f"Phase: {self.flight_phase}" if self.flight_phase != "NONE" else ""
			fps_txt = f"{self._fps_ema:0.1f} FPS" if self._fps_ema else "— FPS"
			self.status.emit(f"Authority: {authority} | Arduino: {'ON' if self.send_to_arduino else 'OFF'} | {fps_txt} | {phase_str}")

		# cleanup
		try:
			if self.enable_record and self.review and self.review.active:
				self.review.stop_and_render()
		except Exception:
			pass
		self._close_camera()
		
		# Disconnect Arduino if connected
		if self.hw:
			try:
				self._disconnect_arduino()
			except Exception as e:
				print(f"[HW] Disconnect error: {e}")

	# ---------- RealSense init ----------
	def _open_camera(self, want_depth: bool, want_rgb: bool):
		if not self._device_present():
			self.event.emit("No RealSense device detected.")
			return False
		
		try:
			self.pipeline = rs.pipeline()
			cfg = rs.config()

			if want_depth and not want_rgb:
				cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 90)
				self.has_rgb = False
			elif want_depth and want_rgb:
				cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 90)
				cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
				self.has_rgb = True
			elif (not want_depth) and want_rgb:
				cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
				self.has_rgb = True
			else:
				# nothing requested
				return False

			profile = self.pipeline.start(cfg)

			# Depth metadata only if depth is enabled
			try:
				depth_sensor = profile.get_device().first_depth_sensor()
				self.depth_scale = depth_sensor.get_depth_scale()

				depth_sensor.set_option(rs.option.enable_auto_exposure, 1)
			
			except Exception:
				self.depth_scale = 0.001

			try:
				if want_depth:
					depth_profile = profile.get_stream(rs.stream.depth)
					self.intrinsics = depth_profile.as_video_stream_profile().get_intrinsics()
				else:
					self.intrinsics = None
			except Exception:
				self.intrinsics = None
			
			try:
				if want_rgb:
					color_profile = profile.get_stream(rs.stream.color)
					self.color_intrinsics = color_profile.as_video_stream_profile().get_intrinsics()
				else:
					self.color_intrinsics = None
			except Exception:
				self.color_intrinsics = None

			self.pc = rs.pointcloud() if (want_depth and self.enable_pointcloud) else None

			# (Re)build ReviewCapture with current scale/intrinsics
			self.review = ReviewCapture(
				enabled=self.enable_record,
				fps=90,
				keep_every=1,
				depth_scale=self.depth_scale,
				intrinsics=self.intrinsics,
				detect_type=self.detector_mode,
				out_dir=REVIEW_OUT_DIR
			)

			if self.plane is not None:
				# try:
				self.review.set_table_plane(self.plane, self.roi_dict, self.detector_mode)
				# except Exception as e:
				# 	print(e)
				# 	pass

			try:
				# Depth <-> Disparity transforms
				self.depth_to_disparity = rs.disparity_transform(True)   # depth → disparity
				self.disparity_to_depth = rs.disparity_transform(False)  # disparity → depth
				
				# Filters (work best in disparity space)
				self.spatial = rs.spatial_filter()
				self.spatial.set_option(rs.option.filter_magnitude, 2)      # 2 = moderate smoothing
				self.spatial.set_option(rs.option.filter_smooth_alpha, 0.4) # 0.5 = balanced
				self.spatial.set_option(rs.option.filter_smooth_delta, 20)  # 20 = preserve edges
				self.spatial.set_option(rs.option.holes_fill, 0)            # 0 = don't fill holes yet
				
				self.temporal = rs.temporal_filter()
				self.temporal.set_option(rs.option.filter_smooth_alpha, 0.2)  # 0.4 = moderate persistence
				self.temporal.set_option(rs.option.filter_smooth_delta, 20)   # 20 = edge sensitivity

				# Hole filling (after converting back to depth)
				self.hole_fill = rs.hole_filling_filter()
				# Hole fill: Light
				self.hole_fill.set_option(rs.option.holes_fill, 1)
				
				self.event.emit("Depth filters initialised with disparity transform")
			except Exception as e:
				self.event.emit(f"Filter init failed: {e}")
				self.depth_to_disparity = None
				self.disparity_to_depth = None
				self.spatial = None
				self.temporal = None
				self.hole_fill = None

			self.event.emit(f"Camera opened (depth={want_depth}, rgb={want_rgb}).")
			return True
		except Exception as e:
			self.event.emit(f"Camera open failed: {e}")
			try:
				if self.pipeline: self.pipeline.stop()
			except Exception:
				pass
			self.pipeline = None
			return False
	
	def _close_camera(self):
		"""Safely stop & tear down the RealSense pipeline."""
		try:
			if self.pipeline is not None:
				try:
					# Stop streaming (may raise if already stopped)
					self.pipeline.stop()
				except Exception:
					pass
		finally:
			self.pipeline = None
			# Reset per-stream flags so the next _open_camera() sets them afresh
			self.has_rgb = False
			self.intrinsics = None
			self.color_intrinsics = None
			self.pc = None
			self._last_cloud = None
			
			# CRITICAL: Reset filter objects to clear internal state
			self.depth_to_disparity = None
			self.disparity_to_depth = None
			self.spatial = None
			self.temporal = None
			self.hole_fill = None
			
			# Let the UI know the camera is now "down"
			try:
				self.camera_ok.emit(False)
			except Exception:
				pass

	def stop(self):
		self._running = False
	
	def _device_present(self) -> bool:
		try:
			ctx = rs.context()
			return len(ctx.query_devices()) > 0
		except Exception:
			return False

	def set_enable_pointcloud(self, enable: bool):
		self.enable_pointcloud = bool(enable)
		# If depth stream is active and pipeline is up, create pc immediately
		if self.enable_pointcloud and self.pipeline is not None and self.pc is None and self.req_depth:
			try:
				self.pc = rs.pointcloud()
			except Exception:
				self.pc = None
		if not self.enable_pointcloud:
			self.pc = None
			# with self._cloud_lock:
			# 	self._last_cloud = None

	def set_calibration_mode(self, enabled: bool):
		"""Enable/disable calibration mode for drop detection"""
		self.calibration_mode = enabled

	# ----------- General ---------------
	def _deproject_pixels(self, xs, ys, z_m):
		intr = self.intrinsics
		if intr is None or len(xs) == 0:
			return None
		fx, fy = float(intr.fx), float(intr.fy)
		cx = float(getattr(intr, "ppx", intr.ppx))
		cy = float(getattr(intr, "ppy", intr.ppy))
		X = (xs - cx) * z_m / fx
		Y = (ys - cy) * z_m / fy
		Z = z_m
		return np.column_stack([X, Y, Z])
	
	def _roi_polygon_mask(self, shape_hw):
		po = self.plane
		if not po or not self.intrinsics:
			return None
		p0 = self.plane.p0; u = self.plane.u; v = self.plane.v; w = self.plane.width_m; l = self.plane.length_m
		poly = plane_poly_px_from_overlay(p0, u, v, w, l, self.intrinsics).astype(np.int32)
		mask = np.zeros(shape_hw, np.uint8)
		cv2.fillPoly(mask, [poly], 255)
		return mask
	
	def get_point_cloud_snapshot(self):
		with self._cloud_lock:
			if self._last_cloud is None:
				return None
			return self._last_cloud.copy()

	def _gravity_vec_from_plane(self):
		if self.plane is not None and self.plane.n is not None:
			n = np.asarray(self.plane.n, float).reshape(3)
			n /= (np.linalg.norm(n) + 1e-12)   # ensure unit
			return -9.81 * n                   # gravity points DOWN, opposite “up” normal
		return np.asarray([0.0, 9.81, 0.0], float)  # fallback only if no plane yet
	
	def fallback_pixel_vel(self):
		if len(self.pos_hist) >= 2:
			(x1, y1), (x2, y2) = self.pos_hist[-2], self.pos_hist[-1]
			pred_px = (x2 + (x2 - x1), y2 + (y2 - y1))
		else:
			pred_px = self.pos_hist[-1]
		return pred_px
	
	def _maybe_backfill_measurements(self, now: float, meta: dict) -> None:
		obs = list(self.tracker.obs)

		if self._backfill_done or self.tracker is None or len(obs) < 10:
			# Wait until we have a reasonably stable fit
			return None, None

		if not self._meas_history:
			self._backfill_done = True
			return None, None

		# Current LSQ fit state
		# x = [p0x, p0y, p0z, v0x, v0y, v0z] at time t0 = obs[0][0]
		t0 = obs[0][0]
		p0 = self.tracker.x[:3].astype(float)
		v0 = self.tracker.x[3:].astype(float)
		g_vec = self.tracker.g.astype(float)

		max_lookback = float(self.PENDING_BACKFILL_MAX_LOOKBACK_S)
		max_err      = float(self.PENDING_BACKFILL_MAX_ERR_M)

		extra: list[tuple[float, np.ndarray]] = []
		rejects: list[tuple[float, np.ndarray]] = []
		for t_meas, p_meas in self._meas_history:
			# Only consider measurements strictly before the first LSQ obs
			if t_meas >= t0:
				# rejects.append((t_meas, p_meas))
				continue

			dt_back = t0 - t_meas
			if dt_back > max_lookback:
				rejects.append((t_meas, p_meas))
				continue  # too old, probably from a previous, unrelated attempt

			# Predict where the fitted parabola *would* have been at t_meas
			dt_rel = t_meas - t0  # negative
			p_pred = p0 + v0 * dt_rel + 0.5 * g_vec * (dt_rel ** 2)

			err = float(np.linalg.norm(p_meas - p_pred))
			if err <= max_err:
				extra.append((t_meas, p_meas))
			else:
				rejects.append((t_meas, p_meas))

		if not extra:
			# Nothing useful to resurrect
			self._backfill_done = True
			return None, rejects

		# Merge resurrected points with current obs and re-fit LSQ
		merged = extra + obs
		merged.sort(key=lambda tp: tp[0])
		self.tracker.initialise(merged)
		self._backfill_done = True

		# After re-fit, compute an updated intercept and seed the intercept history
		if self.plane is not None:
			try:
				n_use = np.asarray(self.plane.n, float).reshape(3)
				d_use = float(self.plane.d)
				t_hit, p_hit = self.tracker.predict_intercept_with_plane(n_use, d_use, t_max=2.0)
			except Exception:
				t_hit, p_hit = None, None

			if t_hit is not None and p_hit is not None:
				p_hit = np.asarray(p_hit, float).reshape(3)
				intercept_uv = (p_hit - self.plane.p0) @ self.plane.R_w
				x_mm = float(intercept_uv[0] * 1000.0)
				y_mm = float(intercept_uv[2] * 1000.0)

				# Reset intercept list to be based on the high-quality fit
				self.intercepts.clear()
				self.intercepts.append((now, x_mm, y_mm))

				meta["intercept_t"] = float(t_hit)
				meta["intercept_xyz"] = [float(p_hit[0]), float(p_hit[1]), float(p_hit[2])]

				# Flag that we can send immediately once _should_send_intercept is called
				self._backfill_force_intercept_send = True
				self.event.emit("Backfilled early measurements – high-confidence intercept ready")
		
		return extra, rejects
	

	def _global_detect(self, depth_u16):
		depth_mm = depth_u16.astype(np.float32) * float(self.depth_scale) * 1000.0

		# 1) Depth band (binary)
		band_lo, band_hi = float(self.depth_band[0]), float(self.depth_band[1])
		mask = np.zeros_like(depth_u16, np.uint8)
		np.putmask(mask, ((depth_mm > band_lo) & (depth_mm < band_hi)), 255)

		# Light cleanup (keeps small objects; avoids merging big regions too early)
		# TESTTT THIS
		mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))

		# 2) Connected components (fast blob stats)
		num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

		best = None
		best_xyz = None
		P_cam = None
		best_score = 1e9
		min_circ = 0.2  # same circularity floor you used

		H, W = depth_u16.shape
		for lab in range(1, num):
			x, y, w, h, area = stats[lab]
			if area <= 0:
				continue

			# Component mask view (no copy)
			comp_mask = (labels == lab)

			# 3) Quick mean depth (cheaper than median; good enough for radius estimate)
			mean_depth = cv2.mean(depth_mm, comp_mask.astype(np.uint8))[0]
			if not (band_lo <= mean_depth <= band_hi):
				# very noisy region (shouldn’t happen often but cheap guard)
				continue

			# 4) Physics radius & 2× diameter cap
			r_phys = self._expected_ball_radius_px(mean_depth)
			if r_phys is None or r_phys <= 0:
				continue
			diam_phys = 2.0 * r_phys
			max_extent = 2.0 * diam_phys  # reject if any dimension exceeds 2× diameter

			if max(w, h) > max_extent:
				# Immediately reject "big hand/body/table" blobs
				continue

			# 5) ROI check using centroid world point (cheap single sample)
			cx_f, cy_f = centroids[lab]
			P_cam = depth_px_to_world(depth_u16, cx_f, cy_f, self.depth_scale, self.intrinsics, k=1)
			in_roi, _ = _roi_mask_points_world(P_cam, self.plane, self.roi_dict)
			if not np.any(in_roi):
				continue

			# 6) Refinement (optional but helps stability):
			#    Extract contour to compute enclosing circle & circularity.
			#    (We build a small single-component mask image and contour it.)
			comp_u8 = comp_mask.astype(np.uint8) * 255
			cnts, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
			if not cnts:
				continue
			cnt = max(cnts, key=cv2.contourArea)
			(cx, cy), r_fit = cv2.minEnclosingCircle(cnt)
			if r_fit <= 0:
				continue

			area_c = cv2.contourArea(cnt)
			per_c  = cv2.arcLength(cnt, True)
			circ   = 4*np.pi*area_c/(per_c*per_c) if per_c > 0 else 0.0
			if circ <= min_circ:
				continue

			# 7) Score by proximity to physics radius (ignore wildly variable r_fit)
			err = abs(float(r_phys) - float(r_fit))

			# Optional: flood-fill size check (strict) if you want belt + braces:
			# If the refined contour still extends beyond 2× diameter, reject.
			x_min, y_min, w_bb, h_bb = cv2.boundingRect(cnt)
			if max(float(w_bb), float(h_bb)) > max_extent:
				continue

			# Keep best
			if err < best_score:
				# Robust depth using the component mask (median is nicer; mean is faster)
				# If you want median: vals = depth_mm[comp_mask]; depth_med = float(np.median(vals))
				depth_use = float(mean_depth)
				best = ((int(round(cx)), int(round(cy))), int(round(r_fit)), depth_use)
				best_xyz = P_cam
				best_score = err
		
		if self.calibration_mode and best_xyz is not None:
			uvw = (np.asarray(best_xyz, float) - self.plane.p0) @ self.plane.R_w
			x_mm = float(uvw[0]*1000.0); y_mm = float(uvw[2]*1000.0)
			if x_mm is not None:
				self.cali_detection.emit((time.time(), x_mm, y_mm, best_xyz))

		return best, best_xyz

	def _project_xyz_to_plane_xy_mm(self, P_cam):
		"""Project camera XYZ to plane-local XY in millimeters (center-origin)"""
		if self.plane is None or P_cam is None:
			return None
		
	def _tracking_detector_adaptive(self, depth_u16, last_px, prev_xyz, pred_px, depth_mm, pred_depth_mm, base_w, base_h, debug_dict=None):
		"""
		Adaptive search region: starts tight, grows on consecutive misses.
		Uses fixed depth band instead of dynamic banding.
		"""
		# Ensure prediction stays on-frame
		pred_px = (int(np.clip(pred_px[0], 0, base_w-1)), int(np.clip(pred_px[1], 0, base_h-1)))

		debug_dict = {"prediction": pred_px,
						"pos_history": list(self.pos_hist[-1]),
						"ball_depth_mm": self.ball_depth_mm,
						"calib_radius_px": self.calib_radius_px,
						"stages":  [],
						"consecutive_misses": self.consecutive_misses
					} if self.save_detection_debug else None
		
		tight_banding=True
		# Use current adaptive search radius with fixed depth tolerance
		cxy, depth_mm, exp_r, xyz_p = self._tracking_detector(
			depth_u16, last_px, prev_xyz, pred_px, depth_mm, pred_depth_mm,
			tight_banding=tight_banding,
			search_radius_px=self.search_radius_current,
			depth_tol_mm=self.depth_tol_base
		)
		stage_debug = {}
		stage_debug["stage_number"] = 1
		stage_debug["params"] = {"search_radius_px": self.search_radius_current, "depth_band": self.depth_band, 
						   "depth_tol_mm": self.depth_tol_base, "pred_depth_mm": pred_depth_mm, "tight_banding": tight_banding}
		debug_dict["stages"].append(stage_debug)
		
		if cxy is not None and depth_mm is not None:
			# Detection found - reset search region to base
			self.search_radius_current = self.search_radius_base
			self.consecutive_misses = 0
			return cxy, depth_mm, exp_r, xyz_p, debug_dict
		else:
			# Miss - expand search region
			self.consecutive_misses += 1
			self.search_radius_current = min(
				self.search_radius_current + self.search_radius_growth,
				self.search_radius_max
			)
			if debug_dict is not None:
				debug_dict["expanded_to"] = self.search_radius_current
			return None, None, None, None, debug_dict


	def _tracking_detector(self, depth_u16, last_px, prev_xyz, pred_xy, ball_depth_mm, pred_depth_mm, tight_banding=False, search_radius_px=200, depth_tol_mm=15):

		# --- Depth -> mm
		depth_mm = depth_u16.astype(np.float32) * float(self.depth_scale) * 1000.0
		H, W = depth_u16.shape

		# Use predicted depth if we have it; this recentres the band
		center_mm = float(pred_depth_mm) if (pred_depth_mm is not None and pred_depth_mm > 0) else float(ball_depth_mm)
		
		# --- 1) Depth band
		if tight_banding:
			band_lo, band_hi = (center_mm - float(depth_tol_mm)), (center_mm + float(depth_tol_mm))
			band = ((depth_mm > band_lo) & (depth_mm < band_hi)).astype(np.uint8) * 255
		else:
			band_lo, band_hi = float(self.depth_band[0]), float(self.depth_band[1])
			band = np.zeros_like(depth_u16, np.uint8)
			np.putmask(band, ((depth_mm > band_lo) & (depth_mm < band_hi)), 255)

		band = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))

		# --- 2) Physics radius clamp + 2x diameter cap base
		r_phys_hint = self._expected_ball_radius_px(center_mm)
		r_phys_hint = float(np.clip(r_phys_hint, 3.0, 80.0))  # robust clamp
		diam_hint  = 2.0 * r_phys_hint

		# --- 3) Search disc (centre = pred, pad by motion vs last so we don’t miss)
		dx, dy = float(pred_xy[0] - last_px[0]), float(pred_xy[1] - last_px[1])
		d_pix = float(np.hypot(dx, dy))
		sr = int(max(search_radius_px, d_pix + 2.0*float(diam_hint), 40))

		px = int(np.clip(pred_xy[0], 0, W-1))
		py = int(np.clip(pred_xy[1], 0, H-1))

		disc = np.zeros_like(band, np.uint8)
		cv2.circle(disc, (px, py), sr, 255, -1)

		mask = cv2.bitwise_and(band, disc)

		# --- 4) Connected components over mask (same as global)
		num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

		best_cnt   = None
		best_score = 1e9
		found_cxy  = None
		found_xyz  = None
		r_phys_win = r_phys_hint
		min_circ   = 0.2

		for lab in range(1, num):
			x0, y0, w_bb, h_bb, area = stats[lab]
			if area <= 0:
				continue

			# Fast bbox reject with the *current* 2xdiam hint
			if max(float(w_bb), float(h_bb)) > (3.0 * diam_hint):
				continue

			comp_mask = (labels == lab).astype(np.uint8)

			# Mean depth per component (same as global)
			mean_depth = cv2.mean(depth_mm, comp_mask)[0]
			if not (band_lo <= mean_depth <= band_hi):
				continue

			# Physics radius from mean depth for THIS component (same as global)
			r_phys = self._expected_ball_radius_px(mean_depth) or r_phys_hint
			r_phys = float(np.clip(r_phys, 3.0, 80.0))
			diam_phys  = 3.0 * r_phys
			max_extent = 3.0 * diam_phys

			# Bbox 2xdiam cap re-check using per-component physics radius
			if max(float(w_bb), float(h_bb)) > max_extent:
				continue

			# ROI check using centroid (same as global)
			cx_f, cy_f = centroids[lab]
			P_cam = depth_px_to_world(depth_u16, cx_f, cy_f, self.depth_scale, self.intrinsics, k=1)
			in_roi, _ = _roi_mask_extended_h(P_cam, self.plane, self.roi_dict)
			if not np.any(in_roi):
				continue

			# Contour + circularity (same as global)
			comp_u8 = comp_mask * 255
			cnts, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
			if not cnts:
				continue
			cnt = max(cnts, key=cv2.contourArea)

			(cx_fit, cy_fit), r_fit = cv2.minEnclosingCircle(cnt)
			if r_fit <= 0:
				continue

			per_c = cv2.arcLength(cnt, True)
			if per_c <= 0:
				continue
			area_c = cv2.contourArea(cnt)
			circ   = 4.0 * np.pi * area_c / (per_c * per_c)
			if circ < min_circ:
				continue

			# 2xdiam cap after contour (same as global)
			x_min, y_min, w2, h2 = cv2.boundingRect(cnt)
			if max(float(w2), float(h2)) > max_extent:
				continue

			# --- Tracking-specific: include distance-to-pred in the score
			#   - keep it sticky to the EKF while still allowing radius correctness to dominate
			d_pred = np.hypot(cx_fit - pred_xy[0], cy_fit - pred_xy[1])
			err_r  = abs(r_phys - float(r_fit))
			err_d  = d_pred / max(1.0, r_phys)  # normalise by size

			score = (1.0 * err_r) + (0.5 * r_phys * err_d)

			if score < best_score:
				best_score = score
				best_cnt   = cnt
				found_cxy  = (int(round(cx_fit)), int(round(cy_fit)))
				found_xyz  = P_cam
				r_phys_win = r_phys  # remember the physics radius we used here

		if best_cnt is None or found_cxy is None:
			return None, None, None, None
		
		# if prev_xyz is not None and found_xyz is not None:
		# 	prev_xyz = np.asarray(prev_xyz, dtype=float).reshape(3)
		# 	curr_xyz = np.asarray(found_xyz, dtype=float).reshape(3)
		# 	if np.isfinite(prev_xyz).all() and np.isfinite(curr_xyz).all():
		# 		jump_m = float(np.linalg.norm(curr_xyz - prev_xyz))
		# 		if jump_m > 0.3:
		# 			print(f"[TRACKING] Reject: XYZ jump {jump_m:.3f} m > 0.3 m")
		# 			return None, None, None, None

		# --- 5) Final depth = median inside accepted component (same as global option)
		m = np.zeros_like(mask, np.uint8)
		cv2.drawContours(m, [best_cnt], -1, 255, -1)
		vals = depth_mm[m == 255]
		vals = vals[(vals > band_lo) & (vals < band_hi)]
		if vals.size == 0:
			return None, None, None, None

		final_depth = float(np.median(vals))
		return found_cxy, final_depth, float(r_phys_win), found_xyz
	
	def _pending_detector(self, depth_u16, last_px, pred_xy, ball_depth_mm, prev_xyz,
                      expected_r_px, search_radius_px=200, depth_tol_mm=15):
		"""
		PENDING detector: same logic as _global_detect but constrained by
		a search disc (and optional upward gate). No blob expansion used.
		Returns: (found_cxy, final_depth_mm, r_phys_px, found_xyz) or (None,...)
		"""
		# --- Depth to mm
		depth_mm = depth_u16.astype(np.float32) * float(self.depth_scale) * 1000.0
		H, W = depth_u16.shape

		# --- 1) Depth band 
		tight_banding = False
		if tight_banding:
			band_lo, band_hi = float(ball_depth_mm - depth_tol_mm), float(ball_depth_mm + depth_tol_mm)
			band = ((depth_mm > band_lo) & (depth_mm < band_hi)).astype(np.uint8) * 255
		else:
			band_lo, band_hi = float(self.depth_band[0]), float(self.depth_band[1])
			band = np.zeros_like(depth_u16, np.uint8)
			np.putmask(band, ((depth_mm > band_lo) & (depth_mm < band_hi)), 255)

		# small open (same kernel as global)
		band = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))

		# --- 2) Choose search centre (upward-biased between pred and last)
		py_pred = float(np.clip(pred_xy[1], 0, H-1))
		py_last = float(np.clip(last_px[1], 0, H-1))
		search_px = pred_xy if py_pred < py_last else last_px

		# pad radius by pred motion so early frames don't miss
		dx, dy = float(pred_xy[0]-last_px[0]), float(pred_xy[1]-last_px[1])
		d_pix = float(np.hypot(dx, dy))
		sr = int(max(search_radius_px, d_pix + 2.0*float(expected_r_px), 40))

		px = int(np.clip(search_px[0], 0, W-1))
		py = int(np.clip(search_px[1], 0, H-1))

		disc = np.zeros_like(band, np.uint8)
		cv2.circle(disc, (px, py), sr, 255, -1)

		# constrain band by disc
		mask = cv2.bitwise_and(band, disc)

		# --- 3) (Optional) upward gate
		DO_UPWARD_GATE = True  # set True if you want it
		if DO_UPWARD_GATE:
			r_phys_tmp = self._expected_ball_radius_px(ball_depth_mm)
			r_phys_tmp = float(np.clip(r_phys_tmp, 3.0, 80.0))
			y_cut = max(0, int(py_last) - int(r_phys_tmp))
			up_gate = np.zeros_like(mask); up_gate[:y_cut, :] = 255
			mask = cv2.bitwise_and(mask, up_gate)

		# --- 4) Physics radius and 2×diam cap (same as global, with clamp)
		r_phys = self._expected_ball_radius_px(ball_depth_mm) or float(expected_r_px)
		r_phys = float(np.clip(r_phys, 3.0, 80.0))
		diam_phys  = 2.0 * r_phys
		max_extent = 2.0 * diam_phys

		# --- 5) Connected components on the constrained mask (same as global)
		num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

		best_cnt = None
		best_score = 1e9
		found_cxy = None
		found_xyz = None
		min_circ = 0.2

		for lab in range(1, num):
			x, y, w, h, area = stats[lab]
			if area <= 0:
				continue

			# Fast bbox reject (2×diam) -- same as global
			if max(float(w), float(h)) > max_extent:
				continue

			comp_mask = (labels == lab).astype(np.uint8)

			# Mean depth under component (same as global)
			mean_depth = cv2.mean(depth_mm, comp_mask)[0]
			if not (band_lo <= mean_depth <= band_hi):
				continue

			# ROI check at centroid (same as global)
			cx_f, cy_f = centroids[lab]
			P_cam = depth_px_to_world(depth_u16, cx_f, cy_f, self.depth_scale, self.intrinsics, k=1)

			if prev_xyz is not None and found_xyz is not None:
				prev_xyz = np.asarray(prev_xyz, dtype=float).reshape(3)
				curr_xyz = np.asarray(found_xyz, dtype=float).reshape(3)
				if np.isfinite(prev_xyz).all() and np.isfinite(curr_xyz).all():
					jump_m = float(np.linalg.norm(curr_xyz - prev_xyz))
					if jump_m > 0.2:
						print(f"[PENDING] Reject: XYZ jump {jump_m:.3f} m > 0.2 m")
						return None, None, None, None
					
			in_roi, _ = _roi_mask_points_world(P_cam, self.plane, self.roi_dict)
			if not np.any(in_roi):
				continue

			# Contour/circularity on this component only (same as global)
			comp_u8 = comp_mask * 255
			cnts, _ = cv2.findContours(comp_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
			if not cnts:
				continue
			cnt = max(cnts, key=cv2.contourArea)

			(cx, cy), r_fit = cv2.minEnclosingCircle(cnt)
			if r_fit <= 0:
				continue

			per_c = cv2.arcLength(cnt, True)
			if per_c <= 0:
				continue
			area_c = cv2.contourArea(cnt)
			circ   = 4.0 * np.pi * area_c / (per_c * per_c)
			if circ <= min_circ:
				continue

			# Final bbox sanity again (same as global)
			x_min, y_min, w_bb, h_bb = cv2.boundingRect(cnt)
			if max(float(w_bb), float(h_bb)) > max_extent:
				continue

			# Score by proximity to physics radius (same as global)
			err = abs(r_phys - float(r_fit))
			if err < best_score:
				best_score = err
				best_cnt   = cnt
				found_cxy  = (int(round(cx)), int(round(cy)))
				found_xyz  = P_cam

		if best_cnt is None or found_cxy is None:
			return None, None, None, None

		# --- 6) Final depth = median under the accepted component (same as global option)
		m = np.zeros_like(mask, np.uint8)
		cv2.drawContours(m, [best_cnt], -1, 255, -1)
		vals = depth_mm[m == 255]
		vals = vals[(vals > band_lo) & (vals < band_hi)]
		if vals.size == 0:
			return None, None, None, None

		final_depth = float(np.median(vals))
		return found_cxy, final_depth, r_phys, found_xyz

	
	def _looks_like_upward_arc(self, pts, min_span_s=0.12, min_pts=4, min_norm_disp=0.01, frac_forward=1.0):
		"""
		pts: list of (t, x, y, z) in the SAME frame as self.plane.n.
		Returns True if:
		- we have >= min_pts over at least min_span_s seconds, and
		- motion projects mostly in +n (plane normal) direction:
			* total displacement along n >= min_norm_disp (meters)
			* at least frac_forward of stepwise deltas along n are positive
		"""
		if self.plane is None or self.plane.n is None: return False
		if len(pts) < min_pts: return False

		
		n = np.asarray(self.plane.n, float).reshape(3)
		n /= (np.linalg.norm(n) + 1e-12)  # unit normal; +n is "upwards"

		T = np.array([p[0] for p in pts], float)
		if (T.max() - T.min()) < float(min_span_s): return False

		XYZ = np.array([p[1] for p in pts], float)
		s = XYZ @ n  # projection along normal (meters)

		# total forward displacement along +n must exceed threshold
		if (s[-1] - s[0]) < float(min_norm_disp): return False

		# majority of stepwise motion should be forward along +n
		ds = np.diff(s)
		if ds.size == 0: return False
		forward_frac = np.mean(ds > 0.0)
		if forward_frac < float(frac_forward): return False

		return True

	def _expected_ball_radius_px(self, depth_mm: float) -> float | None:
		"""Ping-pong radius (mm) -> pixels at given depth (mm)."""
		if self.intrinsics is None or not depth_mm or depth_mm <= 0:
			return None
		depth_m = float(depth_mm) / 1000.0
		return (PINGPONG_RADIUS_MM / 1000.0) * float(self.intrinsics.fx) / depth_m
	
	# ---------- Tracker -----------------
	def _initialise_tracker_from_observations(self):
		"""Initialise tracker from accumulated (time, position) observations."""
		if len(self.tracker_observations) < 2:
			return False

		g_vec = self._gravity_vec_from_plane()

		cfg_key = _PRED_KEY_MAP.get(self.predictor_mode)
		cfg = _PREDICTOR_CONFIGS.get(cfg_key, {})
		params = cfg.get("params", {})

		def _val(name):
			v = params.get(name, None)
			if isinstance(v, dict):
				return v.get("default")
			return v 

		R_XYZ = (_val("R_xyz_0"),_val("R_xyz_1"),_val("R_xyz_2"))
		
		if self.predictor_mode == "lsq":
			gate_alpha = _val("gate_alpha")
			halflife_t = _val("halflife_t")
			self.tracker = BallisticLSQ(g=g_vec, 
							R_xyz=R_XYZ, 
							halflife_t=halflife_t, 
							gate_alpha=gate_alpha)
		elif self.predictor_mode == "polyfit":
			self.tracker = SimpleBallisticPolyfit(
							g=g_vec, 
							R_xyz=R_XYZ)
		elif self.predictor_mode in ("kf_nodrag", "kf_linear"):
			gamma = _val("gamma")
			Q_POS = _val("Q_pos")
			Q_VEL = _val("Q_vel")
			if self.predictor_mode == "kf_nodrag": gamma = 0.0
			self.tracker = KalmanFilter3D( g=g_vec, gamma=gamma, Q_pos=Q_POS, Q_vel=Q_VEL, R_xyz=R_XYZ)

		elif self.predictor_mode == "ekf_quadratic":
			beta_drag = _val("beta_drag")
			Q_POS = _val("Q_pos")
			Q_VEL = _val("Q_vel")
			self.tracker = EKF3DDrag(g=g_vec, beta_drag=float(beta_drag),Q_pos=Q_POS, Q_vel=Q_VEL, R_xyz=R_XYZ)
		else:
			# print(f"[TRACKER] Unknown predictor mode: {self.predictor_mode}")
			return False
		
		# Initialize with all accumulated observations
		obs_list = list(self.tracker_observations)
		self.tracker.initialise(obs_list)
		self.tracker_initialised = True
		
		self.event.emit(f"Tracker initialized: {self.predictor_mode.upper()} with {len(obs_list)} observations")
		return True
	
	def _snapshot_vec(self, vec):
		"""Return an independent float64 copy of a 3D vector-like."""
		if vec is None:
			return None
		return np.array(vec, dtype=float, copy=True)
		
	

	# ---------- Request reconfiguration ----------
	@QtCore.pyqtSlot(bool, bool, bool)
	def request_reconfig(self, want_depth: bool, want_rgb: bool, fast_mode: bool):
		if fast_mode:
			self.req_fast = True
			self.req_depth = True
			self.req_rgb = False
		else:
			self.req_fast = False
			self.req_depth = bool(want_depth)
			self.req_rgb   = bool(want_rgb)
		self._reconfig_requested = True

	# @QtCore.pyqtSlot(float, float)
	def output_drop(self, x_out, y_out):
		if self.itc_pub:
			try:
				self.itc_pub.publish(x_mm=x_out, y_mm=y_out, t_hit_s=0.0, source="drop_test")
				self.event.emit(f"[DROP] Published drop @ ({x_out/1000:.1f} mm, {y_out/1000:.1f} mm)")
			except Exception as e:
				self.event.emit(f"[DROP] publish failed: {e}")

# ========================== GUI main window =======================
class MainWindow(QtWidgets.QMainWindow):
	def __init__(self):
		super().__init__()
		self.setWindowTitle("DEADSHOT - Ball Tracker")
		if os.path.exists(B_LOGO_PATH):
			self.setWindowIcon(QtGui.QIcon(B_LOGO_PATH))

		# app = QtWidgets.QApplication.instance()
		# apply_dark_theme(app)

		# Stacked central content: video label (main) vs plane setup
		self.stack = QtWidgets.QStackedWidget()
		self.setCentralWidget(self.stack)

		# Worker
		self.worker = CameraWorker()
		self.worker.frame.connect(self.on_frame)
		self.worker.status.connect(self.on_status)
		self.worker.arduino_status.connect(self.on_arduino_status)
		self.worker.event.connect(self.on_event)
		self.worker.camera_ok.connect(self.on_camera_ok)

		# Page 0: Live
		self.video = AspectImageView(self)
		live_page = QtWidgets.QWidget()
		live_layout = QtWidgets.QVBoxLayout(live_page)
		live_layout.setContentsMargins(0,0,0,0)
		live_layout.addWidget(self.video)
		# BLACK background for the left content
		live_page.setStyleSheet("background:#000;")
		self.video.setStyleSheet("background:#000;")
		self.stack.addWidget(live_page)

		# Page 1: Review
		self.review_page = ReviewWizard()
		self.stack.addWidget(self.review_page)  # index 1
		self.review_page.request_return.connect(self._return_from_review)

		# Page 2: Plane setup
		self.plane_setup = PlaneSetupWizard(worker=self.worker, parent=self)
		self.stack.addWidget(self.plane_setup) # index 2
		self._plane_cfg_path = os.path.join(os.getcwd(), "Ball_Tracking/plane_wizard_state.json")
		self._plane_cfg_watcher = QtCore.QFileSystemWatcher(self)
		if os.path.isfile(self._plane_cfg_path):
			self._plane_cfg_watcher.addPath(self._plane_cfg_path)
		self._plane_cfg_watcher.fileChanged.connect(self._on_plane_cfg_changed)

		# Page 3: Cali
		self.cali_wiz = CalibrationWizard(worker=self.worker, parent=self)
		self.stack.addWidget(self.cali_wiz)
		self.worker.cali_visual.connect(self.cali_wiz.on_visual_frame)  

		# --- Right dock = controls ---
		dock = QtWidgets.QDockWidget("", self)
		dock.setObjectName("rightDock")
		dock.setAllowedAreas(QtCore.Qt.RightDockWidgetArea | QtCore.Qt.LeftDockWidgetArea)
		dock.setTitleBarWidget(QtWidgets.QWidget(dock))
		self.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)

		panel = QtWidgets.QWidget()
		panel.setObjectName("controlPanel")
		root = QtWidgets.QVBoxLayout(panel)
		root.setContentsMargins(12, 12, 12, 12)
		root.setSpacing(8)

		# Header title with logo in the word
		spaced = QtWidgets.QHBoxLayout()
		if os.path.exists(W_LOGO_PATH):
			pm = QtGui.QPixmap(W_LOGO_PATH).scaledToHeight(28, QtCore.Qt.SmoothTransformation)
		for ch in "DEADSH":
			lbl = QtWidgets.QLabel(ch); lbl.setObjectName("titleLabel"); spaced.addWidget(lbl, 1, QtCore.Qt.AlignCenter)
		if os.path.exists(W_LOGO_PATH):
			small_logo = QtWidgets.QLabel(); small_logo.setPixmap(pm)
			small_logo.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
			small_logo.setMinimumWidth(pm.width())
			spaced.addWidget(small_logo, 1, QtCore.Qt.AlignCenter)
		lbl_t = QtWidgets.QLabel("T"); lbl_t.setObjectName("titleLabel"); spaced.addWidget(lbl_t, 1, QtCore.Qt.AlignCenter)
		root.addLayout(spaced)

		# --- Camera status + Streams + Detector (one compact card, no separate header) ---
		status_row = QtWidgets.QHBoxLayout()
		status_row.setSpacing(8)
		
		self.cam_status = QtWidgets.QLabel("Camera: …")
		status_row.addWidget(self.cam_status, 1)  # stretch factor 1
		
		# Fast mode indicator (small colored circle)
		self.fast_indicator = QtWidgets.QLabel()
		self.fast_indicator.setFixedSize(12, 12)
		self.fast_indicator.setStyleSheet(
			"QLabel { "
			"background-color: #333; "
			"border-radius: 6px; "
			"border: 1px solid #555; "
			"}"
		)
		self.fast_indicator.setToolTip("Fast mode status indicator")
		self.fast_indicator.hide()  # Hidden by default
		status_row.addWidget(self.fast_indicator)
		
		root.addLayout(status_row) 

		self.worker.fast_status.connect(self.on_fast_status)
    
		# Add blink timer
		self.fast_blink_timer = QtCore.QTimer()
		self.fast_blink_timer.setInterval(400)  # Blink every 400ms
		self.fast_blink_timer.timeout.connect(self._toggle_fast_blink)
		self._fast_blink_state = False

		row_streams = QtWidgets.QHBoxLayout()
		row_streams.setSpacing(6)
		row_streams.addWidget(QtWidgets.QLabel("Streams"))
		self.chk_depth = QtWidgets.QCheckBox("Depth"); self.chk_depth.setChecked(True)
		self.chk_rgb   = QtWidgets.QCheckBox("RGB");   self.chk_rgb.setChecked(False)
		self.chk_fast  = QtWidgets.QCheckBox("Fast");  self.chk_fast.setChecked(False)
		row_streams.addWidget(self.chk_depth); row_streams.addWidget(self.chk_rgb); row_streams.addWidget(self.chk_fast)

		row_detector = QtWidgets.QHBoxLayout()
		row_detector.setSpacing(6)
		row_detector.addWidget(QtWidgets.QLabel("Detector"))
		self.cb_detector = QtWidgets.QComboBox()
		self.cb_detector.addItems([
			"Blob Expander",
			"Standard"
		])
		row_detector.addWidget(self.cb_detector, 1)

		row_predictor = QtWidgets.QHBoxLayout()
		row_predictor.setSpacing(6)
		row_predictor.addWidget(QtWidgets.QLabel("Predictor"))
		self.cb_predictor = QtWidgets.QComboBox()
		self.cb_predictor.addItems([
			"KF (No Drag)",
			"KF (Linear Drag)", 
			"EKF (Quadratic Drag)",
			"Least Squares",
			"Polynomial Fit"
		])
		self.cb_predictor.setCurrentText("Least Squares")  # Default
		row_predictor.addWidget(self.cb_predictor, 1)

		# --- Send + Recording (one row) ---
		row_io = QtWidgets.QHBoxLayout()
		row_io.setSpacing(6)
		self.rec_chk  = QtWidgets.QCheckBox("Enable Recording"); self.rec_chk.setChecked(False)
		row_io.addWidget(self.rec_chk)

		cam_box = CollapsibleCard("CAMERA + DETECTOR")
		cam_box._button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
		cam_box._button.setStyleSheet(cam_box._button.styleSheet() + " text-align:center;")
		box_layout = cam_box.content_layout()
		box_layout.addLayout(row_streams); box_layout.addLayout(row_detector); box_layout.addLayout(row_predictor); box_layout.addLayout(row_io)
		cam_box._content.setVisible(False)
		root.addWidget(cam_box)

		# Detector mapping + apply
		_DET_MAP_UI2CODE = {
			"Blob Expander": "blob",
			"Standard": "depth_roi"
		}
		_PRED_MAP_UI2CODE = {
			"KF (No Drag)": "kf_nodrag",
			"KF (Linear Drag)": "kf_linear",
			"EKF (Quadratic Drag)": "ekf_quadratic",
			"Least Squares": "lsq",
			"Polynomial Fit": "polyfit"
		}

		_DET_MAP_CODE2UI = {v:k for k,v in _DET_MAP_UI2CODE.items()}

		def _apply_detector_mode(_=None):
			mode = _DET_MAP_UI2CODE.get(self.cb_detector.currentText(), "Standard")
			if getattr(self, "worker", None):
				self.worker.detector_mode = mode
			self.on_event(f"Detector mode → {mode}")
		
		def _apply_predictor_mode(_=None):
			mode = _PRED_MAP_UI2CODE.get(self.cb_predictor.currentText(), "EKF (Quadratic Drag)")
			if getattr(self, "worker", None):
				self.worker.predictor_mode = mode
			self.on_event(f"Predictor mode → {mode}")

		start_mode = getattr(self.worker, "detector_mode", "Standard")
		self.cb_detector.setCurrentText(_DET_MAP_CODE2UI.get(start_mode, "Standard"))
		self.cb_detector.currentIndexChanged.connect(_apply_detector_mode)
		self.cb_predictor.currentIndexChanged.connect(_apply_predictor_mode)

		# --- VISUALS ---
		row_over = QtWidgets.QHBoxLayout()
		# row_over.setSpacing(6)
		self.chk_draw_plane = QtWidgets.QCheckBox("Draw plane"); self.chk_draw_plane.setChecked(True)
		self.chk_draw_roi   = QtWidgets.QCheckBox("Draw ROI");   self.chk_draw_roi.setChecked(False)
		row_over.addWidget(self.chk_draw_plane); row_over.addWidget(self.chk_draw_roi)

		row_colour = QtWidgets.QHBoxLayout()
		# row_colour.setSpacing(6)
		row_colour.addWidget(QtWidgets.QLabel("Colour by"))
		self.cb_colour_by = QtWidgets.QComboBox()
		self.cb_colour_by.addItems(["Depth Band", "JET", "ROI", "Blob"])
		row_colour.addWidget(self.cb_colour_by, 1)

		self.btn_rotate90 = QtWidgets.QPushButton("Rotate 90°")
		self.btn_rotate90.setToolTip("Rotate output image 90° clockwise")

		band_layout = QtWidgets.QHBoxLayout()
		self.band_slider = RangeSlider(QtCore.Qt.Horizontal)

		self.band_slider.setMinimum(0)
		self.band_slider.setMaximum(5000)
		self.band_slider.setLowerValue(500)
		self.band_slider.setUpperValue(3000)
		
		self.lbl_band_lo = QtWidgets.QLabel(f"{self.band_slider.lowerValue()} mm")
		self.lbl_band_hi = QtWidgets.QLabel(f"{self.band_slider.upperValue()} mm")
		for w in (self.lbl_band_lo, self.lbl_band_hi):
			w.setAlignment(QtCore.Qt.AlignCenter)
		band_layout.addWidget(self.lbl_band_lo)
		band_layout.addWidget(self.band_slider)
		band_layout.addWidget(self.lbl_band_hi)

		self.band_slider.lowerValueChanged.connect(lambda _: self._apply_band_range())
		self.band_slider.upperValueChanged.connect(lambda _: self._apply_band_range())
		self._apply_band_range()

		over_card = CollapsibleCard("OVERLAYS", parent=panel, start_collapsed=True)
		over_card._button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
		over_card._button.setStyleSheet(over_card._button.styleSheet() + " text-align:center;")
		over_layout = over_card.content_layout()
		over_layout.addLayout(row_over)
		over_layout.addLayout(row_colour)
		over_layout.addWidget(self.btn_rotate90)
		over_layout.addLayout(band_layout)
		root.addWidget(over_card)

		def _apply_overlay_toggles():
			self.worker.draw_plane = self.chk_draw_plane.isChecked()
			self.worker.draw_roi   = self.chk_draw_roi.isChecked()
			# Colour by dropdown: ROI vs Depth
			sel = self.cb_colour_by.currentText()
			self.worker.colour_by = sel
			if sel == "ROI":
				self.worker.set_enable_pointcloud(True)
			else:
				self.worker.set_enable_pointcloud(False)

		self.chk_draw_plane.toggled.connect(_apply_overlay_toggles)
		self.chk_draw_roi.toggled.connect(_apply_overlay_toggles)
		self.cb_colour_by.currentIndexChanged.connect(lambda _: _apply_overlay_toggles())
		self.btn_rotate90.clicked.connect(self._on_rotate90_clicked)

		# ---------- HARDWARE I/O ----------
		if 1:
			hw_card = CollapsibleCard("HARDWARE I/O", start_collapsed=True, parent=w)
			hw_card._button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
			hw_card._button.setStyleSheet(hw_card._button.styleSheet() + " text-align:center;")
			c_hw = hw_card.content_layout()

			def _on_enable_output():
				try:
					port = port_edit.text().strip()
					baud = int(baud_spin.value())
					
					# Force disconnect if already connected (prevents stale connections)
					if self.worker.hw is not None or self.worker.send_to_arduino:
						print("[UI] Disconnecting existing connection before reconnecting...")
						self.worker._disconnect_arduino()
						time.sleep(0.15)  # Give port time to fully release
					
					# Now connect
					print(f"[UI] Connecting to {port} @ {baud}...")
					self.worker.set_send_arduino(port_in=port, baud_in=baud)  # always try (re)connect
					# Give the board time to finish any bootloader reset, then idle:
					QtCore.QTimer.singleShot(600, lambda: (self.worker.hw and hasattr(self.worker.hw, "idle") and self.worker.hw.idle()))
				except Exception as e:
					print("[UI] Enable Output failed:", e)
					import traceback
					traceback.print_exc()  # Better debugging

			def do_disconnect():
				self.worker._disconnect_arduino()

			def do_idle():
				self.worker._hw_send("I", force=True)
				if self.worker.itc_pub:
					self.worker.itc_pub.publish(
						x_mm=0.0,
						y_mm=0.0,
						t_hit_s=0.0,
						source="IDLE"
					)

			def apply_speed_pct(pct: int):
				#TWEAK
				vmax_hw = 1200
				new_v = max(1.0, (pct / 100.0) * vmax_hw)
				self.worker._hw_send(f"P,MAX_V,{new_v:.1f}", force=True)

			row_port = QtWidgets.QHBoxLayout()
			port_edit = QtWidgets.QLineEdit()
			port_edit.setText(self.worker.hw_port)
			port_edit.setMaximumWidth(50)
			baud_spin = QtWidgets.QSpinBox(); baud_spin.setRange(1200, 1000000); baud_spin.setSingleStep(1200); baud_spin.setValue(self.worker.hw_baud)
			btn_connect = QtWidgets.QPushButton("Connect")
			btn_disconnect = QtWidgets.QPushButton("Disconnect")
			btn_connect.clicked.connect(_on_enable_output)
			btn_disconnect.clicked.connect(do_disconnect)

			row_port.addWidget(QtWidgets.QLabel("Port:")); row_port.addWidget(port_edit, 1)
			row_port.addWidget(QtWidgets.QLabel("Baud:")); row_port.addWidget(baud_spin)
			c_hw.addLayout(row_port)
			
			row_ard = QtWidgets.QHBoxLayout()
			row_ard.addWidget(QtWidgets.QLabel('Arduino Controls')); row_ard.addStretch(1)
			self.hw_io_label = QtWidgets.QLabel("HW I/O: —")
			row_ard.addWidget(self.hw_io_label)
			c_hw.addLayout(row_ard)

			row_idle = QtWidgets.QHBoxLayout()
			btn_idle = QtWidgets.QPushButton("Idle (re-centre)")
			btn_idle.clicked.connect(do_idle)
			row_idle.addWidget(btn_connect); row_idle.addWidget(btn_disconnect); row_idle.addWidget(btn_idle)
			c_hw.addLayout(row_idle)

			row_speed = QtWidgets.QHBoxLayout()
			row_speed.addWidget(QtWidgets.QLabel("Max speed"))
			speed_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
			speed_slider.setRange(0, 100)
			speed_slider.setValue(60)
			speed_label = QtWidgets.QLabel("60%")
			row_speed.addWidget(speed_slider)
			row_speed.addWidget(speed_label)
			c_hw.addLayout(row_speed)
			speed_slider.valueChanged.connect(lambda v: (speed_label.setText(f"{v}%"), apply_speed_pct(int(v))))

			root.addWidget(hw_card)


		events_card = CollapsibleCard("EVENTS", parent=panel, start_collapsed=True)
		ev_layout = events_card.content_layout()
		events_card._button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
		events_card._button.setStyleSheet(events_card._button.styleSheet() + " text-align:center;")
		self.log = QtWidgets.QPlainTextEdit()
		self.log.setReadOnly(True)
		self.log.setMaximumBlockCount(500)
		self.log.setPlaceholderText("Runtime messages will appear here…")
		ev_layout.addWidget(self.log)
		root.addWidget(events_card)
		# root.addItem(QtWidgets.QSpacerItem(0, 0, QtWidgets.QSizePolicy.Minimum, QtWidgets.QSizePolicy.Expanding))
		root.addStretch(1)

		# Put a faint background logo behind everything; expanding events covers it
		if os.path.exists(W_LOGO_PATH):
			self._bg_logo = BackgroundLogo(W_LOGO_PATH, opacity=0.08, parent=panel)

			def _place_bg_logo_once():
				# scale to match the visible right-panel width (with a small margin)
				margin = 50
				target_w = max(80, panel.width() - 2*margin)  # avoid zero/silly values
				self._bg_logo.set_scaled_width(target_w)

				# bottom-center placement (fixed; no future resizing)
				pw, ph = panel.width(), panel.height()
				lw, lh = self._bg_logo.width(), self._bg_logo.height()
				x = (pw - lw) // 2
				y = ph//2 - lh + 140
				self._bg_logo.move(x, y)
				self._bg_logo.lower()
				self._bg_logo.show()

			QtCore.QTimer.singleShot(0, _place_bg_logo_once)

		# --- Wizards card (buttons) ---
		self.btn_load_review = self._mk_wizard_btn(PLAY_W,        "REVIEW",       self._enter_review)
		self.btn_plane       = self._mk_wizard_btn(PLANE_W,       "PLANE",        self._enter_plane_setup)
		self.btn_gantry      = self._mk_wizard_btn(GANTRY_W,      "GANTRY",       self._open_gantry_wizard)
		self.btn_manip       = self._mk_wizard_btn(WIZARD_W,      "CALI",  		  self._enter_cali_setup)

		root.addWidget(self.btn_load_review)
		root.addWidget(self.btn_plane)
		root.addWidget(self.btn_gantry)
		root.addWidget(self.btn_manip)

		self.btn_plane.clicked.connect(self._enter_plane_setup)
		self.plane_setup.saved.connect(self._plane_saved)
		self.plane_setup.canceled.connect(self._plane_canceled)
		self.btn_load_review.clicked.connect(self._enter_review)
		self.btn_gantry.clicked.connect(self._open_gantry_wizard)
		self.btn_manip.clicked.connect(self._open_ARM_Wizard)
		self.cali_wiz.saved.connect(self._cali_saved)

		panel.setFixedWidth(360) 

		dock.setWidget(panel)

		# keep current behavior bindings
		self.plane_setup._set_worker(self.worker)
		self._load_plane_from_json()

		self.chk_depth.toggled.connect(self._apply_streams)
		self.chk_rgb.toggled.connect(self._apply_streams)
		self.chk_fast.toggled.connect(self._apply_streams)
		self.rec_chk.toggled.connect(self._on_toggle_record)

		self.FAST_CARD = QtGui.QPixmap(FAST_IM)
		self.SEARCH_CARD = QtGui.QPixmap(SEARCH_IM)

		# Start worker
		# Cards / placeholder images
		self.SEARCH_CARD = QtGui.QPixmap(SEARCH_IM)

		# Initialise splash (overlay)
		self._init_startup_splash()
		self.worker.start()
		self._splash_started = False

	def showEvent(self, event):
		super().showEvent(event)
		if not getattr(self, "_splash_started", False):
			self._splash_started = True
			self._start_splash()

	def closeEvent(self, e):
		self.set_sliders_json()
		self.worker.stop()
		self.worker.wait(1500)
		return super().closeEvent(e)
	
	def set_sliders_json(self, path=None):
		try_path = os.path.join(os.getcwd(), "Ball_Tracking/plane_wizard_state.json")

		state = None; chosen = None
		if try_path and os.path.isfile(try_path):
			try:
				with open(try_path, "r", encoding="utf-8") as f:
					state = json.load(f); chosen = try_path
			except Exception: state = None; chosen = None
	
		if not state:
			self.on_event("Plane config: no JSON found.")
			return

		state["depth_band"] = {"min": self.worker.depth_band[0], "max": self.worker.depth_band[1]}

		tmp = try_path + ".tmp"
		with open(tmp, "w", encoding="utf-8") as f:
			json.dump(state, f, indent=2)
		os.replace(tmp, try_path)

	def _load_plane_from_json(self, path=None):
		try_path = os.path.join(os.getcwd(), "Ball_Tracking/plane_wizard_state.json")

		state = None; chosen = None
		if try_path and os.path.isfile(try_path):
			try:
				with open(try_path, "r", encoding="utf-8") as f:
					state = json.load(f); chosen = try_path
			except Exception: state = None; chosen = None
	
		if not state:
			self.on_event("Plane config: no JSON found.")
			return

		self.on_event(f"Plane config: loaded {os.path.basename(chosen)}")

		# Push plane overlay
		flags = state.get("flags", {})
		flip_n = bool(flags.get("flip_n", False))
		visible = bool(flags.get("plane_visible", True))

		pl = state.get("plane")
		if pl:
			n = np.asarray(pl.get("normal", [0,1,0]), float).reshape(3)
			p0 = np.asarray(pl.get("p0", [0,0,1]), float).reshape(3)
			u = np.asarray(pl.get("u",  [1,0,0]), float).reshape(3)
			v = np.asarray(pl.get("v",  [0,0,1]), float).reshape(3)
			wid = float(pl.get("width_m", 0.7))
			len = float(pl.get("length_m", 0.7))
			vis = bool(pl.get("visible", visible))

			self.worker.plane = TablePlane(n, p0, u, v, wid, len, vis, flip_n)

			self.on_event(f"Plane set: n={n.round(3).tolist()}, size=({wid:.3f},{len:.3f})m, visible={vis}")
		else:
			self.worker.plane = None
			self.worker.plane.n = None
			self.worker.plane.d = None

		roi = state.get("roi", {})
		if roi:
			self.worker.roi_dict = {
				"x_extend": float(roi.get("x_extend", 0.0)),
				"z_extend": float(roi.get("z_extend", 0.0)),
				"mirror_x": bool(roi.get("mirror_x", False)),
				"mirror_z": bool(roi.get("mirror_z", False)),
				"y_min": float(roi.get("y_min", 0.0)),
				"y_max": float(roi.get("y_max", 0.2))
			}
		
		depth_range = state.get("depth_band", {})
		if depth_range:
			min_d = depth_range.get("min", 500)
			max_d = depth_range.get("max", 3000)
			self.worker.depth_band = [min_d, max_d]
			self.band_slider.setLowerValue(min_d)
			self.band_slider.setUpperValue(max_d)
			self._apply_band_range()

		plane_modifiers = state.get("plane_modifiers", {})
		if plane_modifiers:
			self.worker.flip_swap_xy  = plane_modifiers.get("swap_xy", False)
			self.worker.flip_invert_x = plane_modifiers.get("invert_x", False)
			self.worker.flip_invert_y = plane_modifiers.get("invert_y", False)
		
		self.worker.update_sim_ui(self.worker.flip_swap_xy, self.worker.flip_invert_x, self.worker.flip_invert_y)
		# self.worker.set_send_arduino(self.worker.send_to_arduino)

	def _on_plane_cfg_changed(self, path):
		# Re-arm watcher (Windows sometimes drops it after a change)
		try:
			if os.path.isfile(path) and (path not in self._plane_cfg_watcher.files()):
				self._plane_cfg_watcher.addPath(path)
		except Exception:
			pass
		self._load_plane_from_json()

	def _enter_review(self, path: str):
		self.worker.track = False
		# self.worker.wait(1500)
		self.stack.setCurrentIndex(1)
		self.findChild(QtWidgets.QDockWidget, "rightDock").hide()

	def _return_from_review(self):
		# return to live
		self.worker.track = True
		self.stack.setCurrentIndex(0)
		self.findChild(QtWidgets.QDockWidget, "rightDock").show()

	def _enter_cali_setup(self):
		self.worker.track = False
		self.worker.calibration_mode = True
		self.worker.set_enable_pointcloud(False)
		self._prev_cloud_stride = self.worker._cloud_stride
		self._prev_cloud_every  = self.worker._cloud_every
		self.worker._cloud_stride = 2
		self.worker._cloud_every  = 1

		self.worker.req_depth = True; self.worker.req_rgb = False; self.worker.req_fast = True
		self.chk_depth.setChecked(True); self.chk_rgb.setChecked(False); self.chk_fast.setChecked(True)
		self.worker.request_reconfig(True, False, True)

		self.cali_wiz._set_worker(self.worker)
		self.cali_wiz._set_values()
		self.findChild(QtWidgets.QDockWidget, "rightDock").hide()
		self.stack.setCurrentWidget(self.cali_wiz)
		self.on_event("Cali setup: entering")
	
	def _cali_saved(self, flips):
		xy = flips['flip_swap_xy']; x = flips['flip_invert_x']; y = flips['flip_invert_y']
		self.worker.flip_swap_xy  = xy
		self.worker.flip_invert_x = x
		self.worker.flip_invert_y = y
		self.worker.update_sim_ui(self.worker.flip_swap_xy, self.worker.flip_invert_x, self.worker.flip_invert_y)
		self.worker.calibration_mode = False
		self.worker.track = True
		# restore cloud cadence
		self.worker._cloud_stride = getattr(self, "_prev_cloud_stride", 4)
		self.worker._cloud_every  = getattr(self, "_prev_cloud_every", 3)

		self.stack.setCurrentIndex(0)
		self.findChild(QtWidgets.QDockWidget, "rightDock").show()

	def _enter_plane_setup(self):
		self.worker.track = False
		self.worker.set_enable_pointcloud(True)
		self._prev_cloud_stride = self.worker._cloud_stride
		self._prev_cloud_every  = self.worker._cloud_every
		self.worker._cloud_stride = 2
		self.worker._cloud_every  = 1

		self.worker.req_depth = True; self.worker.req_rgb = True; self.worker.req_fast = False
		self.chk_depth.setChecked(True); self.chk_rgb.setChecked(True); self.chk_fast.setChecked(False)
		self.worker.request_reconfig(True, True, False)  # depth, rgb, fast

		self.plane_setup._set_worker(self.worker)
		self.findChild(QtWidgets.QDockWidget, "rightDock").hide()
		self.stack.setCurrentWidget(self.plane_setup)
		self.on_event("Plane setup: entering")

	def _plane_canceled(self):
		self.worker.track = True
		self.worker.enable_pointcloud = False
		# restore cloud cadence
		self.worker._cloud_stride = getattr(self, "_prev_cloud_stride", 4)
		self.worker._cloud_every  = getattr(self, "_prev_cloud_every", 3)
		self.chk_draw_plane.setChecked(self.worker.draw_plane)
		self.chk_draw_roi.setChecked(self.worker.draw_roi)

		self.on_event("Plane setup: canceled")
		self.stack.setCurrentIndex(0)
		self.findChild(QtWidgets.QDockWidget, "rightDock").show()

	def _plane_saved(self, box):
		self.worker.track = True
		self.worker.enable_pointcloud = False
		# restore cloud cadence
		self.worker._cloud_stride = getattr(self, "_prev_cloud_stride", 4)
		self.worker._cloud_every  = getattr(self, "_prev_cloud_every", 3)
		self.chk_draw_plane.setChecked(self.worker.draw_plane)
		self.chk_draw_roi.setChecked(self.worker.draw_roi)

		self.on_event(f"Plane setup: saved box {box}")
		self.worker.search_box = box
		self.stack.setCurrentIndex(0)
		self.findChild(QtWidgets.QDockWidget, "rightDock").show()
	
	def _apply_streams(self):
		want_fast  = self.chk_fast.isChecked()
		want_depth = self.chk_depth.isChecked()
		want_rgb   = self.chk_rgb.isChecked()

		# Disable depth/rgb checkboxes while in fast mode
		self.chk_depth.setEnabled(not want_fast)
		self.chk_rgb.setEnabled(not want_fast)

		# Request reconfigure in the worker thread
		self.worker.request_reconfig(want_depth, want_rgb, want_fast)
	
	def _on_rotate90_clicked(self):
		self.worker.rot_k = (self.worker.rot_k + 1) % 4
	
	def _on_toggle_record(self, v):
		v = bool(v)
		self.worker.enable_record = v

		# If the ReviewCapture object exists, flip its internal flag too
		rc = getattr(self.worker, "review", None)
		if rc is not None:
			rc.enabled = v

		self.on_event(f"Review capture {'ENABLED' if v else 'DISABLED'}")

	def _mk_wizard_btn(self, img_path: str, label: str, clicked_slot):
		text = f" {label} WIZARD"
		btn = QtWidgets.QPushButton(text)
		btn.setCursor(QtCore.Qt.PointingHandCursor)
		btn.setToolTip(text)

		# Left icon (relevant image)
		if img_path and os.path.exists(img_path):
			icon = QtGui.QIcon(img_path)
			btn.setIcon(icon)
			btn.setIconSize(QtCore.QSize(20, 20))

		# Optional trailing wizard glyph (right side background image)
		try:
			if os.path.exists(WIZARD_W):
				# space for right glyph; keep things neat
				btn.setStyleSheet(
					"QPushButton {"
					"  text-align: center;"
					"  padding: 6px 28px 6px 10px;"            
					f" background-image: url({WIZARD_W});"
					"  background-repeat: no-repeat;"
					"  background-position: right 6px center;"
					"}"
				)
			else:
				btn.setStyleSheet("QPushButton { text-align: center; padding: 6px 10px; }")
		except Exception:
			btn.setStyleSheet("QPushButton { text-align: center; padding: 6px 10px; }")

		if callable(clicked_slot):
			btn.clicked.connect(clicked_slot)
		return btn

	def _apply_band_range(self):
		lo = int(self.band_slider.lowerValue())
		hi = int(self.band_slider.upperValue())
		self.lbl_band_lo.setText(f"{lo} mm")
		self.lbl_band_hi.setText(f"{hi} mm")

		self.worker.depth_band = [min(lo, hi), max(lo, hi)]

	
	def _open_gantry_wizard(self):
		self.on_event("Launching Gantry Wizard…")
		try:
			# Resolve sim path relative to this file:
			here = pathlib.Path(__file__).resolve()
			sim_path = (here.parent.parent / "Simulation" / "gantry_sim.py").resolve()

			# If already running, do nothing (or bring to front later if you add IPC ping)
			if getattr(self, "_gantry_proc", None) and self._gantry_proc.poll() is None:
				self.on_event("Gantry Wizard already running.")
				return

			# Launch the sim as a separate Python process
			self._gantry_proc = subprocess.Popen([sys.executable, str(sim_path)])

			# Clean up if main UI exits
			if not hasattr(self, "_cleanup_procs_installed"):
				self._cleanup_procs_installed = True
				app = QtWidgets.QApplication.instance()
				if app:
					app.aboutToQuit.connect(self._kill_children)

		except Exception as e:
			self.on_event(f"Gantry Wizard launch failed: {e}")

	def _kill_children(self):
		try:
			if getattr(self, "_gantry_proc", None) and self._gantry_proc.poll() is None:
				self._gantry_proc.terminate()
		except Exception:
			pass

	def _open_ARM_Wizard(self):
		self.on_event("Launching Manipulator Wizard…")
		# TODO: hook into your manipulator simulation entrypoint here

	@QtCore.pyqtSlot(QtGui.QImage)
	def on_frame(self, qimg: QtGui.QImage):
		# Just hand it to the view; it will repaint to current widget size
		self.video.setImage(qimg)

	@QtCore.pyqtSlot(str)
	def on_status(self, s):
		self.cam_status.setText(s)

	@QtCore.pyqtSlot(str)
	def on_arduino_status(self, s):
		self.hw_io_label.setText(s)

	@QtCore.pyqtSlot(bool)
	def on_camera_ok(self, ok):
		if not ok:
			self.video.setPixmap(self.SEARCH_CARD.scaled(self.video.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

	@QtCore.pyqtSlot(str)
	def on_event(self, msg):
		ts = time.strftime("%H:%M:%S:%MS")
		self.log.appendPlainText(f"[{ts}] {msg}")
	
	@QtCore.pyqtSlot(bool, bool, bool)
	def on_fast_status(self, active, detection, tracking):
		"""Update fast mode indicator based on status."""
		if not active:
			# Not in fast mode - hide indicator and stop blinking
			self.fast_indicator.hide()
			self.fast_blink_timer.stop()
			return
		
		# Show indicator
		self.fast_indicator.show()
		
		if tracking:
			# Solid green when tracking
			self.fast_blink_timer.stop()
			self.fast_indicator.setStyleSheet(
				"QLabel { "
				"background-color: #00ff00; "
				"border-radius: 6px; "
				"border: 1px solid #00cc00; "
				"}"
			)
			self.fast_indicator.setToolTip("Fast mode: TRACKING")
		elif detection:
			self.fast_blink_timer.stop()
			self.fast_indicator.setStyleSheet(
				"QLabel { "
				"background-color: #ff00ff; "
				"border-radius: 6px; "
				"border: 1px solid #ffcc00; "
				"}"
			)
		else:
			# Blinking red when active but not tracking
			if not self.fast_blink_timer.isActive():
				self.fast_blink_timer.start()
			self.fast_indicator.setToolTip("Fast mode: SEARCHING")

	def _toggle_fast_blink(self):
		"""Toggle the fast mode indicator between red and dim."""
		self._fast_blink_state = not self._fast_blink_state
		
		if self._fast_blink_state:
			# Bright red
			self.fast_indicator.setStyleSheet(
				"QLabel { "
				"background-color: #ff0000; "
				"border-radius: 6px; "
				"border: 1px solid #cc0000; "
				"}"
			)
		else:
			# Dim red
			self.fast_indicator.setStyleSheet(
				"QLabel { "
				"background-color: #660000; "
				"border-radius: 6px; "
				"border: 1px solid #440000; "
				"}"
			)

	def _start_splash(self):
		"""Show and start the fade animation once the window has a real size."""
		if not hasattr(self, "_splash"):
			return

		# Cover the whole window
		self._splash.setGeometry(self.rect())
		self._splash.show()
		self._splash.raise_()

		if hasattr(self, "_logo_effect"):
			self._logo_effect.setOpacity(0.0)

		if self._splash_sound is not None:
			self._splash_sound.play()

		self._splash_anim.start()


	def _init_startup_splash(self):
		"""Create a full-window overlay that shows the logo with a fade-in/fade-out."""
		# Full-window child
		self._splash = QtWidgets.QWidget(self)
		self._splash.setAttribute(QtCore.Qt.WA_StyledBackground, True)
		self._splash.setStyleSheet("background-color: black;")
		self._splash.setAutoFillBackground(True)
		self._splash.hide()  # shown when we actually start the animation

		layout = QtWidgets.QVBoxLayout(self._splash)
		layout.setContentsMargins(0, 0, 0, 0)
		layout.setAlignment(QtCore.Qt.AlignCenter)

		self._splash_logo = QtWidgets.QLabel(self._splash)
		self._splash_logo.setAlignment(QtCore.Qt.AlignCenter)

		# Use white logo if available, fall back to colour
		logo_path = W_LOGO_PATH if os.path.exists(W_LOGO_PATH) else B_LOGO_PATH
		if os.path.exists(logo_path):
			pm = QtGui.QPixmap(logo_path)
			pm = pm.scaled(400, 400, QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation)
			self._splash_logo.setPixmap(pm)
		else:
			self._splash_logo.setText("DEADSHOT")
			self._splash_logo.setStyleSheet("color: white; font-size: 32px;")

		layout.addWidget(self._splash_logo)

		# Only fade the logo, not the whole overlay
		self._logo_effect = QtWidgets.QGraphicsOpacityEffect(self._splash_logo)
		self._splash_logo.setGraphicsEffect(self._logo_effect)
		self._logo_effect.setOpacity(0.0)  # logo starts invisible

		# Animation: 1s fade-in, 1s hold, 1s fade-out (≈3 seconds total)
		self._splash_anim = QtCore.QSequentialAnimationGroup(self)

		fade_in_logo = QtCore.QPropertyAnimation(self._logo_effect, b"opacity", self)
		fade_in_logo.setDuration(2000)
		fade_in_logo.setStartValue(0.0)
		fade_in_logo.setEndValue(1.0)

		pause = QtCore.QPauseAnimation(1000, self)

		fade_out_logo = QtCore.QPropertyAnimation(self._logo_effect, b"opacity", self)
		fade_out_logo.setDuration(1500)
		fade_out_logo.setStartValue(1.0)
		fade_out_logo.setEndValue(0.0)

		self._splash_anim.addAnimation(fade_in_logo)
		self._splash_anim.addAnimation(pause)
		self._splash_anim.addAnimation(fade_out_logo)
		self._splash_anim.finished.connect(self._splash.hide)

		self._splash_sound = None
		try:		
			sound_path = os.path.join("Assets", "SFX_trimmed.wav") 
			if os.path.exists(sound_path):
				self._splash_sound = QtMultimedia.QSoundEffect(self)
				self._splash_sound.setSource(QtCore.QUrl.fromLocalFile(sound_path))
				self._splash_sound.setVolume(0.9)
		except Exception:
			self._splash_sound = None


def main():
    app = QtWidgets.QApplication(sys.argv)
    apply_dark_theme(app)
    
    # Force black background at app level
    app_palette = app.palette()
    app_palette.setColor(QtGui.QPalette.Window, QtGui.QColor(0, 0, 0))
    app_palette.setColor(QtGui.QPalette.Base, QtGui.QColor(0, 0, 0))
    app.setPalette(app_palette)
    
    win = MainWindow()
    win.resize(1200, 700)
    
    # DON'T show yet - let it render once while hidden
    win.hide()
    app.processEvents()  # Force processing of paint events
    
    # Now show it
    win.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
	main()