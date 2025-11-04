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

from Ball_Tracking.ekf import KalmanFilter3D, EKF3DDrag, BallisticLSQ
from Ball_Tracking.review_wizard import ReviewWizard, ReviewCapture
from Ball_Tracking.plane_wizard import PlaneSetupWizard, TablePlane
from Ball_Tracking.graphics_objects import AspectImageView, BackgroundLogo, CollapsibleCard, RangeSlider, _apply_overlays, _apply_rotation, _as_np, _compute_cloud, _hstack_same_height, _map_px_for_display, _valid_frame, apply_dark_theme, make_card, bgr_np_to_qimage, _roi_colouring, qimage_to_bgr_np
from Ball_Tracking.plane_math import _roi_mask_extended_h, _roi_mask_points_world, backproject_px_to_cam, depth_px_to_world, overlay_plane_and_roi_on_bgr_po, colourise_depth, plane_poly_px_from_overlay, roi_mask_points_world
from Communications.ipc import ControlListener, InterceptPublisher, InterceptSender, UiStatusPublisher

# =========================== CONFIG ===========================
SEND_TO_ARDUINO_DEFAULT = False
SERIAL_PORT = "COM6"
SERIAL_BAUD = 115200

# Catch plane (n·p + d = 0)
BETA_DRAG = 0.02

# Detection
DEPTH_TOLERANCE_MM = 15
INIT_MIN_RADIUS_PX = 5
INIT_SEARCH_CIRCLE_PX = 70
SEARCH_RADIUS_PX = 30

PINGPONG_RADIUS_MM = 20.0  # 40mm diameter
PINGPONG_RADIUS_TOLERANCE = 0.3  # 30% tolerance
MIN_UPWARD_VELOCITY = 0.1  # m/s minimum upward velocity
MAX_DETECTION_DISTANCE_MM = 100  # Maximum distance between consecutive detections
RADIUS_CONSISTENCY_THRESHOLD = 0.2  # 20% variation allowed in radius between frames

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


# IPC rate limit
IPC_MIN_PERIOD_S = 1.0 / 30.0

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

# ============================================================

# Distance from prediction
'''Another difference with D415 is that its projector component is always on, whilst the projector on D435 / D435i pulses in line with exposure. You can enable a setting called Emitter Always On to keep the projector always on so that it replicates the behaviour of the D415's projector.

The camera can be set for regional light operating frequencies of 50 Hz by setting the Power Line Frequency option to 50. If this does not work for you then you can set the FPS speed to the closest matching frequency to the operating frequency of the lights. The nearest FPS to 50 Hz would be 60 FPS, though it would not be an ideal match due to the 10 Hz difference.'''

'''Medium Density'''

'''Increasing the camera's Laser Power setting to its maximum value of '360' or using an external pattern projector with a higher power output / range can help with this.'''

'''Fluorescent lights such as the ceiling strip-lights in RGB image 2 can also cause interference, as they contain hot gases that flicker at frequencies that are difficult to see with the human eye. They can be compensated for by setting the RGB option Power Line Frequency to 30, 50 or 60 (Hz) depending on what the power frequency is in your country. For example, in Europe it is typically 50, whilst North America is 60. The link below has a list of the frequencies for each country.'''

'''swap camera dir'''
# =================== Core tracking worker (QThread) ===============
class CameraWorker(QtCore.QThread):
	frame = QtCore.pyqtSignal(QtGui.QImage)     # live frame for display
	status = QtCore.pyqtSignal(str)             # status line
	event = QtCore.pyqtSignal(str)              # log events
	camera_ok = QtCore.pyqtSignal(bool)         # camera connection
	fast_ok = QtCore.pyqtSignal(bool)         	# fast connection
	rgb_for_wizard = QtCore.pyqtSignal(QtGui.QImage)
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

		self.spatial = None
		self.temporal = None
		self.holes = None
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

		# Arduino sender (toggle from UI)
		self.send_to_arduino = SEND_TO_ARDUINO_DEFAULT
		self.serial_sender = InterceptSender(self.send_to_arduino, SERIAL_PORT, SERIAL_BAUD)
		self.status_pub = UiStatusPublisher()

		# RealSense pipeline
		self.pipeline = None
		self.depth_scale = 0.001
		self.intrinsics = None
		self.color_intrinsics = None
		self.has_rgb = False

		# EKF & detection state
		self.detector_mode = "Standard"
		self.predictor_mode = "kf_linear"  # Options: "kf_linear", "kf_nodrag", "ekf_quadratic", "lsq"
		self.tracker = None
		self.tracker_observations = deque(maxlen=32)
		self.validated_detection = False
		self.tracker_initialized = False
		self.ball_centers_px = []
		self.trajectory_points = [] 
		self.ball_depth_mm = 0.0
		self.calib_radius_px = None
		self.calib_depth_mm = None

		self.det_state = "IDLE"      	# "IDLE" | "PENDING" | "TRACKING"
		self.hit_streak = 0          	# consecutive confirmed hits
		self.miss_streak = 0         	# consecutive misses (resets on hit)
		self.detect_started_t = 0.0  	# when we entered PENDING
		self.v_hist = deque(maxlen=16)
		self.pos_hist = deque(maxlen=16)  # keep a short trail for velocity/validation
		self.VALIDATION_MIN_HITS = 3      # require 3 consecutive hits to validate
		self.PENDING_TIMEOUT_S = 1.0      # if not validated within 1.0 s, reset
		self.LOSE_AFTER_MISSES = 30        # misses to drop TRACKING
		self.PENDING_MISS_LIMIT = 2       # misses to drop PENDING

		#? Test
		self.do_blob_expansion = False

		# Review
		self.save_detection_debug = True
		self.review = None
		
		# --- Review pre/post buffers (±1s) ---
		self._prebuf = deque(maxlen=int(50)) 
		self._postroll_until = 0.0

		self.SEARCH_CARD = cv2.imread(SEARCH_IM)

	# ---------- Public setters from UI ----------

	def set_send_arduino(self, enabled: bool):
		self.send_to_arduino = bool(enabled)
		# reopen serial if needed
		try:
			self.serial_sender.close()
		except Exception:
			pass
		self.serial_sender = InterceptSender(self.send_to_arduino, SERIAL_PORT, SERIAL_BAUD)

		self.status_pub.publish(send_to_arduino=self.send_to_arduino,
								mirror_mode=self.send_to_arduino,
								plane_w_mm=self.plane.width_m, plane_l_mm=self.plane.length_m)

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

			# # Apply RS filters if available
			# try:
				# if self.temporal: depth_frame = self.temporal.process(depth_frame)
				# if self.spatial:  depth_frame = self.spatial.process(depth_frame)
				# if self.holes:    depth_frame = self.holes.process(depth_frame)
			# except Exception:
			# 	pass

			# Compose Frames
			if 1:
				show_bgr = None
				c_bgr = None
				po = self.plane
				ro = self.roi_dict
				cloud = self._last_cloud

				if self.view_mode == "Fast":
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
					"intercept_t": None,
					"intercept_xyz": None,
					"tracker_state": None,
					"dt": EKF_DT,
					"ekf_pred": None,
					"ekf_state": None,
					"trajectory_px": None,
					"debug": {} if self.save_detection_debug else None
				}
				debug_dict = {} if self.save_detection_debug else None

				if self.track:
					# ---- STATE: IDLE ----
					if self.det_state == "IDLE":
						# try to seed
						if self.save_detection_debug:
							debug_dict = {
								"state": "IDLE",
								"depth_band": list(self.depth_band),
								"search_params": {
									"init_search_circle_px": INIT_SEARCH_CIRCLE_PX,
									"init_min_radius_px": INIT_MIN_RADIUS_PX
								}
							}

						seed, xyz_p = self._global_detect(depth_u16)
						if seed is not None:
							(cx, cy), r_px, depth_mm = seed
							self.calib_radius_px = int(r_px)
							self.ball_depth_mm   = float(depth_mm)
							self.calib_depth_mm  = float(depth_mm)
							self.pos_hist.clear()
							self.v_hist.clear()
							self.trajectory_points = []
							self.pos_hist.append((cx, cy))
							self.v_hist.append(depth_mm / 1000.0)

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
							

					# ---- STATE: PENDING (build confidence + initialize EKF) ----
					elif self.det_state == "PENDING":
						# pixel-velocity prediction from last 2 positions
						pred = self.fallback_pixel_vel()

						# generous search/tolerance while pending
						debug_dict = {
							"state": "PENDING",
							"prediction": pred,
							"pos_history": list(self.pos_hist[-1]),
							"ball_depth_mm": self.ball_depth_mm,
							"calib_radius_px": self.calib_radius_px,
							"stages":  []
						} if self.save_detection_debug else None

						for i in range(3):
							stage_debug = {} if debug_dict is not None else None

							search_radius_px=40*(i+1) 
							depth_tol_mm=80*(i+1)
							cxy, depth_mm, exp_r, xyz_p = self._pending_detector(depth_u16, self.pos_hist[-1], pred, self.ball_depth_mm, self.v_hist[-1], self.calib_radius_px, search_radius_px, depth_tol_mm)
							
							if debug_dict is not None:
								stage_debug["stage_number"] = i
								stage_debug["params"] = {"search_radius_px": search_radius_px, "depth_tol_mm": depth_tol_mm}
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
							self.v_hist.append(depth_mm / 1000.0)
							
							now = time.time()
							if xyz_p is not None:
								self.tracker_observations.append((now, np.asarray(xyz_p, float)))
							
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

								if not ok_consecutive:
									print("Failed to enter tracking consec.")
								if not ok_any4:
									print("Failed any 4")

								if (ok_consecutive or ok_any4) and not self.tracker_initialized:
									if self._initialize_tracker_from_observations():
										self.det_state = "TRACKING"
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
							self.miss_streak += 1

						# Time out PENDING if we haven't validated in time or too many misses
						if (time.time() - self.detect_started_t) > self.PENDING_TIMEOUT_S or self.miss_streak >= self.PENDING_MISS_LIMIT:
							self.det_state = "IDLE"
							self.validated_detection = False
							self.tracker_initialized = False
							self.hit_streak = 0
							self.miss_streak = 0
							self.pos_hist.clear()
							self.v_hist.clear()
							self.tracker_observations.clear()
							self.trajectory_points = []

					# ---- STATE: TRACKING (validated, tracker active) ----
					elif self.det_state == "TRACKING":
						pred_depth_mm = None
						now = time.time()

						if self.tracker is not None:
							if 1: # PREDICTION
								try:
									self.tracker.predict(t_abs=now)
									p_pred = self.tracker.x[:3]
									pred_depth_mm = 1000.0 * float(np.linalg.norm(p_pred))
									
									# Project to pixels
									pred_px = rs.rs2_project_point_to_pixel(self.intrinsics, p_pred.tolist())
									pred_px = (int(np.clip(pred_px[0], 0, base_w-1)), 
											int(np.clip(pred_px[1], 0, base_h-1)))
								except Exception as e:
									print(e)
									# Fallback to simple pixel velocity
									pred_px = self.fallback_pixel_vel()
								
								meta["pred_px"] = pred_px
								meta["ekf_pred"] = p_pred
								meta["tracker_state"] = self.tracker.x.tolist() if p_pred is not None else None
								meta["pred_r"] = self.calib_radius_px
								meta["pred_depth"] = pred_depth_mm
								debug_dict = {
									"state": "TRACKING",
									"pos_history": list(self.pos_hist[-1]),
									"ball_depth": self.ball_depth_mm,

								} if self.save_detection_debug else None
								
							
							if 1: # TRAJECTORY + INTERCEPT
								# Compute and store trajectory
								stop_on_plane = None      
								if self.plane is not None:
									stop_on_plane = (np.asarray(self.plane.n, float).reshape(3),
													float(self.plane.d))
								self.trajectory_points = self.tracker.simulate_trajectory(T=2.0, step=0.05, stop_on_plane=stop_on_plane, return_on_cross=True)
								meta["trajectory_px"] = self.trajectory_points.copy()
								
								# Predict intercept with plane
								if self.plane is not None:
									n_use = np.asarray(self.plane.n, float).reshape(3)
									d_use = float(self.plane.d)
									t_hit, p_hit = self.tracker.predict_intercept_with_plane(n_use, d_use, t_max=2.0)
									
									
									if t_hit is not None and p_hit is not None:
										intercept_uv = (p_hit - self.plane.p0) @ self.plane.R_w
										print("x: ",float(intercept_uv[0])*1000.0+450.0)
										print("y: ",float(intercept_uv[1])*1000.0+450.0)
										meta["intercept_t"] = float(t_hit)
										meta["intercept_xyz"] = [float(p_hit[0]), float(p_hit[1]), float(p_hit[2])]
										
										# Publish to IPC and Arduino whenever we have an intercept in LIVE mode
										if authority == "LIVE":
											# Send to IPC (for simulation)
											if self.itc_pub and (now - self.last_pub_ts) >= IPC_MIN_PERIOD_S:
												try:
													self.itc_pub.publish(
														x_mm=float(intercept_uv[0])*1000.0+450.0,
														y_mm=float(intercept_uv[1])*1000.0+450.0,
														t_hit_s=float(t_hit),
														source="tracker"
													)
													self.last_pub_ts = now
												except Exception as e:
													self.event.emit(f"[IPC] publish failed: {e}")
											
											# Send to Arduino (if enabled)
											if self.send_to_arduino:
												self.serial_sender.send(p_hit[0], p_hit[1], t_hit)
						else:
							# No EKF yet, use simple prediction
							pred_px = self.fallback_pixel_vel()
							meta["pred_px"] = (int(pred_px[0]), int(pred_px[1]))

						# Focused Extraction from Depth Feed
						cxy, depth_mm, exp_r, xyz_p = self._tracking_detector_scheduler(depth_u16, self.pos_hist[-1], pred_px, self.calib_radius_px, self.ball_depth_mm, pred_depth_mm, base_w, base_h, debug_dict=debug_dict)
						if debug_dict and meta.get("debug") is not None:
							meta["debug"] = debug_dict
						# print("exp_r: ", exp_r)

						if exp_r is not None: 
							self.calib_radius_px = exp_r
						
						if cxy is not None and depth_mm is not None:
							cx, cy = cxy
							depth_m = depth_mm / 1000.0
							
							# Update tracker with measurement                     
							if self.tracker is not None and self.tracker_initialized: 
								try:
									meas_p3d = np.asarray(xyz_p, float)
									self.tracker.update_xyz(meas_p3d, gate_alpha=GATE_ALPHA, t_abs=now)
									
									# Also add to observation buffer for LSQ
									if self.predictor_mode == "lsq":
										self.tracker_observations.append((now, meas_p3d))
								except Exception as e:
									self.event.emit(f"EKF update failed: {e}")
							
							self.ball_depth_mm = float(depth_mm)
							self.pos_hist.append((cx, cy))
							self.v_hist.append(depth_m)
							self.miss_streak = 0

							meta["meas_px"] = (cx, cy)
							meta["meas_r"] = exp_r
							meta["meas_xyz"] = xyz_p
							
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
							self.miss_streak += 1
							
							# Even without detection, still draw predicted trajectory
							if show_bgr is not None and self.view_mode != "Fast" and len(self.trajectory_points) > 1:
								for i in range(len(self.trajectory_points) - 1):
									p1 = self.trajectory_points[i]
									p2 = self.trajectory_points[i + 1]
									dp1x, dp1y = _map_px_for_display(self.rot_k, p1[0], p1[1], base_w, base_h)
									dp2x, dp2y = _map_px_for_display(self.rot_k, p2[0], p2[1], base_w, base_h)
									h_img, w_img = show_bgr.shape[:2]
									if (0 <= dp1x < w_img and 0 <= dp1y < h_img and 
										0 <= dp2x < w_img and 0 <= dp2y < h_img):
										cv2.line(show_bgr, (int(dp1x), int(dp1y)), (int(dp2x), int(dp2y)), 
												(255, 128, 0), 1, cv2.LINE_AA)  # Orange when no detection
							
							if self.miss_streak >= self.LOSE_AFTER_MISSES:
								# start post-roll then drop back to IDLE
								if self.enable_record and self.review and self.review.active:
									self._postroll_until = time.time() + 1
								self.det_state = "IDLE"
								self.validated_detection = False
								self.tracker_initialized = False
								self.tracker = None
								self.hit_streak = 0
								self.miss_streak = 0
								self.pos_hist.clear()
								self.v_hist.clear()
								self.trajectory_points = []
								self.event.emit("Ball lost - EKF reset")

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
									self.review.stop_and_render()
								except Exception:
									pass
								self._postroll_until = 0.0
						else:
							# normal ticking while recording (during pre/detect/track)
							self.review.tick(depth_u16, meta)
				
				pend = self.det_state == "PENDING"
				self.fast_status.emit(True, pend, self.validated_detection)
			
			if (show_bgr is not None) and (self.view_mode != "Fast"):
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

			fps_txt = f"{self._fps_ema:0.1f} FPS" if self._fps_ema else "— FPS"
			self.status.emit(f"Authority: {authority} | Arduino: {'ON' if self.send_to_arduino else 'OFF'} | {fps_txt}")

		# cleanup
		try:
			if self.enable_record and self.review and self.review.active:
				self.review.stop_and_render()
		except Exception:
			pass
		self._close_camera()
		self.serial_sender.close()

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
				fps=1.0/EKF_DT,
				keep_every=1,
				depth_scale=self.depth_scale,
				intrinsics=self.intrinsics,
				detect_type=self.detector_mode,
				out_dir=REVIEW_OUT_DIR
			)

			if self.plane is not None:
				try:
					self.review.set_table_plane(self.plane, self.roi_dict, self.detector_mode)
				except Exception as e:
					print(e)
					pass

			# EXPLORE LATER
			# RealSense post-processing filters to reduce speckle & holes
			# try:
			self.spatial = rs.spatial_filter()   # edge-preserving spatial
			self.temporal = rs.temporal_filter() # temporal filter
			# self.holes = rs.hole_filling_filter()
			# except Exception:
			# self.spatial = self.temporal = self.holes = None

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
			self.pc = None
			self._last_cloud = None
			# Let the UI know the camera is now “down”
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
	
	# --------- Detectors ----------------
	# def _dt_detect_circle_in_depth(self, depth_u16):
	# 	depth_mm = depth_u16 * self.depth_scale * 1000.0
	# 	mask = np.zeros_like(depth_u16, np.uint8)

	# 	np.putmask(mask, 
	# 		 ((depth_mm > self.depth_band[0]) & 
	#  		  (depth_mm < self.depth_band[1])), 255)

	# 	mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5,5), np.uint8))
	# 	cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

	# 	best = None; best_circ = 0.0; min_circ = 0.2; best_xyz = None
	# 	for cnt in cnts:
	# 		(cx, cy), r = cv2.minEnclosingCircle(cnt)
	# 		P_cam = depth_px_to_world(depth_u16, cx, cy, self.depth_scale, self.intrinsics, k=1)
	# 		in_roi, _ = _roi_mask_points_world(P_cam, self.plane, self.roi_dict)
			
	# 		if np.any(in_roi):
	# 			# print('SOMETHING')
	# 			area = cv2.contourArea(cnt)
	# 			per = cv2.arcLength(cnt, True)
	# 			circ = 4*np.pi*area/(per*per) if per>0 else 0.0
	# 			if circ <= min_circ or circ <= best_circ: continue
	# 			m = np.zeros_like(depth_u16, np.uint8)
	# 			cv2.drawContours(m, [cnt], 0, 255, -1)
	# 			vals = depth_mm[m==255]; vals = vals[vals>0]
	# 			if vals.size == 0: continue
	# 			best = ((int(cx),int(cy)), int(r), float(np.median(vals)))
	# 			best_xyz = P_cam
	# 			best_circ = circ

	# 	return best, best_xyz  # (center(x,y), radius_px, depth_mm) or None

	def _global_detect(self, depth_u16):
		depth_mm = depth_u16.astype(np.float32) * float(self.depth_scale) * 1000.0

		# 1) Depth band (binary)
		band_lo, band_hi = float(self.depth_band[0]), float(self.depth_band[1])
		mask = np.zeros_like(depth_u16, np.uint8)
		np.putmask(mask, ((depth_mm > band_lo) & (depth_mm < band_hi)), 255)

		# Light cleanup (keeps small objects; avoids merging big regions too early)
		mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))

		# 2) Connected components (fast blob stats)
		num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)

		best = None
		best_xyz = None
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

		return best, best_xyz

	def _tracking_detector_scheduler(self, depth_u16, last_px, pred_px, calib_r_px, depth_mm, pred_depth_mm, base_w, base_h, debug_dict=None):

		stages = [
			dict(search_radius_px= max(24, int(2*calib_r_px)), depth_tol_mm=100),
			dict(search_radius_px= 60, depth_tol_mm=200),
			dict(search_radius_px=100, depth_tol_mm=500),
		]
		# Ensure we stay on-frame
		pred_px = (int(np.clip(pred_px[0], 0, base_w-1)), int(np.clip(pred_px[1], 0, base_h-1)))

		if debug_dict is not None:
			debug_dict["stages"] = []
	
		for stage_idx, st in enumerate(stages):
			stage_debug = {} if debug_dict is not None else None
			
			cxy, depth_mm, exp_r, xyz_p = self._tracking_detector(
				depth_u16, last_px, pred_px, depth_mm, pred_depth_mm, calib_r_px,
				search_radius_px=st["search_radius_px"],
				depth_tol_mm=st["depth_tol_mm"]
			)
			
			if debug_dict is not None:
				stage_debug["stage_number"] = stage_idx
				stage_debug["params"] = st
				debug_dict["stages"].append(stage_debug)
			
			if cxy is not None and depth_mm is not None:
				if debug_dict is not None:
					debug_dict["successful_stage"] = stage_idx
				return cxy, depth_mm, exp_r, xyz_p
		
		if debug_dict is not None:
			debug_dict["successful_stage"] = None
		
		return None, None, None, None

	def _tracking_detector(self, depth_u16, last_px, pred_xy, ball_depth_mm,
                       pred_depth_mm, expected_r_px, search_radius_px=200,
                       depth_tol_mm=15):
		"""
		TRACKING detector:
		- Same pipeline as _global_detect:
			band -> open -> CC-with-stats -> mean-depth -> physics radius ->
			2x diameter bbox cap -> ROI@centroid -> contour+circularity -> score
		- Extras for tracking:
			* constrained by a search disc around pred_xy
			* candidate score also includes distance to pred
		- No blob expansion/refinement.
		Returns: (found_cxy, final_depth_mm, r_phys_px, found_xyz) or (None,...)
		"""
		# --- Depth -> mm
		depth_mm = depth_u16.astype(np.float32) * float(self.depth_scale) * 1000.0
		H, W = depth_u16.shape

		# Use EKF predicted depth if we have it; this recentres the band
		center_mm = float(pred_depth_mm) if (pred_depth_mm is not None and pred_depth_mm > 0) else float(ball_depth_mm)
		band_lo, band_hi = (center_mm - float(depth_tol_mm)), (center_mm + float(depth_tol_mm))

		# --- 1) Depth band (same as global)
		band = ((depth_mm > band_lo) & (depth_mm < band_hi)).astype(np.uint8) * 255
		band = cv2.morphologyEx(band, cv2.MORPH_OPEN, np.ones((3,3), np.uint8))

		# --- 2) Search disc (centre = pred, pad by motion vs last so we don’t miss)
		dx, dy = float(pred_xy[0] - last_px[0]), float(pred_xy[1] - last_px[1])
		d_pix = float(np.hypot(dx, dy))
		sr = int(max(search_radius_px, d_pix + 2.0*float(expected_r_px), 40))

		px = int(np.clip(pred_xy[0], 0, W-1))
		py = int(np.clip(pred_xy[1], 0, H-1))

		disc = np.zeros_like(band, np.uint8)
		cv2.circle(disc, (px, py), sr, 255, -1)

		mask = cv2.bitwise_and(band, disc)

		# --- 3) Physics radius clamp + 2x diameter cap base
		r_phys_hint = self._expected_ball_radius_px(center_mm) or float(expected_r_px)
		r_phys_hint = float(np.clip(r_phys_hint, 3.0, 80.0))  # robust clamp
		diam_hint  = 2.0 * r_phys_hint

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
			if max(float(w_bb), float(h_bb)) > (2.0 * diam_hint):
				continue

			comp_mask = (labels == lab).astype(np.uint8)

			# Mean depth per component (same as global)
			mean_depth = cv2.mean(depth_mm, comp_mask)[0]
			if not (band_lo <= mean_depth <= band_hi):
				continue

			# Physics radius from mean depth for THIS component (same as global)
			r_phys = self._expected_ball_radius_px(mean_depth) or r_phys_hint
			r_phys = float(np.clip(r_phys, 3.0, 80.0))
			diam_phys  = 2.0 * r_phys
			max_extent = 2.0 * diam_phys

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
			err_d  = d_pred / max(1.0, r_phys)  # normalize by size

			score = (1.0 * err_r) + (0.5 * r_phys * err_d)

			if score < best_score:
				best_score = score
				best_cnt   = cnt
				found_cxy  = (int(round(cx_fit)), int(round(cy_fit)))
				found_xyz  = P_cam
				r_phys_win = r_phys  # remember the physics radius we used here

		if best_cnt is None or found_cxy is None:
			return None, None, None, None

		# --- 5) Final depth = median inside accepted component (same as global option)
		m = np.zeros_like(mask, np.uint8)
		cv2.drawContours(m, [best_cnt], -1, 255, -1)
		vals = depth_mm[m == 255]
		vals = vals[(vals > band_lo) & (vals < band_hi)]
		if vals.size == 0:
			return None, None, None, None

		final_depth = float(np.median(vals))
		return found_cxy, final_depth, float(r_phys_win), found_xyz
	

	def _pending_detector(self, depth_u16, last_px, pred_xy, ball_depth_mm, prev_depth,
                      expected_r_px, search_radius_px=200, depth_tol_mm=15):
		"""
		PENDING detector: same logic as _global_detect but constrained by
		a search disc (and optional upward gate). No blob expansion used.
		Returns: (found_cxy, final_depth_mm, r_phys_px, found_xyz) or (None,...)
		"""
		# --- Depth to mm
		depth_mm = depth_u16.astype(np.float32) * float(self.depth_scale) * 1000.0
		H, W = depth_u16.shape

		# --- 1) Depth band (same as global)
		band_lo, band_hi = float(ball_depth_mm - depth_tol_mm), float(ball_depth_mm + depth_tol_mm)
		band = ((depth_mm > band_lo) & (depth_mm < band_hi)).astype(np.uint8) * 255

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

			prev_xyz = backproject_px_to_cam(float(last_px[0]), float(last_px[1]), prev_depth, self.intrinsics)
			if prev_xyz is not None and found_xyz is not None:
				prev_xyz = np.asarray(prev_xyz, dtype=float).reshape(3)
				curr_xyz = np.asarray(found_xyz, dtype=float).reshape(3)
				if np.isfinite(prev_xyz).all() and np.isfinite(curr_xyz).all():
					jump_m = float(np.linalg.norm(curr_xyz - prev_xyz))
					if jump_m > 1.0:
						print(f"[PENDING] Reject: XYZ jump {jump_m:.3f} m > 1.0 m")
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

	# def _pending_detector(self, depth_u16, last_px, pred_xy, ball_depth_mm, expected_r_px, search_radius_px=200, depth_tol_mm=15):
	# 	depth_mm = depth_u16 * self.depth_scale * 1000.0
	# 	band = ((depth_mm > (ball_depth_mm - depth_tol_mm)) &
	# 			(depth_mm < (ball_depth_mm + depth_tol_mm))).astype(np.uint8)*255
		
	# 	#? VERIFY ME
	# 	if pred_xy[1] > last_px[1]: search_px = pred_xy
	# 	else: search_px = last_px

	# 	h, w = depth_u16.shape
	# 	px = int(np.clip(search_px[0], 0, w-1)); py = int(np.clip(search_px[1], 0, h-1))
	# 	disc = np.zeros_like(band); cv2.circle(disc, (px,py), int(search_radius_px), 255, -1)
	# 	mask = cv2.bitwise_and(band, disc)

	# 	cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	# 	best_cnt, best_score, found_cxy, found_xyz = None, 1e9, None, None
	# 	backup = None
	# 	print(f'Detected {len(cnts)} conts')
	# 	for c in cnts:
	# 		# area = cv2.contourArea(c)
	# 		(x,y), r = cv2.minEnclosingCircle(c)
	# 		P_cam = depth_px_to_world(depth_u16, x, y, self.depth_scale, self.intrinsics, k=1)
	# 		if r <= 0: continue
	# 		in_roi, _ = _roi_mask_points_world(P_cam, self.plane, self.roi_dict)

	# 		if np.any(in_roi):
	# 			if y > last_px[1]:
	# 				if self.do_blob_expansion:
	# 					refined = self.refine_blob_from_seed(band, (x,y), r_hint_px=r, r_max_px=int(2*search_radius_px))
	# 					if refined[0] is not None:
	# 						(x, y), r, c_mask, c = refined
	# 						P_cam = depth_px_to_world(depth_u16, x, y, self.depth_scale, self.intrinsics, k=1)

	# 				err = abs(r - expected_r_px)
	# 				if err < best_score:
	# 					best_score = err; best_cnt = c; found_cxy = (int(x), int(y)); found_xyz = P_cam
	# 			else:
	# 				backup = {"best_cnt": c,
	# 		   				  "found_cxy": (int(x), int(y)),
	# 						  "found_xyz": P_cam,
	# 						  "r": r}

	# 	if best_cnt is None or found_cxy is None:
	# 		if backup is None:
	# 			return None, None, None, None
	# 		else:
	# 			print('Using blob below.')
	# 			best_cnt = backup['best_cnt']; found_cxy = backup['found_cxy']; found_xyz = backup['found_xyz']; r = backup['r']

	# 	m = np.zeros_like(mask); cv2.drawContours(m, [best_cnt], -1, 255, -1)
	# 	vals = depth_mm[m==255]
	# 	vals = vals[(vals > (ball_depth_mm - depth_tol_mm)) & (vals < (ball_depth_mm + depth_tol_mm))]
	# 	if vals.size == 0: return None, None, None, None
	# 	return found_cxy, float(np.median(vals)), r, found_xyz
	
	def refine_blob_from_seed(self, band, seed_xy, r_hint_px, r_max_px=None, min_area_frac=0.25, max_area_frac=2.0):
		"""
		depth_u16: full depth image in mm (uint16)
		seed_xy: (cx, cy) from tight ROI stage
		z_mm, tol_mm: ball depth band center & half-width, in mm
		r_hint_px: expected radius in px
		r_max_px: optional hard cap on blob extent (guard against leaks)
		reject_below_y: if set, drop any pixels with y > this (hand-rejection while Pending)
		Returns: (center_xy, radius_px, inlier_mask, contour)
		"""
		H, W = band.shape[:2]
		cx, cy = int(seed_xy[0]), int(seed_xy[1])

		# 2) Connected component that contains the seed
		# (fast path) Limit labeling to a loose bounding box first using distance cap
		if r_max_px is None: r_max_px = int(max(3*r_hint_px, 60))
		x0 = max(0, cx - r_max_px); x1 = min(W, cx + r_max_px + 1)
		y0 = max(0, cy - r_max_px); y1 = min(H, cy + r_max_px + 1)
		band_roi = band[y0:y1, x0:x1]

		if band_roi.sum() == 0:
			return None, None, None, None

		# Label connected components in ROI and select the one containing the seed
		num, labels, stats, centroids = cv2.connectedComponentsWithStats(band_roi.astype(np.uint8), connectivity=8)
		seed_lbl = labels[cy - y0, cx - x0]
		if seed_lbl == 0:
			return None, None, None, None  # seed not in band (rare race)

		comp_mask_roi = (labels == seed_lbl)
		# Optional: if ROI cut the blob, expand to full image via floodFill to be thorough
		# Build a mask with 1-pixel border as required by floodFill
		flood_mask = np.zeros((H+2, W+2), np.uint8)
		# Only allow growth where band==1
		flood_mask[1+y0:1+y1, 1+x0:1+x1] = comp_mask_roi.astype(np.uint8) * 2  # 2=free to fill
		# Seed for floodFill is the original seed
		seed_pt = (cx, cy)
		# floodFill requires an image; we clone a small dummy and constrain with mask (value 0/1)
		dummy = np.zeros((H, W), np.uint8)
		# Flags: 4- or 8-connectivity (choose 8), fixed range, new mask fill value=1
		cv2.floodFill(dummy, flood_mask, seed_pt, newVal=1,
					loDiff=0, upDiff=0,
					flags=(8 | (1 << 16) | cv2.FLOODFILL_MASK_ONLY))
		# Now, flood_mask==1 (inside) marks the recovered component
		comp_mask_full = (flood_mask[1:H+1, 1:W+1] == 1).astype(np.uint8)

		# 3) Area sanity (avoid leaking into table at similar depth)
		exp_area = np.pi * (r_hint_px**2)
		area = int(comp_mask_full.sum())
		if area < int(min_area_frac*exp_area) or area > int(max_area_frac*exp_area):
			return None, None, None, None

		# 4) Contour & circle fit for center/radius
		cnts, _ = cv2.findContours(comp_mask_full, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
		if not cnts:
			return None, None, None, None
		# Largest blob (there should be only one)
		best_cnt = max(cnts, key=cv2.contourArea)
		(cx_fit, cy_fit), r_fit = cv2.minEnclosingCircle(best_cnt)

		return (float(cx_fit), float(cy_fit)), float(r_fit), comp_mask_full, best_cnt

	
	# ----------- New validation methods -----------
	def _validate_ball_radius(self, depth_mm: float, radius_px: float) -> bool:
		"""Validate if detected radius matches ping pong ball size."""
		if self.intrinsics is None:
			return True  # Can't validate without intrinsics
		
		# Calculate expected radius in pixels for a ping pong ball at this depth
		depth_m = depth_mm / 1000.0
		expected_radius_px = (PINGPONG_RADIUS_MM / 1000.0) * self.intrinsics.fx / depth_m
		
		# Check if detected radius is within tolerance
		min_radius = expected_radius_px * (1 - PINGPONG_RADIUS_TOLERANCE)
		max_radius = expected_radius_px * (1 + PINGPONG_RADIUS_TOLERANCE)
		
		return min_radius <= radius_px <= max_radius

	def _validate_pending_detection(self, cxy: tuple, depth_mm: float, radius_px: float) -> bool:
		"""Validate detection during PENDING state."""
		cx, cy = cxy
		
		# Check radius consistency
		if len(self.radius_hist) > 0:
			avg_radius = np.mean(list(self.radius_hist))
			radius_change = abs(radius_px - avg_radius) / avg_radius
			if radius_change > RADIUS_CONSISTENCY_THRESHOLD:
				return False
		
		# Check upward motion (ball should be going up in PENDING)
		if len(self.pos_hist) >= 2:
			last_y = self.pos_hist[-1][1]
			if cy >= last_y:  # Not moving upward
				return False
		
		# Check distance from last detection
		if len(self.pos_hist) > 0:
			last_cx, last_cy = self.pos_hist[-1]
			pixel_dist = np.sqrt((cx - last_cx)**2 + (cy - last_cy)**2)
			
			# Convert to world distance
			depth_m = depth_mm / 1000.0
			world_dist = pixel_dist * depth_m / self.intrinsics.fx
			
			if world_dist * 1000 > MAX_DETECTION_DISTANCE_MM:
				return False
		
		# Validate ball size
		return self._validate_ball_radius(depth_mm, radius_px)

	def _validate_tracking_detection(self, cxy: tuple, depth_mm: float, radius_px: float) -> bool:
		"""Validate detection during TRACKING state."""
		cx, cy = cxy
		
		# Check radius consistency (more strict in tracking)
		if len(self.radius_hist) > 0:
			avg_radius = np.mean(list(self.radius_hist[-5:]))  # Use recent history
			radius_change = abs(radius_px - avg_radius) / avg_radius
			if radius_change > RADIUS_CONSISTENCY_THRESHOLD * 0.5:  # Stricter in tracking
				return False
		
		# Check distance from last detection
		if len(self.pos_hist) > 0:
			last_cx, last_cy = self.pos_hist[-1]
			pixel_dist = np.sqrt((cx - last_cx)**2 + (cy - last_cy)**2)
			
			# Convert to world distance
			depth_m = depth_mm / 1000.0
			world_dist = pixel_dist * depth_m / self.intrinsics.fx
			
			if world_dist * 1000 > MAX_DETECTION_DISTANCE_MM * 1.5:  # Slightly more lenient in tracking
				return False
		
		# Validate ball size
		return self._validate_ball_radius(depth_mm, radius_px)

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
	def _initialize_tracker_from_observations(self):
		"""Initialize tracker from accumulated (time, position) observations."""
		if len(self.tracker_observations) < 2:
			return False
		
		try:
			g_vec = self._gravity_vec_from_plane()
			
			if self.predictor_mode == "lsq":
				self.tracker = BallisticLSQ(g=g_vec, R_xyz=R_XYZ)
			elif self.predictor_mode == "kf_nodrag":
				self.tracker = KalmanFilter3D(g=g_vec, gamma=0.0, Q_pos=Q_POS, Q_vel=Q_VEL, R_xyz=R_XYZ)
			elif self.predictor_mode == "kf_linear":
				#? Linear drag coefficient (tune this!)
				gamma = 0.5  # Adjust based on your ball properties
				self.tracker = KalmanFilter3D(g=g_vec, gamma=gamma, Q_pos=Q_POS, Q_vel=Q_VEL, R_xyz=R_XYZ)
			elif self.predictor_mode == "ekf_quadratic":
				self.tracker = EKF3DDrag(g=g_vec, beta_drag=BETA_DRAG, Q_pos=Q_POS, Q_vel=Q_VEL, R_xyz=R_XYZ)
			else:
				return False
			
			# Initialize with all accumulated observations
			obs_list = list(self.tracker_observations)
			self.tracker.initialize(obs_list)
			self.tracker_initialized = True
			
			self.event.emit(f"Tracker initialized: {self.predictor_mode.upper()} with {len(obs_list)} observations")
			return True
		
		except Exception as e:
			self.event.emit(f"Tracker init failed: {e}")
			return False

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


# ========================== GUI main window =======================
class MainWindow(QtWidgets.QMainWindow):
	def __init__(self):
		super().__init__()
		self.setWindowTitle("DEADSHOT - Ball Tracker")
		if os.path.exists(B_LOGO_PATH):
			self.setWindowIcon(QtGui.QIcon(B_LOGO_PATH))

		app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
		apply_dark_theme(app)

		# Stacked central content: video label (main) vs plane setup
		self.stack = QtWidgets.QStackedWidget()
		self.setCentralWidget(self.stack)

		# Worker
		self.worker = CameraWorker()
		self.worker.frame.connect(self.on_frame)
		self.worker.status.connect(self.on_status)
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
			"Least Squares"
		])
		self.cb_predictor.setCurrentText("KF (Linear Drag)")  # Default
		row_predictor.addWidget(self.cb_predictor, 1)

		# --- Send + Recording (one row) ---
		row_io = QtWidgets.QHBoxLayout()
		row_io.setSpacing(6)
		self.send_chk = QtWidgets.QCheckBox("Send to Arduino"); self.send_chk.setChecked(SEND_TO_ARDUINO_DEFAULT)
		self.rec_chk  = QtWidgets.QCheckBox("Enable Recording"); self.rec_chk.setChecked(False)
		row_io.addWidget(self.send_chk); row_io.addWidget(self.rec_chk)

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
			"Least Squares": "lsq"
		}

		_DET_MAP_CODE2UI = {v:k for k,v in _DET_MAP_UI2CODE.items()}

		def _apply_detector_mode(_=None):
			mode = _DET_MAP_UI2CODE.get(self.cb_detector.currentText(), "Standard")
			if getattr(self, "worker", None):
				self.worker.detector_mode = mode
			self.on_event(f"Detector mode → {mode}")
		
		def _apply_predictor_mode(_=None):
			mode = _PRED_MAP_UI2CODE.get(self.cb_predictor.currentText(), "kf_linear")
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
		self.btn_manip       = self._mk_wizard_btn(ARM_W, "MANIPULATOR",  self._open_ARM_Wizard)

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

		panel.setFixedWidth(360) 

		dock.setWidget(panel)

		# keep current behavior bindings
		self.plane_setup._set_worker(self.worker)
		self._load_plane_from_json()

		self.chk_depth.toggled.connect(self._apply_streams)
		self.chk_rgb.toggled.connect(self._apply_streams)
		self.chk_fast.toggled.connect(self._apply_streams)
		self.send_chk.toggled.connect(self.worker.set_send_arduino)
		self.rec_chk.toggled.connect(self._on_toggle_record)

		self.FAST_CARD = QtGui.QPixmap(FAST_IM)
		self.SEARCH_CARD = QtGui.QPixmap(SEARCH_IM)

		# Start worker
		self.worker.start()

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
		
		print('sent')
		self.worker.set_send_arduino(self.worker.send_to_arduino)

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
		# restart worker
		# self.worker = CameraWorker()
		# self._wire_worker_signals()  # helper to reconnect signals
		# self.worker.start()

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

	def _wire_worker_signals(self):
		self.worker.frame.connect(self.on_frame)
		self.worker.status.connect(self.on_status)
		self.worker.event.connect(self.on_event)
		self.worker.camera_ok.connect(self.on_camera_ok)
		# Re-apply current UI settings to the worker
		self.worker.set_send_arduino(self.send_chk.isChecked())
		# self._apply_crop()
		self._apply_streams()
		# Keep review capture toggle in sync if you use it
		self.worker.enable_record = self.rec_chk.isChecked()
		if getattr(self.worker, "review", None):
			self.worker.review.enabled = self.rec_chk.isChecked()
	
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

		try:
			self.worker.requestRepaint()
		except Exception:
			pass

	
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

	@QtCore.pyqtSlot(bool)
	def on_camera_ok(self, ok):
		if not ok:
			self.video.setPixmap(self.SEARCH_CARD.scaled(self.video.size(), QtCore.Qt.KeepAspectRatio, QtCore.Qt.SmoothTransformation))

	@QtCore.pyqtSlot(str)
	def on_event(self, msg):
		ts = time.strftime("%H:%M:%S")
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
				"background-color: #ffff00; "
				"border-radius: 6px; "
				"border: 1px solid #00cc00; "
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
	
def _cov3x3(R_in):
    R = np.asarray(R_in, float)
    if R.ndim == 1 and R.shape[0] == 3:
        return np.diag(R)
    if R.ndim == 2 and R.shape == (3, 3):
        return R
    raise ValueError(f"R must be length-3 or 3x3; got shape {R.shape}")

# def predict_radius(calib_r_px, calib_depth_mm, current_depth_mm):
# 	if current_depth_mm <= 0 or calib_depth_mm is None or calib_r_px is None:
# 		return int(calib_r_px or INIT_SEARCH_CIRCLE_PX)
# 	return int(calib_r_px * (calib_depth_mm / current_depth_mm))


def main():
	app = QtWidgets.QApplication(sys.argv)
	win = MainWindow()
	win.resize(1200, 700)
	win.show()
	sys.exit(app.exec_())


if __name__ == "__main__":
	main()