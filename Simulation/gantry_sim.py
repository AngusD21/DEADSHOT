import json
import threading
import time
import socket
import math
import queue
import sys, pathlib
from dataclasses import dataclass
import os
import numpy as np

THESIS_ROOT = pathlib.Path(__file__).resolve().parents[1]  # .../Thesis
if str(THESIS_ROOT) not in sys.path:
	sys.path.insert(0, str(THESIS_ROOT))

# ---- Force Qt5Agg early (your env has PyQt5) ----
os.environ["MPLBACKEND"] = "Qt5Agg"
import matplotlib
matplotlib.use("Qt5Agg")

# Matplotlib / Qt glue
from matplotlib.figure import Figure
from matplotlib.animation import FuncAnimation
from matplotlib.patches import Rectangle, Circle
from matplotlib.lines import Line2D
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib import image as mpimg
from matplotlib.collections import LineCollection
from matplotlib import colors as mcolors
from collections import deque

# Qt
from PyQt5 import QtWidgets, QtCore, QtGui

from Communications.ipc import ControlPublisher, InterceptSubscriber, UiStatusSubscriber
from Communications.gantry_comm import Gantry      # already in your tree
from Path_Planning_2D.smart_path_planner import plan_smart, Limits
from Ball_Tracking.graphics_objects import apply_dark_theme, CollapsibleCard, AspectImageView, BackgroundLogo


# ===============================
# Configuration
# ===============================


B_LOGO_PATH  = "Assets/BULLSEYE.png"
W_LOGO_PATH  = "Assets/BULLSEYE_W.png"
WOOD_PATH = "Assets/WOOD.png"
GANTRY_W = "Assets/GANTRY_W.png"
# WOOD_PATH = "Assets/WOOD.jpg"

HOST = "127.0.0.1"
PORT = 8765

DT = 1.0 / 200.0
STATUS_HZ = 1.0

# Visual geometry (mm)
RAIL_W = 30.0
CROSSBAR_H = 25.0
CARR_W = 60.0
CARR_H = 40.0
FRAME_MARGIN = 120.0
GEAR_RADIUS_MM = 22.0
IDLER_RADIUS_MM = 10.0

MAX_V_NORMAL = 1200.0
MAX_A_NORMAL = 2000.0
MAX_A_FAST   = 2000.0
DECEL_A_SLOW = 250.0

IDLE_TIMEOUT_S = 1.0

DASH_SCALE = 0.15
DASH_STYLE = (0, (6, 6))

SNAP_POS = 0.05
SNAP_VEL = 0.20

MOTOR_RPM_MAX = 600.0

# Interception feedback parameters
CUP_RADIUS_MM = 38.0  # Radius of the cup (38mm = 76mm diameter)
BALL_RADIUS_MM = 20.0  # Radius of ping pong ball (40mm diameter)
CATCH_THRESHOLD = 0.75  # 75% of ball must be inside cup

# ===============================
# Utility
# ===============================

def clamp(v, lo, hi):
	return lo if v < lo else hi if v > hi else v

def close_enough(a, b, eps=1e-3):
	return abs(a - b) <= eps

def _saturate_bound(p, v, lo, hi):
	if p < lo:  return lo, 0.0 if v < 0 else v
	if p > hi:  return hi, 0.0 if v > 0 else v
	return p, v

def motor_vmax_mm_s():
	return (MOTOR_RPM_MAX * 2.0 * math.pi / 60.0) * GEAR_RADIUS_MM

# ===============================
# Modes
# ===============================

MODE_IDLE    = "I"
MODE_TARGET  = "T"
MODE_SMART   = "U"
MODE_CIRCLE  = "C"
MODE_SQUARE  = "S"
MODE_MOUSE   = "M"
MODE_JOYSTICK   = "J"
MODE_STOP    = "X"
MODE_HOME  = "H"

# ===============================
# Simulator Core
# ===============================

@dataclass
class State:
	x: float = 0.0
	y: float = 0.0
	vx: float = 0.0
	vy: float = 0.0
	mode: str = MODE_IDLE
	t0: float = time.time()
	thetaA: float = 0.0
	thetaB: float = 0.0

class GantrySim:
	def __init__(self):
		self.X_MAX, self.Y_MAX, self.MARGIN = load_scene_config()
		self.state = State(x=self.X_MAX/2.0, y=self.Y_MAX/2.0, mode=MODE_IDLE)
		self.target = [self.state.x, self.state.y]
		self.lock = threading.RLock()
		self.cmd_q = queue.Queue()
		self.last_cmd_time = time.time()
		self.last_status_time = 0.0
		self.circle_center = (self.X_MAX/2.0, self.Y_MAX/2.0)
		self.circle_phase = 0.0
		self.running = True

		self.square_w = 200.0
		self.square_h = 200.0
		self.square_i = 0
		self.square_corners = []

		self.CIRCLE_R = min(self.X_MAX, self.Y_MAX) * 0.3
		self.CIRCLE_W = 2.0 * math.pi / 10.0 

		self.mouse_inside = False
		self.mouse_down = False
		self.mouse_xy = (self.state.x, self.state.y)

		self.smart_active = False
		self.smart_t0 = 0.0
		self.smart_T  = 0.0
		self.smart_p0 = (self.state.x, self.state.y)
		self.smart_v0 = (0.0, 0.0)
		self.smart_p1 = (self.state.x, self.state.y)
		self.smart_v1 = (0.0, 0.0)
		self.smart_path = ([], [])

		self.smart_T_tail = 0.0
		self.smart_T_total = 0.0
		self.smart_decel_path = ([], [])  # (xs_tail, ys_tail)
		self.smart_speed = 0.0            # |v1| at intercept
		self.smart_u = (0.0, 0.0)         # unit direction of v1

		self.smart_trace_x = []
		self.smart_trace_y = []
		self.smart_trace_version = 0

		# Time-optimal schedule (computed in plan_smart)
		self.smart_sched_t = []   # knot times (s)
		self.smart_sched_x = []   # knot x
		self.smart_sched_y = []   # knot y
		self.smart_sched_v = []   # tangential speed at knots
		self.smart_T_int   = 0.0  # time to reach intercept p1 with desired v1
		self.smart_version = 0    # bump to tell UI to rebuild colored path/speed panel
		self.smart_idx_int = 0   # index where Hermite ends and decel tail begins

		self.hist_window_s = 2.0
		self.hist = deque()  # (t, speed_mm_s)
		self.hist_last = 0.0

		self.performance_mode = False 
		self.live_hist_enabled = True

		self.ctrl_pub = ControlPublisher()
		self.itc_sub  = InterceptSubscriber()
		self.authority = "SIM"   # default master
		self._last_authority = self.authority
		self.last_ctrl_pub = 0.0

		self.send_arduino = False
		self.centered_hw = True
		self.prev_targets = deque(maxlen=200)
		
		# Store received intercepts for visualization (onion-skin effect)
		self.received_intercepts = deque(maxlen=100)  # Store up to 100 recent intercepts

		# Interception feedback state
		self.intercept_feedback = None  # Dict with feedback info
		self.feedback_display_until = 0.0  # Timestamp to clear feedback
		self.first_in_zone_time = None  # When carriage first entered catch zone
		self.first_message_time = None  # When first intercept message received

		self.swap_xy = False
		self.flip_x  = False
		self.flip_y  = False

		self.belt_ofs = {
			'top_l':0.0, 'top_r':0.0, 'bot':0.0,
			'left_outer':0.0, 'right_outer':0.0,
			'l_vert_top':0.0, 'l_vert_bot':0.0,
			'r_vert_top':0.0, 'r_vert_bot':0.0,
		}

		# --- Comms ---
		self.hw = None
		self.hw_port = os.getenv("ARDUINO_PORT", "COM3")  # e.g. /dev/ttyACM0 on Linux
		self.hw_baud = 115200
		self.hw_status = "Disconnected"

		self._last_hw_tx = 0.0
		self._hw_min_period = 1.0 / 60.0
		self._last_mode_sent = None
		self._last_hw_cmd = None
		self.tx_blink_until = 0.0  # for UI indicator
		self.ui_status = UiStatusSubscriber()
		# self.sim_status_pub = SimStatusPublisher()

		self.out_root = os.path.join("captures", "intercept_feedback")
		os.makedirs(self.out_root, exist_ok=True)
		self._session_dir = None
		self._session_log_path = None
		self._itc_counter = 0

		# Try initial connect (optional)
		try:
			self.connect_hw(self.hw_port, self.hw_baud)
		except Exception as e:
			print("[HW] Not connected:", e)

		


	# ---------------------------------
	# Command Handling
	# ---------------------------------

	def handle_command(self, raw_line, sock=None):
		line = raw_line.strip()
		if not line:
			return
		if line.startswith(">"):
			line = line[1:]
		parts = [p.strip() for p in line.split(",")]
		cmd = parts[0].upper() if parts else ""
		now = time.time()

		reply = "ACK"

		try:
			if self.authority == "LIVE" and cmd in (MODE_TARGET, MODE_SMART, MODE_CIRCLE, MODE_SQUARE, MODE_MOUSE, MODE_HOME, MODE_JOYSTICK):
				reply = "ERR,read_only_in_live"
				if sock:
					try: sock.sendall((reply + "\n").encode("utf-8"))
					except Exception: pass
				return
			
			if cmd in (MODE_IDLE, MODE_TARGET, MODE_SMART, MODE_CIRCLE, MODE_SQUARE, MODE_MOUSE, MODE_JOYSTICK):
				if cmd == MODE_SMART:
					x = float(parts[1]); y = float(parts[2])
					vx = float(parts[3]); vy = float(parts[4])
					self.plan_smart(x, y, vx, vy)
				else:
					with self.lock:
						if cmd == MODE_IDLE:
							self.state.mode = MODE_IDLE
						elif cmd == MODE_TARGET:
							x = float(parts[1]); y = float(parts[2])
							self.target[0] = clamp(x, 0.0, self.X_MAX)
							self.target[1] = clamp(y, 0.0, self.Y_MAX)
							self.state.mode = MODE_TARGET
							try:
								self.prev_targets.append( (self.target[0], self.target[1], time.time()) )
							except Exception:
								pass
						elif cmd == MODE_CIRCLE:
							x0 = float(parts[1]); y0 = float(parts[2])
							self.circle_center = (clamp(x0, 0.0, self.X_MAX), clamp(y0, 0.0, self.Y_MAX))
							self.state.mode = MODE_CIRCLE
						elif cmd == MODE_SQUARE:
							w = float(parts[1]); h = float(parts[2])
							self.square_w = max(1.0, min(w, self.X_MAX))
							self.square_h = max(1.0, min(h, self.Y_MAX))
							cx, cy = self.X_MAX/2.0, self.Y_MAX/2.0
							w2, h2 = self.square_w/2.0, self.square_h/2.0
							self.square_corners = [
								(cx - w2, cy + h2),
								(cx + w2, cy + h2),
								(cx + w2, cy - h2),
								(cx - w2, cy - h2),
							]
							self.square_i = 0
							self.target[:] = self.square_corners[self.square_i]
							self.state.mode = MODE_SQUARE
						elif cmd == MODE_MOUSE:
							self.state.mode = MODE_MOUSE
						elif cmd == MODE_JOYSTICK:
							self.state.mode = MODE_JOYSTICK
				self.last_cmd_time = now

			elif cmd == MODE_STOP or cmd == "X":
				with self.lock:
					self.state.mode = MODE_STOP
					self.target[0] = self.state.x
					self.target[1] = self.state.y
					self.state.vx = 0.0
					self.state.vy = 0.0
				self.last_cmd_time = now

			elif cmd == MODE_HOME:
				with self.lock:
					self.state.mode = MODE_HOME
				self.last_cmd_time = now

			elif cmd == "P":
				key = parts[1].upper()
				val = float(parts[2])
				global MAX_V_NORMAL, MAX_A_NORMAL, MAX_V_FAST, MAX_A_FAST, GEAR_RADIUS_MM, MOTOR_RPM_MAX
				if key == "MAX_V": MAX_V_NORMAL = val
				elif key == "MAX_A": MAX_A_NORMAL = val
				elif key == "MAX_V_FAST": MAX_V_FAST = val
				elif key == "MAX_A_FAST": MAX_A_FAST = val
				elif key == "GEAR_R": GEAR_RADIUS_MM = val
				elif key == "MOTOR_RPM": MOTOR_RPM_MAX = val
				else:
					reply = f"ERR,unknown_param,{key}"
			elif cmd == "Q":
				pass
			else:
				reply = "ERR,unknown_cmd"
		except Exception as e:
			reply = f"ERR,parse,{e}"

		if sock:
			try:
				if cmd == "Q":
					s = self.build_status()
					sock.sendall((s + "\n").encode("utf-8"))
				else:
					sock.sendall((reply + "\n").encode("utf-8"))
			except Exception:
				pass

	def build_status(self):
		with self.lock:
			return f"POS,{self.state.x:.3f},{self.state.y:.3f},{self.state.mode}"

	def _apply_flips_for_draw(self, x, y):
		# Only used if you decide to flip in-sim; safe no-op if you trust Deadshot outputs.
		if self.swap_xy:
			x, y = y, x
		if self.flip_x:
			x = self.X_MAX - x
		if self.flip_y:
			y = self.Y_MAX - y
		return x, y

	def _hw_xy(self, x, y):
		if self.centered_hw:
			return (x - self.X_MAX/2.0, y - self.Y_MAX/2.0)
		return (x, y)
	# ---------------------------------
	# Physics / Motion
	# ---------------------------------

	def plan_smart(self, x, y, vx, vy, t_hit_s: float | None = None):
		"""
		Thin wrapper: call Path_Planning_2D.smart_path_planner.plan_smart()
		and adapt results into the sim’s visual structures.

		x,y,vx,vy in mm / mm/s. If t_hit_s is provided (LIVE mode), we time-align.
		"""
		# Snapshot current start state
		with self.lock:
			p0 = (float(self.state.x), float(self.state.y))
			v0 = (float(self.state.vx), float(self.state.vy))
		p1 = (clamp(float(x), 0.0, self.X_MAX), clamp(float(y), 0.0, self.Y_MAX))
		v1 = (float(vx), float(vy))

		# Call the shared planner (identical to tracker)
		# Returns: schedule = [(t, x, y), ...], T_total
		schedule, T_total = plan_smart(p0, v0, p1, v1, Limits(), dt_stream=0.02)

		if not schedule:
			return

		# Convert to arrays the sim expects
		ts = [float(t) for (t, _, _) in schedule]
		xs = [float(xx) for (_, xx, _) in schedule]
		ys = [float(yy) for (_, _, yy) in schedule]

		# Approximate tangential speed along schedule (for coloring only)
		vs = [0.0]
		for i in range(1, len(ts)):
			dt = max(1e-9, ts[i] - ts[i-1])
			dx = xs[i] - xs[i-1]
			dy = ys[i] - ys[i-1]
			vs.append(math.hypot(dx, dy) / dt)

		# No separate "tail" here (Hermite already time-parameterised); UI supports empty tail.
		split_idx = max(0, len(xs) - 1)  # treat entire schedule as the main segment

		# LIVE time alignment: start so we arrive at t = t_hit_s (if provided)
		# ekf planner returns T_total time to finish; if we want to ARRIVE after t_hit_s seconds, we should start after 'lead'
		now = time.time()
		if t_hit_s is not None:
			lead = max(0.0, float(t_hit_s) - float(T_total))
			t0 = now + lead                      # schedule starts in the future (t < 0 until then)
		else:
			t0 = now                             # start immediately

		with self.lock:
			self.smart_sched_t = ts
			self.smart_sched_x = xs
			self.smart_sched_y = ys
			self.smart_sched_v = vs
			self.smart_T       = float(ts[-1])   # time of last node == intercept time
			self.smart_T_tail  = 0.0
			self.smart_T_total = float(ts[-1])
			self.smart_p0, self.smart_v0 = p0, v0
			self.smart_p1, self.smart_v1 = p1, v1
			self.smart_path       = (xs, ys)
			self.smart_decel_path = ([], [])
			self.smart_speed      = vs[-1]
			self.smart_u          = (0.0, 0.0)   # optional
			self.smart_t0         = t0
			self.smart_active     = True
			self.smart_idx_int    = split_idx
			self.smart_version   += 1
			self.state.mode       = MODE_SMART
			self.smart_trace_x = [self.state.x]
			self.smart_trace_y = [self.state.y]
			self.smart_trace_version += 1

	def _approach_1d(self, pos, vel, target, vmax, amax, dt):
		dx = target - pos
		stop_dist = (vel*vel) / (2.0*amax) if amax > 0 else 0.0

		if abs(dx) <= 1e-6 and abs(vel) < 1e-3:
			return target, 0.0

		if abs(dx) <= stop_dist:
			desired_acc = -math.copysign(amax, vel) if abs(vel) > 1e-6 else 0.0
		else:
			desired_acc = amax * math.copysign(1.0, dx)

		v_next = max(min(vel + desired_acc*dt, vmax), -vmax)
		pos_next = pos + v_next * dt

		crossed = (pos - target) * (pos_next - target) <= 0.0
		if crossed or (abs(pos_next - target) <= SNAP_POS and abs(v_next) <= SNAP_VEL):
			return target, 0.0

		return pos_next, v_next

	def predict_to_target(self, max_secs=15.0, dt_step=DT*2.0):
		with self.lock:
			mode = self.state.mode
			x  = float(self.state.x);  y  = float(self.state.y)
			vx = float(self.state.vx); vy = float(self.state.vy)
			tx = float(self.target[0]); ty = float(self.target[1])

		axis_v_cap = motor_vmax_mm_s()
		vmax = min(MAX_V_NORMAL, axis_v_cap)
		amax = MAX_A_FAST if mode == MODE_SMART else MAX_A_NORMAL

		if mode in (MODE_CIRCLE, MODE_SQUARE, MODE_HOME, MODE_STOP, MODE_IDLE):
			return [], [], 0.0

		xs = [x]; ys = [y]; t = 0.0
		while t < max_secs:
			_, vx_star = self._approach_1d(x, vx, tx, vmax, amax, dt_step)
			_, vy_star = self._approach_1d(y, vy, ty, vmax, amax, dt_step)

			v_lin_max = motor_vmax_mm_s()
			if v_lin_max > 1e-6:
				vA_star =  vx_star - vy_star
				vB_star = -vy_star - vx_star
				denom = max(abs(vA_star), abs(vB_star), 1e-9)
				s = min(1.0, v_lin_max / denom)
			else:
				s = 0.0

			vx_new = vx_star * s
			vy_new = vy_star * s

			xn = x + vx_new * dt_step
			yn = y + vy_new * dt_step

			def _snap_axis(p_old, p_new, v_new, targ):
				crossed = (p_old - targ) * (p_new - targ) <= 0.0
				near    = (abs(p_new - targ) <= SNAP_POS) and (abs(v_new) <= SNAP_VEL)
				if crossed or near: return targ, 0.0
				return p_new, v_new

			x, vx = _snap_axis(x, xn, vx_new, tx)
			y, vy = _snap_axis(y, yn, vy_new, ty)

			xs.append(x); ys.append(y)
			t += dt_step

			done_x = abs(x - tx) <= SNAP_POS and abs(vx) <= SNAP_VEL
			done_y = abs(y - ty) <= SNAP_POS and abs(vy) <= SNAP_VEL
			if done_x and done_y:
				break

		return xs, ys, t
	
	def connect_hw(self, port: str, baud: int = 115200):
		"""(Re)connect to Arduino on a given port."""
		with self.lock:
			# clean up any existing connection
			try:
				if self.hw and hasattr(self.hw, "close"):
					self.hw.close()
			except Exception:
				pass
			self.hw = None
			self.hw_port = port
			self.hw_baud = baud
		try:
			hw = Gantry(port=port, baud=baud)
			with self.lock:
				self.hw = hw
				self.hw_status = f"Connected: {port} @ {baud}"
				self._last_hw_cmd = None
				self._last_mode_sent = None
			print("[HW]", self.hw_status)
		except Exception as e:
			with self.lock:
				self.hw_status = f"Connection Failed."
				self.hw = None
			print("[HW] Connect failed:", e)
			raise

	def disconnect_hw(self):
		with self.lock:
			try:
				if self.hw:
					try:
						if hasattr(self.hw, "close"):
							self.hw.close()
					except Exception:
						pass
					try:
						if hasattr(self.hw, "serial") and getattr(self.hw.serial, "is_open", False):
							self.hw.serial.close()
					except Exception:
						pass
			finally:
				self.hw = None
				self.hw_status = "Disconnected"
				self._last_hw_cmd = None
				self._last_mode_sent = None
		print("[HW] Disconnected")

	def clear_received_intercepts(self):
		"""Clear all received intercept predictions from visualization"""
		with self.lock:
			self.received_intercepts.clear()
			self.intercept_feedback = None
			self.feedback_display_until = 0.0
		print("[SIM] Cleared all received intercept predictions")

	def check_interception_success(self, impact_x, impact_y, impact_time):
		"""
		Check if the interception was successful based on cup and ball geometry.
		Returns dict with success status and feedback information.
		"""
		with self.lock:
			# Get carriage position at impact time
			carriage_x = self.state.x
			carriage_y = self.state.y
			
			# Calculate distance from impact point to carriage center
			dist_to_center = math.hypot(impact_x - carriage_x, impact_y - carriage_y)
			
			# For a catch to be successful, at least 75% of the ball must be inside the cup
			# This means the center of the ball must be within (cup_radius - 0.25*ball_diameter)
			catch_radius = CUP_RADIUS_MM - (0.25 * 2 * BALL_RADIUS_MM)  # Cup radius minus 25% of ball diameter
			
			success = dist_to_center <= catch_radius
			
			# Calculate overlap percentage for feedback
			if dist_to_center < CUP_RADIUS_MM + BALL_RADIUS_MM:
				# Ball and cup overlap
				overlap_distance = CUP_RADIUS_MM + BALL_RADIUS_MM - dist_to_center
				max_overlap = 2 * BALL_RADIUS_MM
				overlap_pct = min(100.0, (overlap_distance / max_overlap) * 100.0)
			else:
				overlap_pct = 0.0
			
			# Determine catch type
			if success:
				catch_type = "PERFECT" if dist_to_center < catch_radius * 0.5 else "GOOD"
			elif dist_to_center < CUP_RADIUS_MM:
				catch_type = "RIM_HIT"
			else:
				catch_type = "MISS"
			
			# Calculate time carriage was in catch zone
			time_in_zone = 0.0
			if self.first_in_zone_time is not None:
				time_in_zone = impact_time - self.first_in_zone_time
			
			# Calculate response metrics
			response_time = 0.0
			travel_distance = 0.0
			if self.first_message_time is not None:
				response_time = impact_time - self.first_message_time
				# Estimate travel distance (simplified - could integrate velocity history)
				if hasattr(self, 'smart_p0'):
					start_x, start_y = self.smart_p0
					travel_distance = math.hypot(carriage_x - start_x, carriage_y - start_y)
			
			return {
				'success': success,
				'catch_type': catch_type,
				'distance': dist_to_center,
				'catch_radius': catch_radius,
				'overlap_pct': overlap_pct,
				'impact_pos': (impact_x, impact_y),
				'carriage_pos': (carriage_x, carriage_y),
				'time_in_zone': time_in_zone,
				'response_time': response_time,
				'travel_distance': travel_distance
			}

	def _hw_send(self, s: str, force: bool = False):

		if not self.hw:
			return

		# de-dupe unless forced (callers still rate-limit with _hw_min_period)
		if not force and s == getattr(self, "_last_hw_cmd", None):
			return

		line = s if s.endswith("\n") else (s + "\n")
		sent = False

		try:
			# 1) Preferred: non-blocking enqueue API on the comms object
			if hasattr(self.hw, "_enqueue") and callable(self.hw._enqueue):
				# Gantry._enqueue(s, dedupe=True/False) handles newline itself
				self.hw._enqueue(s, dedupe=not force)
				sent = True

			# 2) Or: push onto a known TX queue attribute
			elif hasattr(self.hw, "tx_q") and isinstance(self.hw.tx_q, queue.Queue):
				try:
					self.hw.tx_q.put_nowait(s)  # enqueue without blocking
				except queue.Full:
					# drop the oldest to keep the control path live
					try:
						_ = self.hw.tx_q.get_nowait()
					except Exception:
						pass
					try:
						self.hw.tx_q.put_nowait(s)
					except Exception:
						pass
				sent = True

			# If nothing matched, raise a helpful error
			if not sent:
				raise AttributeError(
					"No known send method (tried _enqueue, tx_q)"
				)

			# record + blink
			self._last_hw_cmd = s
			self.tx_blink_until = time.time() + 0.20
			self.hw_status = f"TX: {s.strip()}"

		except Exception as e:
			self.hw_status = f"TX error: {e}"
			self.tx_blink_until = time.time() + 0.20  # still blink on attempt
			print("[HW] send failed:", e)

	def _log_intercept_feedback(self, itc, feedback, impact_time):
		# Lazily create a session folder once per sim run
		if self._session_dir is None:
			timestamp = time.strftime("%Y%m%d_%H%M%S")
			self._session_dir = os.path.join(self.out_root, f"session_int_{timestamp}")
			os.makedirs(self._session_dir, exist_ok=True)
			self._session_log_path = os.path.join(self._session_dir, "intercept_feedback.jsonl")

		self._itc_counter += 1

		record = {
			"wall_time": time.time(),
			"impact_time": float(impact_time),
			"intercept_index": self._itc_counter,

			# from intercept message (if available)
			"cmd_x_mm": getattr(itc, "x_mm", None),
			"cmd_y_mm": getattr(itc, "y_mm", None),
			"t_hit_s": getattr(itc, "t_hit_s", None),
			"source": getattr(itc, "source", None),

			# from feedback dict
			"success": bool(feedback.get("success")),
			"catch_type": feedback.get("catch_type"),
			"distance_mm": float(feedback.get("distance", float("nan"))),
			"catch_radius_mm": float(feedback.get("catch_radius", float("nan"))),
			"overlap_pct": float(feedback.get("overlap_pct", float("nan"))),

			"impact_pos_mm": feedback.get("impact_pos"),    # (x,y)
			"carriage_pos_mm": feedback.get("carriage_pos"),

			"time_in_zone_s": float(feedback.get("time_in_zone", 0.0)),
			"response_time_s": float(feedback.get("response_time", 0.0)),
			"travel_distance_mm": float(feedback.get("travel_distance", 0.0)),
		}

		try:
			# NOTE: open the *file*, not the directory
			with open(self._session_log_path, "a", encoding="utf-8") as f:
				json.dump(record, f)
				f.write("\n")
		except Exception as e:
			print(f"[SIM] Failed to log intercept feedback: {e}")

	def update(self, dt):
		with self.lock:
			rcv_st = self.ui_status.latest()
			if rcv_st:
				# Keep plane size in sync (runtime)
				plane_w = rcv_st.get("plane_w_mm", None)
				# if plane_w: self.X_MAX = plane_w
				plane_l = rcv_st.get("plane_l_mm", None)
				# if plane_l: self.Y_MAX = plane_l

				new_swap = bool(rcv_st.get("flip_swap_xy", self.swap_xy))
				new_fx   = bool(rcv_st.get("flip_invert_x", self.flip_x))
				new_fy   = bool(rcv_st.get("flip_invert_y", self.flip_y))

				if new_swap != self.swap_xy:
					if not (plane_w and plane_l):
						self.X_MAX, self.Y_MAX = self.Y_MAX, self.X_MAX
						
					self.received_intercepts.clear()
					self.swap_xy = new_swap

				if new_fx != self.flip_x or new_fy != self.flip_y:
					self.flip_x, self.flip_y = new_fx, new_fy

				# Auto-mirror: if Deadshot is sending to Arduino, sim becomes mirror
				if bool(rcv_st.get("send_to_arduino", False) or rcv_st.get("mirror_mode", False)):
					self.authority = "LIVE"
					self.send_arduino = False
				else:
					self.authority = "SIM"

				# If authority changed, handle transitions (e.g., free the serial port when going LIVE)
				if getattr(self, "_last_authority", None) != self.authority:
					try:
						if self.authority == "LIVE":
							print("[SIM] Switching to LIVE (mirror) — disconnecting hardware so Deadshot can take over")
							self.disconnect_hw()
					except Exception as e:
						print("[SIM] Transition hook failed:", e)
					self._last_authority = self.authority

			st = self.state

			if st.mode == MODE_SMART and self.smart_active:
				t = time.time() - self.smart_t0
				if t < 0.0:
					# planned to start in the future (LIVE alignment); keep current targets until start
					pass
				elif t <= self.smart_T_total and len(self.smart_sched_t) >= 2:
					# find bracketing knots
					ts = self.smart_sched_t
					xs = self.smart_sched_x
					ys = self.smart_sched_y
					# linear search is fine (<= ~500 knots); could be bisect if you like
					i = 0
					while i < len(ts)-1 and t > ts[i+1]:
						i += 1
					j = min(i+1, len(ts)-1)
					if ts[j] > ts[i]:
						a = (t - ts[i]) / (ts[j] - ts[i])
					else:
						a = 0.0
					rx = xs[i] * (1.0 - a) + xs[j] * a
					ry = ys[i] * (1.0 - a) + ys[j] * a
					self.target[0] = clamp(rx, 0.0, self.X_MAX)
					self.target[1] = clamp(ry, 0.0, self.Y_MAX)

					self.smart_trace_x.append(st.x)
					self.smart_trace_y.append(st.y)

				else:
					# Done: hand off to tracker at final stop point
					self.smart_active = False
					st.mode = MODE_TARGET
					self.target[0] = self.smart_sched_x[-1] if self.smart_sched_x else st.x
					self.target[1] = self.smart_sched_y[-1] if self.smart_sched_y else st.y


			if st.mode == MODE_IDLE or st.mode == MODE_JOYSTICK:				
				self.target[0] = self.X_MAX/2.0
				self.target[1] = self.Y_MAX/2.0

			if st.mode == MODE_CIRCLE:
				cx, cy = self.circle_center
				self.circle_phase += self.CIRCLE_W * dt
				tx = cx + self.CIRCLE_R * math.cos(self.circle_phase)
				ty = cy + self.CIRCLE_R * math.sin(self.circle_phase)
				self.target[0] = clamp(tx, 0.0, self.X_MAX)
				self.target[1] = clamp(ty, 0.0, self.Y_MAX)

			if st.mode == MODE_SQUARE and self.square_corners:
				tx, ty = self.target
				if abs(st.x - tx) <= SNAP_POS and abs(st.y - ty) <= SNAP_POS and abs(st.vx) <= SNAP_VEL and abs(st.vy) <= SNAP_VEL:
					self.square_i = (self.square_i + 1) % 4
					nx, ny = self.square_corners[self.square_i]
					self.target[0] = nx
					self.target[1] = ny

			if st.mode == MODE_MOUSE:
				if self.mouse_inside:
					mx, my = self.mouse_xy
					self.target[0] = clamp(mx, 0.0, self.X_MAX)
					self.target[1] = clamp(my, 0.0, self.Y_MAX)

			if st.mode == MODE_HOME:
				self.target[0] = 0.0
				self.target[1] = 0.0
				if close_enough(st.x, 0.0, 0.01) and close_enough(st.y, 0.0, 0.01) and abs(st.vx) < 0.5 and abs(st.vy) < 0.5:
					st.mode = MODE_IDLE
					self.last_cmd_time = time.time()

			if st.mode == MODE_STOP:
				self.target[0] = st.x
				self.target[1] = st.y

			tx, ty = self.target

			axis_v_cap = motor_vmax_mm_s()
			# In SMART: allow axes to run up to the motor cap; else keep normal
			if st.mode == MODE_SMART:
				vmax = axis_v_cap
				amax = MAX_A_FAST
			else:
				vmax = min(MAX_V_NORMAL, axis_v_cap)
				amax = MAX_A_NORMAL

			x0, y0 = st.x, st.y
			_, vx_star = self._approach_1d(st.x, st.vx, tx, vmax, amax, DT)
			_, vy_star = self._approach_1d(st.y, st.vy, ty, vmax, amax, DT)

			v_lin_max = motor_vmax_mm_s()
			if v_lin_max > 1e-6:
				vA_star =  vx_star - vy_star
				vB_star = -vy_star - vx_star
				denom = max(abs(vA_star), abs(vB_star), 1e-9)
				s = min(1.0, v_lin_max / denom)
			else:
				s = 0.0

			vx_new = vx_star * s
			vy_new = vy_star * s

			def _snap_axis(p_old, p_new, v_new, targ):
				crossed = (p_old - targ) * (p_new - targ) <= 0.0
				near    = (abs(p_new - targ) <= SNAP_POS) and (abs(v_new) <= SNAP_VEL)
				if crossed or near:
					return targ, 0.0
				return p_new, v_new

			x1 = x0 + vx_new * DT
			y1 = y0 + vy_new * DT
			st.x, st.vx = _snap_axis(x0, x1, vx_new, tx)
			st.y, st.vy = _snap_axis(y0, y1, vy_new, ty)

			st.x, st.vx = _saturate_bound(st.x, st.vx, 0.0, self.X_MAX)
			st.y, st.vy = _saturate_bound(st.y, st.vy, 0.0, self.Y_MAX)

			settled_x = abs(self.target[0] - st.x) <= SNAP_POS and abs(st.vx) <= SNAP_VEL
			settled_y = abs(self.target[1] - st.y) <= SNAP_POS and abs(st.vy) <= SNAP_VEL
			vx_vis = 0.0 if settled_x else st.vx
			vy_vis = 0.0 if settled_y else st.vy

			v_top_l   = -vx_vis
			v_top_r   =  vx_vis
			v_l_t_inner = vx_vis - vy_vis
			v_l_b_inner = vx_vis - vy_vis
			v_r_t_inner = -vx_vis - vy_vis
			v_r_b_inner = -vx_vis - vy_vis
			v_l_outer  = -(vx_vis - vy_vis)
			v_r_outer  = -(-vx_vis - vy_vis)
			v_bot      = vx_vis

			k = DASH_SCALE
			for key, speed in [
				('top_l', v_top_l), ('top_r', v_top_r), ('bot', v_bot),
				('left_outer', v_l_outer), ('l_vert_top', v_l_t_inner), ('l_vert_bot', v_l_b_inner),
				('right_outer', v_r_outer), ('r_vert_top', v_r_t_inner), ('r_vert_bot', v_r_b_inner),
			]:
				self.belt_ofs[key] = (self.belt_ofs[key] + speed * DT * k)

			vA = vx_vis - vy_vis
			vB = -vy_vis - vx_vis

			if GEAR_RADIUS_MM > 1e-6:
				wA = vA / GEAR_RADIUS_MM
				wB = vB / GEAR_RADIUS_MM
			else:
				wA = wB = 0.0

			st.thetaA = (st.thetaA + wA * DT) % (2.0 * math.pi)
			st.thetaB = (st.thetaB + wB * DT) % (2.0 * math.pi)

		now = time.time()

		if self.authority == "LIVE":
			itc = self.itc_sub.try_get()
			if itc:
				# Check if this is a final impact message
				if itc.source == "IDLE":
					self.state.mode = MODE_IDLE

					# clear any previous intercept feedback / history overlays
					# self.intercept_feedback = None
					# self.feedback_display_until = 0.0
					# self.received_intercepts.clear()
					return
				elif itc.source == "FINAL_IMPACT":
					# Process final impact for success/failure feedback
					impact_time = getattr(itc, 'impact_timestamp', now)
					feedback = self.check_interception_success(itc.x_mm, itc.y_mm, impact_time)
					self.intercept_feedback = feedback
					self._log_intercept_feedback(itc, feedback, impact_time)
					self.feedback_display_until = now + 4.0  # Display for 10 seconds
					
					# Print detailed feedback
					if feedback['success']:
						print(f"[INTERCEPT SUCCESS] {feedback['catch_type']} catch!")
						print(f"  Distance from center: {feedback['distance']:.1f}mm")
						print(f"  Ball overlap: {feedback['overlap_pct']:.1f}%")
						print(f"  Time in catch zone: {feedback['time_in_zone']:.3f}s")
					else:
						print(f"[INTERCEPT FAILED] {feedback['catch_type']}")
						print(f"  Distance from center: {feedback['distance']:.1f}mm (needed < {feedback['catch_radius']:.1f}mm)")
						print(f"  Response time: {feedback['response_time']:.3f}s")
						print(f"  Travel distance: {feedback['travel_distance']:.1f}mm")
					
				else:
					# Regular prediction intercept
					self.received_intercepts.append({
						'x': itc.x_mm,
						'y': itc.y_mm,
						't_hit': itc.t_hit_s,
						'ts': itc.ts,
						'source': itc.source
					})
					
					# Track first message time for response metrics
					if self.first_message_time is None:
						self.first_message_time = now
					
					# Recompute plan using the shared planner and time-align to intercept
					# (arrive at intercept after itc.t_hit_s seconds from now)
					# self.plan_smart(itc.x_mm, itc.y_mm, 0.0, 0.0, t_hit_s=itc.t_hit_s)
					x = float(itc.x_mm); y = float(itc.y_mm)
					self.target[0] = clamp(x, 0.0, self.X_MAX)
					self.target[1] = clamp(y, 0.0, self.Y_MAX)
					self.state.mode = MODE_TARGET
					try:
						self.prev_targets.append( (self.target[0], self.target[1], time.time()) )
					except Exception:
						pass
					
					# Check if carriage is in catch zone
					dist = math.hypot(itc.x_mm - self.state.x, itc.y_mm - self.state.y)
					catch_radius = CUP_RADIUS_MM - (0.25 * 2 * BALL_RADIUS_MM)
					if dist <= catch_radius and self.first_in_zone_time is None:
						self.first_in_zone_time = now

		if self.live_hist_enabled:
			if now - self.hist_last >= 0.01:
				self.hist_last = now
				v_now = math.hypot(self.state.vx, self.state.vy)
				self.hist.append((now, v_now))
				cutoff = now - self.hist_window_s
				while self.hist and self.hist[0][0] < cutoff:
					self.hist.popleft()
		else:
			# If disabled, keep it empty so plotting work is zero
			if self.hist:
				self.hist.clear()
		
		if now - self.last_ctrl_pub > 0.25:  # publish at 4 Hz
			self.ctrl_pub.publish({"mode": self.authority, "send_arduino": self.send_arduino}, ttl=1.0)
			self.last_ctrl_pub = now

		if not self.performance_mode and now - self.last_status_time >= 1.0/STATUS_HZ:
			self.last_status_time = now
			# print(self.build_status(), flush=True)

		if (self.authority == "SIM" and self.send_arduino and self.hw and (now - self._last_hw_tx) >= self._hw_min_period):

			if self.hw:
				try:
					self.hw.poll_print(1)
				except Exception as e:
					# Port likely in use by another process (e.g., Main UI)
					print(f"[SIM] Hardware poll failed (port may be in use): {e}")
					print("[SIM] Auto-disconnecting to prevent GUI freeze...")
					# Auto-disconnect to prevent continuous freezing
					try:
						self.disconnect_hw()
					except Exception:
						pass
					self.send_arduino = False
					self.hw_status = "Disconnected (port conflict)"
					return  # Skip rest of hardware commands this frame

			if self._last_mode_sent is None:
				for line in [
					f"P,MAX_V,{MAX_V_NORMAL:.1f}",
					f"P,MAX_A,{MAX_A_NORMAL:.1f}",
					f"P,MAX_X,{self.X_MAX:.1f}",
					f"P,MAX_Y,{self.Y_MAX:.1f}",
					"P,ASSUME_C,1",
					f"P,SOFT_M,{self.MARGIN:.1f}",
					"P,ASSUME_C,1",
				]:
					self._hw_send(line, force=True)
					# time.sleep(0.1)

			m = self.state.mode
			tx, ty = self.target

			if m == MODE_STOP:
				if self._last_mode_sent != MODE_STOP:
					self._hw_send("X", force=True)
					self._last_mode_sent = MODE_STOP

			elif m == MODE_HOME:
				if self._last_mode_sent != MODE_HOME:
					self._hw_send("H", force=True)
					self._last_mode_sent = MODE_HOME

			elif m == MODE_IDLE:
				# Tell Arduino to idle once; don't stream targets in idle
				if self._last_mode_sent != MODE_IDLE:
					self._hw_send("I", force=True)
					self._last_mode_sent = MODE_IDLE

			elif m == MODE_TARGET:
				sx, sy = self._hw_xy(tx, ty)
				self._hw_send(f"T,{sx:.1f},{sy:.1f}")
				self._last_mode_sent = MODE_TARGET

			elif m == MODE_SMART:
				sx, sy = self._hw_xy(tx, ty)
				self._hw_send(f"U,{sx:.1f},{sy:.1f},0.0,0.0")
				self._last_mode_sent = MODE_SMART
			
			elif m == MODE_JOYSTICK:
				if self._last_mode_sent != MODE_JOYSTICK:
					self._hw_send("J,0,0")
					self._last_mode_sent = MODE_JOYSTICK
			else:
				sx, sy = self._hw_xy(tx, ty)
				self._hw_send(f"T,{sx:.1f},{sy:.1f}")
				self._last_mode_sent = m

			self._last_hw_tx = now

	# def _refresh_plane_dims(self):
	# 	# Called when X_MAX/Y_MAX change or when swap_xy toggles.
	# 	ax = self.ax  # set this in your canvas builder
	# 	ax.set_xlim(0, self.X_MAX)
	# 	ax.set_ylim(0, self.Y_MAX)
	# 	# If you draw a background rect/wood or frame, update its width/height here.
	# 	if hasattr(self, "frame_rect"):
	# 		self.frame_rect.set_width(self.X_MAX)

	# ---------------------------------
	# Networking
	# ---------------------------------

	def server_thread(self):
		while self.running:
			try:
				with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
					s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
					s.bind((HOST, PORT))
					s.listen(1)
					print(f"Server listening on {HOST}:{PORT}")
					s.settimeout(1.0)
					while self.running:
						try:
							conn, addr = s.accept()
						except socket.timeout:
							continue
						with conn:
							conn.settimeout(0.5)
							print(f"Client connected from {addr}")
							try:
								conn.sendall(b"ACK,hello\n")
							except Exception:
								pass
							buf = b""
							while self.running:
								try:
									data = conn.recv(1024)
									if not data:
										break
									buf += data
									while b"\n" in buf:
										line, buf = buf.split(b"\n", 1)
										self.handle_command(line.decode("utf-8"), sock=conn)
								except socket.timeout:
									continue
								except ConnectionResetError:
									break
								except Exception:
									break
							print("Client disconnected")
			except Exception as e:
				print(f"Server error: {e}")
				time.sleep(1.0)

	def sim_loop_thread(self):
		prev = time.time()
		acc = 0.0
		while self.running:
			try:
				while True:
					cmd = self.cmd_q.get_nowait()
					self.handle_command(cmd)
			except queue.Empty:
				pass

			now = time.time()
			acc += now - prev
			prev = now
			while acc >= DT:
				self.update(DT)
				acc -= DT
			time.sleep(0.001)

# ===============================
# Embeddable Sim Canvas (Qt)
# ===============================

def build_sim_canvas(sim: GantrySim, get_smart_vx, get_smart_vy, get_show_trace, get_reveal):

	BORDER = 18
	DARK_BG   = (0.06, 0.07, 0.09) 
	AX_BG     = (0.10, 0.12, 0.14) 
	FG_LIGHT  = (0.92, 0.94, 0.96) 
	GREY_LIGHT= (0.80, 0.80, 0.83) 
	GREY_DARK = (0.18, 0.19, 0.20) 
	BELT_C    = (0.00, 0.00, 0.00) 

	fig = Figure(figsize=(12, 7), facecolor=DARK_BG, constrained_layout=True)
	canvas = FigureCanvas(fig)
	gs = fig.add_gridspec(1, 2, width_ratios=[4.2, 1.0],
							left=0.03, right=0.98, bottom=0.14, top=0.98,  # margins
							wspace=0.15)                                    # spacing
	ax = fig.add_subplot(gs[0, 0], facecolor=DARK_BG)
	ax_speed = fig.add_subplot(gs[0, 1], facecolor=DARK_BG)

	fig.set_constrained_layout_pads(w_pad=0.01, h_pad=0.01, wspace=0.15, hspace=0.01)
	ax.set_position(ax.get_position().padded(-BORDER/1000.0))

	# fig.patch.set_facecolor(DARK_BG)
	for a in (ax, ax_speed):
		a.set_facecolor(AX_BG)
		a.tick_params(colors=FG_LIGHT)
		a.spines['bottom'].set_color(FG_LIGHT)
		a.spines['top'].set_color(FG_LIGHT)
		a.spines['left'].set_color(FG_LIGHT)
		a.spines['right'].set_color(FG_LIGHT)

	ax.set_title("Simulator", fontsize=12, fontweight="bold", color=FG_LIGHT)
	ax_speed.set_title("Speed", fontsize=11, fontweight='bold', color=FG_LIGHT)
	ax_speed.set_xlabel("time (s)", fontsize=10, fontweight='bold', color=FG_LIGHT)
	ax_speed.set_ylabel("mm/s",     fontsize=10, fontweight='bold', color=FG_LIGHT)
	ax_speed.grid(True, alpha=0.18, color=FG_LIGHT)

	def _sync_speed_axis_box(_evt=None):
		# Make the speed axis share the exact vertical box of the sim axis
		pos_sim = ax.get_position()       
		pos_spd = ax_speed.get_position()
		ax_speed.set_position([pos_spd.x0, pos_sim.y0, pos_spd.width, pos_sim.height])

	canvas.mpl_connect("draw_event", _sync_speed_axis_box)

	# ---------- Tiled wood table background (under everything) ----------
	table_w = sim.X_MAX + 155.0
	table_h = sim.Y_MAX + 125.0
	table_extent = (-75.0, sim.X_MAX + 75.0, -50.0, sim.Y_MAX + 75.0)

	wood = mpimg.imread(WOOD_PATH)
	# Tile up to roughly cover the extent
	ty, tx = wood.shape[0], wood.shape[1]
	# target tiling factors (heuristic: 512 px per ~500 mm)
	tiles_x = max(1, int(math.ceil(table_w / 500.0)))
	tiles_y = max(1, int(math.ceil(table_h / 500.0)))
	wood_tiled = np.tile(wood, (tiles_y, tiles_x, 1)) if wood.ndim == 3 else np.tile(wood, (tiles_y, tiles_x))
	wood_im = ax.imshow(wood_tiled, extent=table_extent, origin="lower", zorder=0, interpolation="nearest")

	# ---------- Low-alpha workspace overlay (over wood, under gantry) ----------
	ws_rect = Rectangle((0, 0), sim.X_MAX, sim.Y_MAX,facecolor=(0, 0, 0, 0.2), edgecolor='none', zorder=1.5)
	ax.add_patch(ws_rect)
	logo = mpimg.imread(B_LOGO_PATH)

	def rect_center_and_size(r):
		cx = r.get_x() + r.get_width()/2.0
		cy = r.get_y() + r.get_height()/2.0
		return cx, cy, r.get_width(), r.get_height()

	ih, iw = logo.shape[:2]      
	cx, cy, rw, rh = rect_center_and_size(ws_rect)
	cy -= 15
	pad = 200
	s = min((rw-pad)/iw, (rh-pad)/ih)
	disp_w, disp_h = iw*s, ih*s

	x0 = cx - disp_w/2.0; x1 = cx + disp_w/2.0
	y0 = cy - disp_h/2.0; y1 = cy + disp_h/2.0

	logo_im = ax.imshow(logo, extent=(x0,x1,y0,y1), alpha=0.2, zorder=0, interpolation="nearest")

	_pred_cache = {"tx": None, "ty": None, "ts": 0.0, "xs": [], "ys": [], "eta": "—"}

	# ---------- Light grey beams (rails + crossbar) ----------
	LIGHT_GREY = (0.82, 0.82, 0.82)
	rail_left  = Rectangle((-RAIL_W-CARR_W/2, -CARR_H/2), RAIL_W, sim.Y_MAX+CARR_H,
						facecolor=LIGHT_GREY, edgecolor='none', zorder=2)
	rail_right = Rectangle((sim.X_MAX+CARR_W/2, -CARR_H/2), RAIL_W, sim.Y_MAX+CARR_H,
						facecolor=LIGHT_GREY, edgecolor='none', zorder=2)
	ax.add_patch(rail_left); ax.add_patch(rail_right)

	crossbar = Rectangle((-CARR_W/2, 0), sim.X_MAX+CARR_W, CROSSBAR_H,
						facecolor=LIGHT_GREY, edgecolor='none', zorder=3)
	ax.add_patch(crossbar)
	
	MID_GREY = (0.5, 0.5, 0.5)
	rail_left_mid  = Rectangle((-2*RAIL_W/3-CARR_W/2, -CARR_H/2), RAIL_W/3, sim.Y_MAX+CARR_H,
						facecolor=MID_GREY, edgecolor='none', zorder=2)
	rail_right_mid = Rectangle((sim.X_MAX+CARR_W/2+RAIL_W/3, -CARR_H/2), RAIL_W/3, sim.Y_MAX+CARR_H,
						facecolor=MID_GREY, edgecolor='none', zorder=2)
	ax.add_patch(rail_left_mid); ax.add_patch(rail_right_mid)

	crossbar_mid = Rectangle((-CARR_W/2, CROSSBAR_H/3), sim.X_MAX+CARR_W, CROSSBAR_H/3,
						facecolor=MID_GREY, edgecolor='none', zorder=3)
	ax.add_patch(crossbar_mid)

	# ---------- White cart on crossbar + two side carts on rails ----------
	carriage = Rectangle((0, 0), CARR_W, CARR_H, facecolor="white",
						edgecolor="#999999", linewidth=1.0, zorder=4)
	ax.add_patch(carriage)

	# side carts centered on each rail, sliding with the same y as the crossbar
	side_cart_L = Rectangle((0, 0), CARR_H, CARR_W, facecolor="white",
							edgecolor="#999999", linewidth=1.0, zorder=4)
	side_cart_R = Rectangle((0, 0), CARR_H, CARR_W, facecolor="white",
							edgecolor="#999999", linewidth=1.0, zorder=4)
	ax.add_patch(side_cart_L); ax.add_patch(side_cart_R)

	(center_dot,) = ax.plot([], [], marker='o', markersize=4, color='white', zorder=6)
	(target_dot,) = ax.plot([], [], marker='x', markersize=6, color='#ff5252', zorder=6)

	top_hold_L = Rectangle((0, 0), CARR_H, CARR_H, facecolor="white",edgecolor="#999999", linewidth=1.0, zorder=4)
	top_hold_R = Rectangle((0, 0), CARR_H, CARR_H, facecolor="white",edgecolor="#999999", linewidth=1.0, zorder=4)
	bot_hold_L = Rectangle((0, 0), CARR_H, CARR_H, facecolor="white",edgecolor="#999999", linewidth=1.0, zorder=4)
	bot_hold_R = Rectangle((0, 0), CARR_H, CARR_H, facecolor="white",edgecolor="#999999", linewidth=1.0, zorder=4)
	ax.add_patch(top_hold_L); ax.add_patch(top_hold_R); ax.add_patch(bot_hold_L); ax.add_patch(bot_hold_R)

	# ---------- Motors = dark grey; pulleys = very light grey ----------
	MOTOR_GREY = "#636363"
	PULLEY_GREY = (0.92, 0.92, 0.92)

	def motor_centers():
		return (
			(-RAIL_W/2.0 - CARR_W/2.0,            -CARR_H - GEAR_RADIUS_MM*1.1),
			(sim.X_MAX + RAIL_W/2.0 + CARR_W/2.0, -CARR_H - GEAR_RADIUS_MM*1.1)
		)

	motorA = Circle(motor_centers()[0], radius=GEAR_RADIUS_MM,
					facecolor=MOTOR_GREY, edgecolor=MOTOR_GREY, zorder=6)
	motorB = Circle(motor_centers()[1], radius=GEAR_RADIUS_MM,
					facecolor=MOTOR_GREY, edgecolor=MOTOR_GREY, zorder=6)
	ax.add_patch(motorA); ax.add_patch(motorB)
	motorA_dot, = ax.plot([], [], marker='o', markersize=4, color='white', zorder=7)
	motorB_dot, = ax.plot([], [], marker='o', markersize=4, color='white', zorder=7)

	idler_top_L = Circle((0, 0), radius=IDLER_RADIUS_MM*0.8, facecolor=PULLEY_GREY, edgecolor='none', zorder=6)
	idler_top_R = Circle((0, 0), radius=IDLER_RADIUS_MM*0.8, facecolor=PULLEY_GREY, edgecolor='none', zorder=6)
	idler_bot_L = Circle((0, 0), radius=IDLER_RADIUS_MM*0.8, facecolor=PULLEY_GREY, edgecolor='none', zorder=6)
	idler_bot_R = Circle((0, 0), radius=IDLER_RADIUS_MM*0.8, facecolor=PULLEY_GREY, edgecolor='none', zorder=6)
	for c in (idler_top_L, idler_top_R, idler_bot_L, idler_bot_R):
		ax.add_patch(c)

	# Attach points remain black for contrast
	attach_L = Circle((0.0, 0.0), radius=IDLER_RADIUS_MM*0.8, facecolor='black', edgecolor='none', zorder=6)
	attach_R = Circle((0.0, 0.0), radius=IDLER_RADIUS_MM*0.8, facecolor='black', edgecolor='none', zorder=6)
	ax.add_patch(attach_L); ax.add_patch(attach_R)

	# ---------- Belts: dotted and BLACK ----------
	belt_kwargs = dict(linewidth=2.0, linestyle=DASH_STYLE, color="black")
	belt_left        = Line2D([], [], **belt_kwargs); ax.add_line(belt_left)
	belt_right       = Line2D([], [], **belt_kwargs); ax.add_line(belt_right)
	belt_l_vert_top  = Line2D([], [], **belt_kwargs); ax.add_line(belt_l_vert_top)
	belt_l_vert_bot  = Line2D([], [], **belt_kwargs); ax.add_line(belt_l_vert_bot)
	belt_r_vert_top  = Line2D([], [], **belt_kwargs); ax.add_line(belt_r_vert_top)
	belt_r_vert_bot  = Line2D([], [], **belt_kwargs); ax.add_line(belt_r_vert_bot)
	belt_top_l       = Line2D([], [], **belt_kwargs); ax.add_line(belt_top_l)
	belt_top_r       = Line2D([], [], **belt_kwargs); ax.add_line(belt_top_r)
	belt_bot         = Line2D([], [], **belt_kwargs); ax.add_line(belt_bot)

	# Non-smart preview (thin red)
	path_line, = ax.plot([], [], '-', color='#ff5252', linewidth=2.0, alpha=0.55, zorder=5)

	# === Smart colored paths: solid Hermite + dotted tail ===
	speed_norm = mcolors.Normalize(vmin=0.0, vmax=max(1.0, motor_vmax_mm_s()))
	lc_hermite = LineCollection([], cmap='inferno', norm=speed_norm, linewidths=2.8, alpha=0.95, zorder=9)
	lc_tail    = LineCollection([], cmap='inferno', norm=speed_norm, linewidths=2.8, alpha=0.95, zorder=9)
	lc_tail.set_linestyle((0, (1, 8)))  # dotted
	ax.add_collection(lc_hermite)
	ax.add_collection(lc_tail)

	# # Speed panel (light on dark)
	hist_line, = ax_speed.plot([], [], lw=1.5, color=FG_LIGHT, zorder=4)
	# ax_speed.set_title("Speed", fontsize=10, pad=6, color=FG_LIGHT)
	# ax_speed.set_xlabel("time (s)", fontsize=9, color=FG_LIGHT)
	# ax_speed.set_ylabel("mm/s", fontsize=9, color=FG_LIGHT)
	# ax_speed.grid(True, alpha=0.25, color=AXIS_GRID)

	# Intercept marker (red→green after T_int)
	(intercept_dot,) = ax.plot([], [], marker='x', markersize=8, color='red', zorder=11)
	
	# Received intercepts history (onion-skin effect)
	received_intercepts_scatter = ax.scatter([], [], s=50, c='red', marker='o', 
											  alpha=0.6, edgecolors='darkred', 
											  linewidths=1.5, zorder=10, label='Received Targets')

	hud = ax.text(0.1, -0.1, "", transform=ax.transAxes, va='top', ha='left',
              fontsize=10, fontweight="bold", color=FG_LIGHT, clip_on=False)
	spd_txt = ax.text(0.5, -0.15, "", transform=ax.transAxes, va='top', ha='center',
					fontsize=10, fontweight='bold', color=FG_LIGHT, clip_on=False)

	# TX LED + label, also below the plot
	tx_led = Circle((0.80, -0.1), radius=0.02, transform=ax.transAxes,
					facecolor='lightgray', edgecolor=FG_LIGHT, linewidth=0.8, zorder=12, clip_on=False)
	ax.add_patch(tx_led)
	tx_lbl = ax.text(0.83, -0.1, "TX", transform=ax.transAxes, va='top', ha='left',
					fontsize=9, fontweight='bold', color=FG_LIGHT)


	smart_simple, = ax.plot([], [], '-',  linewidth=2.0, color='#ff5252', alpha=0.55, zorder=5)
	smart_tail_simple, = ax.plot([], [], linestyle=(0,(1,2)), lw=2.0, color='#ff5252', alpha=0.55, zorder=5)

	actual_path_line, = ax.plot([], [], '-', color=FG_LIGHT, alpha=0.28, linewidth=2.0, zorder=8)

	# --- BLACK COVER that hides the sim (defaults hidden) ---
	cover_rect = Rectangle(xy=(-75.0-5.0,-50.0-5.0), width=sim.X_MAX+150+10, height=sim.Y_MAX+125+12, facecolor='black', edgecolor='none',zorder=100, visible=False)
	ax.add_patch(cover_rect)

	ws_top_rect = Rectangle((0, 0), sim.X_MAX, sim.Y_MAX,facecolor=(0,0,0, 0.0), edgecolor='white', zorder=101, linewidth=5)
	ax.add_patch(ws_top_rect)

	wlogo = mpimg.imread(W_LOGO_PATH)
	ih, iw = wlogo.shape[:2]      
	cx, cy, rw, rh = rect_center_and_size(cover_rect)
	cy -= 15
	pad = 300
	s = min((rw-pad)/iw, (rh-pad)/ih)
	disp_w, disp_h = iw*s, ih*s

	x0 = cx - disp_w/2.0; x1 = cx + disp_w/2.0
	y0 = cy - disp_h/2.0; y1 = cy + disp_h/2.0
	cover_logo = ax.imshow(wlogo, extent=(x0, x1, y0, y1), alpha=0.6, zorder=101, interpolation="nearest", visible=False)

	# Cup overlays (center follows carriage):
	#  - REVEAL ON: thin low-alpha red ring
	reveal_cup = Circle((sim.X_MAX/2.0, sim.Y_MAX/2.0),
		radius=CUP_RADIUS_MM, fill=False, linewidth=2.0,
		edgecolor=(1.0, 0.0, 0.0, 0.35),  # low alpha red outline
		zorder=102, visible=False
	)
	ax.add_patch(reveal_cup)

	#  - REVEAL OFF: solid red outline, white fill
	hidden_cup = Circle((sim.X_MAX/2.0, sim.Y_MAX/2.0),
		radius=CUP_RADIUS_MM, fill=True,
		facecolor='white', edgecolor='red', linewidth=2.0,
		zorder=102, visible=False
	)
	ax.add_patch(hidden_cup)


	def refresh_dims():
		ax.set_xlim(-FRAME_MARGIN, sim.X_MAX + FRAME_MARGIN)
		ax.set_ylim(-FRAME_MARGIN, sim.Y_MAX + FRAME_MARGIN)
		ws_rect.set_width(sim.X_MAX); ws_rect.set_height(sim.Y_MAX)
		rail_right.set_x(sim.X_MAX + CARR_W/2.0)
		rail_right.set_height(sim.Y_MAX + CARR_H)
		rail_left.set_height(sim.Y_MAX + CARR_H)
		crossbar.set_width(sim.X_MAX + CARR_W)
		crossbar_mid.set_width(sim.X_MAX + CARR_W)
		# side carts X positions fixed on rails
		side_cart_L.set_x(-RAIL_W - 3*CARR_H/4)
		side_cart_R.set_x(sim.X_MAX + RAIL_W- CARR_H/4.0)

		table_extent = (-75.0, sim.X_MAX + 75.0, -50.0, sim.Y_MAX + 75.0)

		cover_rect.set_xy((table_extent[0]-2, table_extent[2]-2))
		cover_rect.set_width(sim.X_MAX+150+4); cover_rect.set_height(sim.Y_MAX+125+4)
		ws_top_rect.set_width(sim.X_MAX); ws_top_rect.set_height(sim.Y_MAX)
		
		wood_im.set_extent((table_extent))
		
		off = (CARR_H-RAIL_W)/2.0
		top_hold_L.set_xy((off-RAIL_W - CARR_H, sim.Y_MAX + CARR_H/2.0))
		top_hold_R.set_xy((-off+sim.X_MAX + CARR_W/2.0, sim.Y_MAX + CARR_H/2.0))
		bot_hold_L.set_xy((off-RAIL_W - CARR_H, -CARR_H))
		bot_hold_R.set_xy((-off+sim.X_MAX + CARR_W/2.0, -CARR_H))
		a_c, b_c = motor_centers()
		motorA.center = a_c; motorB.center = b_c
		motorA.set_radius(GEAR_RADIUS_MM); motorB.set_radius(GEAR_RADIUS_MM)

		ih, iw = wlogo.shape[:2]      
		cx, cy, rw, rh = rect_center_and_size(cover_rect)
		cy -= 15
		pad = 300
		s = min((rw-pad)/iw, (rh-pad)/ih)
		disp_w, disp_h = iw*s, ih*s

		x0 = cx - disp_w/2.0; x1 = cx + disp_w/2.0
		y0 = cy - disp_h/2.0; y1 = cy + disp_h/2.0
		cover_logo.set_extent((x0, x1, y0, y1))

		ih, iw = logo.shape[:2]      
		cx, cy, rw, rh = rect_center_and_size(ws_rect)
		cy -= 15
		pad = 200
		s = min((rw-pad)/iw, (rh-pad)/ih)
		disp_w, disp_h = iw*s, ih*s

		x0 = cx - disp_w/2.0; x1 = cx + disp_w/2.0
		y0 = cy - disp_h/2.0; y1 = cy + disp_h/2.0

		logo_im.set_extent((x0,x1,y0,y1))

		# x_left  = -CARR_W/2.0
		# x_right = sim.X_MAX + CARR_W/2.0
		# idler_end_L.center = (x_left  - RAIL_W/2.0, sim.Y_MAX + CARR_H/2.0 + IDLER_RADIUS_MM)
		# idler_end_R.center = (x_right + RAIL_W/2.0, sim.Y_MAX + CARR_H/2.0 + IDLER_RADIUS_MM)

	refresh_dims()
	last_dims = {"x": sim.X_MAX, "y": sim.Y_MAX, "r": GEAR_RADIUS_MM}
	last_flip = {"xy": sim.swap_xy, "x": sim.flip_x, "y": sim.flip_y}
	last_version = -1

	# Persist last smart viz until the next command
	latched = {
		"has": False, "cmd_time": 0.0,
		"ts": [], "xs": [], "ys": [], "vs": [],
		"split_idx": 0, "T_int": 0.0, "T_total": 0.0, "v_int": 0.0,
		"p1": (0.0, 0.0)
	}

	def apply_perf_flags():
		ax_speed.set_visible(not sim.performance_mode)
		show_pretty = not sim.performance_mode
		lc_hermite.set_visible(show_pretty)
		lc_tail.set_visible(show_pretty)
		smart_simple.set_visible(not show_pretty)
		smart_tail_simple.set_visible(not show_pretty)
		try:
			interval = 34 if sim.performance_mode else int(1000/60.0)
			fig._ani.event_source.setInterval(interval)
		except Exception:
			pass

	def update_geometry(x, y):
		x_left  = -CARR_W/2.0
		x_right = sim.X_MAX + CARR_W/2.0
		crossbar.set_xy((-CARR_W/2, y - CROSSBAR_H/2.0))
		crossbar_mid.set_xy((-CARR_W/2, y - CROSSBAR_H/6.0))
		carriage.set_xy((x - CARR_W/2.0, y - CARR_H/2.0))
		# side carts follow the crossbar's Y
		side_cart_L.set_y(y - 3*CARR_H/4.0)
		side_cart_R.set_y(y - 3*CARR_H/4.0)
		# belts
		idler_top_L.center = (x_left,  y + CARR_H/2.0)
		idler_top_R.center = (x_right, y + CARR_H/2.0)
		idler_bot_L.center = (x_left,  y - 3*CARR_H/4)
		idler_bot_R.center = (x_right, y - 3*CARR_H/4)
		belt_l_vert_top.set_data([x_left, x_left], [y + CARR_H/2.0, sim.Y_MAX+CARR_H/2.0+IDLER_RADIUS_MM])
		belt_l_vert_bot.set_data([x_left+GEAR_RADIUS_MM-RAIL_W/2.0, x_left], [-CARR_H/2.0-GEAR_RADIUS_MM, y - CARR_H])
		belt_r_vert_top.set_data([x_right, x_right], [y + CARR_H/2.0, sim.Y_MAX+CARR_H/2.0+IDLER_RADIUS_MM])
		belt_r_vert_bot.set_data([x_right-GEAR_RADIUS_MM+RAIL_W/2.0, x_right], [-CARR_H/2.0-GEAR_RADIUS_MM, y - CARR_H])
		belt_left.set_data([x_left-GEAR_RADIUS_MM-RAIL_W/2.0, x_left-RAIL_W],
						[-CARR_H/2.0-GEAR_RADIUS_MM, sim.Y_MAX+CARR_H/2.0+IDLER_RADIUS_MM])
		belt_right.set_data([x_right+GEAR_RADIUS_MM+RAIL_W/2.0, x_right+RAIL_W],
							[-CARR_H/2.0-GEAR_RADIUS_MM, sim.Y_MAX+CARR_H/2.0+IDLER_RADIUS_MM])
		belt_top_l.set_data([x_left, x-CARR_W/2.0], [y + CARR_H/2.0, y + CARR_H/2.0])
		belt_top_r.set_data([x_right, x+CARR_W/2.0], [y + CARR_H/2.0, y + CARR_H/2.0])
		belt_bot.set_data([x_left, x_right], [y - 3*CARR_H/4, y - 3*CARR_H/4])
		attach_L.center = (x - CARR_W/2.0, y + CARR_H/2.0)
		attach_R.center = (x + CARR_W/2.0, y + CARR_H/2.0)

	def set_dash_offset(line: Line2D, offset_pts: float):
		line.set_linestyle((offset_pts, DASH_STYLE[1]))

	def on_motion(event):
		if event.inaxes is not ax or event.xdata is None or event.ydata is None:
			with sim.lock: sim.mouse_inside = False
			return
		x, y = float(event.xdata), float(event.ydata)
		inside = (0.0 <= x <= sim.X_MAX) and (0.0 <= y <= sim.Y_MAX)
		with sim.lock:
			sim.mouse_inside = inside
			if inside and sim.mouse_down: sim.mouse_xy = (x, y)

	def on_leave(_):
		with sim.lock: sim.mouse_inside = False

	def on_press(event):
		if event.inaxes is not ax: 
			return
		if event.button == 1:  # left button
			with sim.lock: 
				sim.mouse_down = True

	def on_release(event):
		if event.button == 1:
			with sim.lock: 
				sim.mouse_down = False

	canvas.mpl_connect('motion_notify_event', on_motion)
	canvas.mpl_connect('figure_leave_event', on_leave)
	canvas.mpl_connect('button_press_event', on_press)
	canvas.mpl_connect('button_release_event', on_release)

	# === speed panel: colored line (solid Hermite + dotted tail) ===
	lc_speed      = LineCollection([], cmap='inferno', norm=speed_norm, linewidths=2.0, alpha=0.95)
	lc_speed_tail = LineCollection([], cmap='inferno', norm=speed_norm, linewidths=2.0, alpha=0.95)
	lc_speed_tail.set_linestyle((0, (1, 1)))
	ax_speed.add_collection(lc_speed)
	ax_speed.add_collection(lc_speed_tail)
	cur_dot, = ax_speed.plot([], [], 'o', ms=5, color=FG_LIGHT, zorder=5)

	# ax_speed.set_title("Speed", fontsize=10, pad=6)
	# ax_speed.set_xlabel("time (s)", fontsize=9)
	# ax_speed.set_ylabel("mm/s", fontsize=9)
	# ax_speed.grid(True, alpha=0.25)

	# keep handles to marker lines/labels to clear on rebuild
	speed_markers = {"vmax": None, "vint": None, "tint_line": None, "tint_lbl": None, "vmax_txt": None, "vint_txt": None, "timp_line": None}

	def clear_markers():
		for k, obj in list(speed_markers.items()):
			if obj is not None:
				try: obj.remove()
				except Exception: pass
				speed_markers[k] = None

	def rebuild_speed_panel(ts, vs, split_idx, T_int, T_total, v_int):
		if sim.performance_mode:
			clear_markers()
			lc_speed.set_segments([]); lc_speed_tail.set_segments([])
			cur_dot.set_data([], []); cur_dot.set_visible(False)
			return

		clear_markers()
		if len(ts) < 2:
			lc_speed.set_segments([]); lc_speed.set_array(np.array([]))
			lc_speed_tail.set_segments([]); lc_speed_tail.set_array(np.array([]))
			ax_speed.set_xlim(0, 1); ax_speed.set_ylim(0, 1)
			return

		ax_speed.set_xlim(0, max(1.0, T_total))
		vmax = max(1.0, float(np.max(vs)))
		ax_speed.set_ylim(0, vmax * 1.10)

		pts = np.column_stack([ts, vs])
		segs = np.stack([pts[:-1], pts[1:]], axis=1)
		cvals = 0.5 * (np.array(vs[:-1]) + np.array(vs[1:]))
		split_idx = int(min(max(0, split_idx), len(segs)))

		lc_speed.set_segments(segs[:split_idx])
		lc_speed.set_array(cvals[:split_idx])
		lc_speed.set_clim(0.0, vmax)

		lc_speed_tail.set_segments(segs[split_idx:])
		lc_speed_tail.set_array(cvals[split_idx:])
		lc_speed_tail.set_clim(0.0, vmax)
		ensure_dotted(lc_speed_tail)

		# horizontal guide lines in light grey
		speed_markers["vmax"] = ax_speed.axhline(vmax, ls=(0, (2, 2)), lw=1.2, color=FG_LIGHT, alpha=0.5, zorder=2)
		speed_markers["vint"] = ax_speed.axhline(v_int, ls=(0, (2, 2)), lw=1.2, color=FG_LIGHT, alpha=0.5, zorder=2)

		# numeric labels (light)
		speed_markers["vmax_txt"] = ax_speed.annotate(f"{vmax:.0f} mm/s",
			xy=(1.0, vmax), xycoords=('axes fraction','data'),
			xytext=(5, 0), textcoords='offset points', ha='left', va='center', fontsize=9, color=FG_LIGHT)
		speed_markers["vint_txt"] = ax_speed.annotate(f"{v_int:.0f} mm/s",
			xy=(1.0, v_int), xycoords=('axes fraction','data'),
			xytext=(5, 0), textcoords='offset points', ha='left', va='center', fontsize=9, color=FG_LIGHT)

		# vertical intercept time and bold label near bottom axis
		speed_markers["tint_line"] = ax_speed.axvline(T_int, color='gray', ls=':', lw=1.2, zorder=2)
		speed_markers["tint_lbl"]  = ax_speed.text(T_int, 0.02, f"t_int = {T_int:.2f}s",
			transform=ax_speed.get_xaxis_transform(), ha='center', va='bottom',
			fontsize=9, fontweight='bold', color='white')

		if sim.intercept_feedback is not None:
			ts, vs = zip(*sim.hist)
			ts = np.array(ts)
			t0 = ts[0]
			ts_rel = ts - t0
			vs = np.array(vs)
			t_imp = sim.intercept_feedback.get("impact_time", None)
			if t_imp is not None:
				t_rel = max(0.0, t_imp - t0)
				imp_line = ax_speed.axvline(t_rel, color='cyan', ls='--', lw=1.5, zorder=3)
				speed_markers["timp_line"] = imp_line
			
			print(f"[SIM] Impact line at T_int={T_int:.3f}s, "
			f"speed ts range={ts_rel[0]:.3f}..{ts_rel[-1]:.3f}")
		
	def ensure_dotted(lc):
		lc.set_linestyle((0, (1, 6)))
		lc.set_capstyle('round')
		lc.set_joinstyle('round')

	def update_plot(_frame):
		nonlocal last_version
		apply_perf_flags()
		_sync_speed_axis_box()

		if (last_dims["x"] != sim.X_MAX) or (last_dims["y"] != sim.Y_MAX) or (last_dims["r"] != GEAR_RADIUS_MM):
			refresh_dims()
			last_dims["x"], last_dims["y"], last_dims["r"] = sim.X_MAX, sim.Y_MAX, GEAR_RADIUS_MM
		
		if (last_flip["xy"] != sim.swap_xy or last_flip["x"] != sim.flip_x or last_flip["y"] != sim.flip_y):
			refresh_dims()
			last_flip["xy"], last_flip["x"], last_flip["y"] = sim.swap_xy, sim.flip_x, sim.flip_y

		with sim.lock:
			x, y   = sim.state.x, sim.state.y
			tx, ty = sim.target
			mode   = sim.state.mode
			auth   = sim.authority
			thA, thB = sim.state.thetaA, sim.state.thetaB
			vx_now, vy_now = sim.state.vx, sim.state.vy
			smart_active = sim.smart_active
			version = sim.smart_version
			p1 = sim.smart_p1
			t0 = sim.smart_t0
			T_int = sim.smart_T if smart_active else 0.0
			T_total = sim.smart_T_total if smart_active else 0.0
			split_idx = sim.smart_idx_int if smart_active else 0
			ts = list(sim.smart_sched_t) if smart_active else []
			xs = list(sim.smart_sched_x) if smart_active else []
			ys = list(sim.smart_sched_y) if smart_active else []
			vs = list(sim.smart_sched_v) if smart_active else []
			cmd_time = sim.last_cmd_time

		update_geometry(x, y)

		center_dot.set_data([x], [y])
		target_dot.set_data([tx], [ty])	

		r_indicator = GEAR_RADIUS_MM * 0.65
		axA = motorA.center[0] + r_indicator * math.cos(-thA)
		ayA = motorA.center[1] + r_indicator * math.sin(-thA)
		axB2 = motorB.center[0] + r_indicator * math.cos( thB)
		ayB2 = motorB.center[1] + r_indicator * math.sin( thB)
		motorA_dot.set_data([axA], [ayA]); motorB_dot.set_data([axB2], [ayB2])

		set_dash_offset(belt_top_l,      sim.belt_ofs['top_l'])
		set_dash_offset(belt_top_r,      sim.belt_ofs['top_r'])
		set_dash_offset(belt_bot,        sim.belt_ofs['bot'])
		set_dash_offset(belt_left,       sim.belt_ofs['left_outer'])
		set_dash_offset(belt_right,      sim.belt_ofs['right_outer'])
		set_dash_offset(belt_l_vert_top, sim.belt_ofs['l_vert_top'])
		set_dash_offset(belt_l_vert_bot, sim.belt_ofs['l_vert_bot'])
		set_dash_offset(belt_r_vert_top, sim.belt_ofs['r_vert_top'])
		set_dash_offset(belt_r_vert_bot, sim.belt_ofs['r_vert_bot'])

		# Non-smart preview
		# If a new command arrived, clear any latched viz
		if latched["has"] and cmd_time != latched["cmd_time"]:
			latched["has"] = False
			lc_hermite.set_segments([]); lc_tail.set_segments([])
			lc_speed.set_segments([]); lc_speed_tail.set_segments([])
			clear_markers()
			intercept_dot.set_data([], [])
			cur_dot.set_data([], [])
			actual_path_line.set_data([], [])

		# Decide what to show
		show_latched = latched["has"] and (cmd_time == latched["cmd_time"])
		show_smart_viz = smart_active or show_latched

		reveal_cup.center = (x, y)
		hidden_cup.center = (x, y)
		try:
			reveal_on = bool(get_reveal())
		except Exception:
			reveal_on = False
		
		if reveal_on:
			# Show true sim; subtle cup ring
			cover_rect.set_visible(False)
			if hasattr(cover_logo, "set_visible"):
				cover_logo.set_visible(False)
			reveal_cup.set_visible(True)
			hidden_cup.set_visible(False)
			ws_top_rect.set_visible(False)
		else:
			# Hide sim under the wood area: black mask + white logo + solid white-filled cup
			cover_rect.set_visible(True)
			if hasattr(cover_logo, "set_visible"):
				cover_logo.set_visible(True)
			ws_top_rect.set_visible(True)
			reveal_cup.set_visible(False)
			hidden_cup.set_visible(True)

		if not show_smart_viz and reveal_on:
			# Preview path as before
			xs_prev, ys_prev, eta = sim.predict_to_target(max_secs=20.0, dt_step=DT*2.0)
			path_line.set_data(xs_prev, ys_prev)

			# Live 2s speed history (only if enabled and not in perf mode)
			if (not sim.performance_mode) and sim.live_hist_enabled:
				with sim.lock:
					hist = list(sim.hist)
				if hist:
					t_now = hist[-1][0]
					xs_h = [2.0 - (t_now - t) for (t, _) in hist]
					ys_h = [v for (_, v) in hist]
					hist_line.set_data(xs_h, ys_h)
					ax_speed.set_xlim(0.0, 2.0)
					y_max = max(1.0, max(ys_h))
					ax_speed.set_ylim(0.0, y_max * 1.10)
				else:
					hist_line.set_data([], [])
			else:
				hist_line.set_data([], [])
		else:
			path_line.set_data([], [])
			hist_line.set_data([], [])

			# If active and this is a new plan, (re)build and also latch it
			if smart_active and version != last_version:
				last_version = version

				if len(xs) >= 2:
					pts = np.column_stack([xs, ys])
					segs = np.stack([pts[:-1], pts[1:]], axis=1)
					cvals = 0.5 * (np.array(vs[:-1]) + np.array(vs[1:]))
					split = int(min(max(0, split_idx), len(segs)))

					if not sim.performance_mode:
						vmax_c = max(1.0, np.max(cvals))
						lc_hermite.set_segments(segs[:split]); lc_hermite.set_array(cvals[:split]); lc_hermite.set_clim(0.0, vmax_c)
						lc_tail.set_segments(segs[split:]);    lc_tail.set_array(cvals[split:]);    lc_tail.set_clim(0.0, vmax_c)
						ensure_dotted(lc_tail)

						# Clear simple lines
						smart_simple.set_data([], [])
						smart_tail_simple.set_data([], [])
					else:
						# Feed simple lines only
						smart_simple.set_data(np.array(xs[:split+1]), np.array(ys[:split+1]))
						smart_tail_simple.set_data(np.array(xs[split:]), np.array(ys[split:]))

						# Clear heavy collections
						lc_hermite.set_segments([]); lc_hermite.set_array(np.array([]))
						lc_tail.set_segments([]);    lc_tail.set_array(np.array([]))
				else:
					# Clear everything
					lc_hermite.set_segments([]); lc_hermite.set_array(np.array([]))
					lc_tail.set_segments([]);    lc_tail.set_array(np.array([]))
					smart_simple.set_data([], [])
					smart_tail_simple.set_data([], [])

				# speed panel
				v_int = sim.smart_speed
				rebuild_speed_panel(ts, vs, split_idx, T_int, T_total, v_int)

				# latch this viz until the next command
				latched.update({
					"has": True, "cmd_time": cmd_time,
					"ts": ts, "xs": xs, "ys": ys, "vs": vs,
					"split_idx": split_idx, "T_int": T_int, "T_total": T_total,
					"v_int": v_int, "p1": p1,
				})

			with sim.lock:
				pts = list(sim.prev_targets)
			if pts and sim.authority == "LIVE":
				xs = [p[0] for p in pts]
				ys = [p[1] for p in pts]
				# Simple linear alpha ramp: oldest -> faintest
				n = max(1, len(xs))
				alphas = np.linspace(0.12, 0.55, n)  # faint .. stronger
				# Draw as tiny crosses; one PathCollection per slice keeps it fast enough
				# (or batch by 20s if you need more speed)
				ax.scatter(xs, ys, s=14, marker='x', c=[(*FG_LIGHT[:3], a) for a in alphas], zorder=5)

			# If we’re showing latched (not active), re-drive the collections from the snapshot
			if not smart_active and show_latched:
				xs = latched["xs"]; ys = latched["ys"]; vs = latched["vs"]
				ts = latched["ts"]; split_idx = latched["split_idx"]
				T_int = latched["T_int"]; T_total = latched["T_total"]; v_int = latched["v_int"]; p1 = latched["p1"]

				if len(xs) >= 2:
					pts = np.column_stack([xs, ys])
					segs = np.stack([pts[:-1], pts[1:]], axis=1)
					cvals = 0.5 * (np.array(vs[:-1]) + np.array(vs[1:]))
					split = int(min(max(0, split_idx), len(segs)))

					if not sim.performance_mode:
						vmax_c = max(1.0, np.max(cvals))
						lc_hermite.set_segments(segs[:split]); lc_hermite.set_array(cvals[:split]); lc_hermite.set_clim(0.0, vmax_c)
						lc_tail.set_segments(segs[split:]);    lc_tail.set_array(cvals[split:]);    lc_tail.set_clim(0.0, vmax_c)
						ensure_dotted(lc_tail)
						# rebuild speed panel from snapshot
						rebuild_speed_panel(ts, vs, split_idx, T_int, T_total, v_int)

						# Clear simple lines
						smart_simple.set_data([], [])
						smart_tail_simple.set_data([], [])
					else:
						# Feed simple lines only
						smart_simple.set_data(np.array(xs[:split+1]), np.array(ys[:split+1]))
						smart_tail_simple.set_data(np.array(xs[split:]), np.array(ys[split:]))

						# Clear heavy collections
						lc_hermite.set_segments([]); lc_hermite.set_array(np.array([]))
						lc_tail.set_segments([]);    lc_tail.set_array(np.array([]))

			# Intercept dot & ETA text
			intercept_dot.set_data([p1[0]], [p1[1]])
			if smart_active:
				t_now = time.time() - t0
				intercept_dot.set_color('green' if t_now >= T_int else 'red')

				# move current-speed dot
				if len(ts) >= 2:
					i = 0
					while i < len(ts)-1 and t_now > ts[i+1]:
						i += 1
					j = min(i+1, len(ts)-1)
					a = (t_now - ts[i]) / (ts[j] - ts[i]) if ts[j] > ts[i] else 0.0
					v_now = vs[i] * (1.0 - a) + vs[j] * a
					cur_dot.set_data([min(t_now, ts[-1])], [max(0.0, v_now)])
				else:
					cur_dot.set_data([], [])
			else:
				# latched: show final state
				intercept_dot.set_color('green')
				if latched["has"]:
					cur_dot.set_data([latched["ts"][-1]], [latched["vs"][-1] if latched["vs"] else 0.0])
				else:
					cur_dot.set_data([], [])

			if get_show_trace():
				with sim.lock:
					txs = list(sim.smart_trace_x)
					tys = list(sim.smart_trace_y)
				actual_path_line.set_data(txs, tys)
			else:
				actual_path_line.set_data([], [])
		
		if sim.performance_mode and show_smart_viz:
			if len(xs) >= 2:
				# Use the same split logic (Hermite vs tail)
				split = int(min(max(0, split_idx), len(xs)-1))
				smart_simple.set_data(np.asarray(xs[:split+1]), np.asarray(ys[:split+1]))
				smart_tail_simple.set_data(np.asarray(xs[split:]), np.asarray(ys[split:]))
			else:
				smart_simple.set_data([], [])
				smart_tail_simple.set_data([], [])

			# And make sure the heavy collections don't accidentally show
			lc_hermite.set_segments([]); lc_tail.set_segments([])

		if auth == "LIVE":
			spd_txt.set_text("LIVE: mirroring physical system")
			
			# Draw received intercepts (onion-skin effect)
			with sim.lock:
				intercepts = list(sim.received_intercepts)
			
			if intercepts:
				# Extract x, y coordinates
				xs_itc = [itc['x'] for itc in intercepts]
				ys_itc = [itc['y'] for itc in intercepts]
				ts = [r['ts'] for r in sim.received_intercepts]
				
				# Create fading alpha based on age (newer = more opaque)
				t_min = min(ts)
				t_max = max(ts)
				span = max(t_max - t_min, 1e-6)
				num_intercepts = len(intercepts)
				alphas = np.linspace(0.1, 0.8, num_intercepts)
				base_rgba = np.array(mcolors.to_rgba("red"))
				sizes = np.linspace(30, 60, num_intercepts)
				colors = []

				for t in ts:
					age_norm = (t - t_min) / span  # 0 = oldest, 1 = newest
					alpha = 0.25 + 0.55 * age_norm     # older = more transparent
					c = base_rgba.copy()
					c[3] = alpha
					colors.append(c)
				if colors:
					colors[-1] = np.array(mcolors.to_rgba("yellow"))
					colors[-1][3] = 1.0          # fully opaque
					sizes[-1] = sizes[-1] * 1.8  # much larger
				
				# Update scatter plot with fading effect
				received_intercepts_scatter.set_offsets(np.column_stack([xs_itc, ys_itc]))
				received_intercepts_scatter.set_sizes(sizes)
				received_intercepts_scatter.set_facecolors(colors)
			else:
				received_intercepts_scatter.set_offsets(np.empty((0, 2)))
		else:
			spd_txt.set_text(f"Mode: {mode}")
			# Clear intercepts when not in LIVE mode
			received_intercepts_scatter.set_offsets(np.empty((0, 2)))
		hud.set_text(f"Target: ({tx:.1f}, {ty:.1f})  |  Pos: ({x:.1f}, {y:.1f})")

		if not sim.performance_mode:
			blink = (sim.hw is not None and sim.send_arduino and sim.authority == "SIM"
					and time.time() < sim.tx_blink_until)
			tx_led.set_facecolor('limegreen' if blink else 'lightgray')


		# Draw interception feedback overlay
		with sim.lock:
			feedback = sim.intercept_feedback
			show_feedback = feedback is not None and time.time() < sim.feedback_display_until
		
		if show_feedback:
			# Draw colored overlay
			if feedback['success']:
				# Green overlay for success
				overlay_color = (0.0, 1.0, 0.0, 0.15)  # Low alpha green
			else:
				# Red overlay for failure
				overlay_color = (1.0, 0.0, 0.0, 0.15)  # Low alpha red
			
			# Draw rectangle overlay
			if not hasattr(update_plot, "feedback_rect"):
				update_plot.feedback_rect = Rectangle(
					(0, 0), sim.X_MAX, sim.Y_MAX,
					linewidth=0, facecolor=overlay_color, zorder=100
				)
				ax.add_patch(update_plot.feedback_rect)
			else:
				update_plot.feedback_rect.set_facecolor(overlay_color)
				update_plot.feedback_rect.set_visible(True)
			
			# Short one-liner for the badge
			short_text = (
				f"{feedback['success']}: {feedback['catch_type']} "
				f"({feedback['distance']:.1f} mm off, {feedback['overlap_pct']:.0f}% overlap)"
			)
			# Build feedback text
			if feedback['success']:
				feedback_text = f"INTERCEPTION SUCCESS - {feedback['catch_type']}\n"
				feedback_text += f"Distance: {feedback['distance']:.1f}mm from center\n"
				feedback_text += f"Ball overlap: {feedback['overlap_pct']:.0f}%\n"
				feedback_text += f"Time in catch zone: {feedback['time_in_zone']:.3f}s"
				text_color = 'lime'
			else:
				feedback_text = f"INTERCEPTION FAILED - {feedback['catch_type']}\n"
				feedback_text += f"Distance: {feedback['distance']:.1f}mm (needed < {feedback['catch_radius']:.1f}mm)\n"
				if feedback['catch_type'] == 'RIM_HIT':
					feedback_text += f"Ball likely hit the rim\n"
				feedback_text += f"Response time: {feedback['response_time']:.3f}s\n"
				feedback_text += f"Travel distance: {feedback['travel_distance']:.1f}mm"
				text_color = 'red'
			
			expanded = getattr(update_plot, "feedback_expanded", False)
			text_to_show = feedback_text if expanded else short_text

			if not hasattr(update_plot, "feedback_text"):
				# Small badge at top-left of the main axes
				update_plot.feedback_text = ax.text(
					0.02, 0.98, text_to_show,
					transform=ax.transAxes,
					ha="left", va="top",
					color="white",
					bbox=dict(boxstyle="round,pad=0.3", facecolor="black", alpha=0.7),
					fontsize=8,
					zorder=20,
				)
			else:
				update_plot.feedback_text.set_text(text_to_show)
				update_plot.feedback_text.set_visible(True)
			
			# Draw cup circle and impact point
			if not hasattr(update_plot, "cup_circle"):
				update_plot.cup_circle = Circle(
					feedback['carriage_pos'], CUP_RADIUS_MM,
					linewidth=2, edgecolor='white', facecolor='none', zorder=102
				)
				ax.add_patch(update_plot.cup_circle)
			else:
				update_plot.cup_circle.set_center(feedback['carriage_pos'])
				update_plot.cup_circle.set_visible(True)
			
			if not hasattr(update_plot, "impact_marker"):
				update_plot.impact_marker = ax.plot(
					[feedback['impact_pos'][0]], [feedback['impact_pos'][1]],
					marker='x', markersize=15, markeredgewidth=3,
					color='yellow', zorder=103
				)[0]
			else:
				update_plot.impact_marker.set_data(
					[feedback['impact_pos'][0]], [feedback['impact_pos'][1]]
				)
				update_plot.impact_marker.set_visible(True)
		else:
			# Hide feedback elements when not showing
			if hasattr(update_plot, "feedback_rect"):
				update_plot.feedback_rect.set_visible(False)
			if hasattr(update_plot, "feedback_text"):
				update_plot.feedback_text.set_visible(False)
			if hasattr(update_plot, "cup_circle"):
				update_plot.cup_circle.set_visible(False)
			if hasattr(update_plot, "impact_marker"):
				update_plot.impact_marker.set_visible(False)

		def _on_click(event):
			# Only care about clicks inside the main axes
			if event.inaxes is not ax:
				return
			if sim.intercept_feedback is None:
				return
			if not (sim.feedback_display_until and time.time() <= sim.feedback_display_until):
				return
			if event.xdata is None or event.ydata is None:
				return

			# Rough hitbox around where the badge lives (top-left quadrant)
			if event.xdata < sim.X_MAX * 0.5 and event.ydata > sim.Y_MAX * 0.5:
				update_plot.feedback_expanded = not getattr(update_plot, "feedback_expanded", False)
				# force an immediate redraw so text updates
				fig.canvas.draw_idle()

		fig.canvas.mpl_connect("button_press_event", _on_click)

		return ()

	ani = FuncAnimation(fig, update_plot, interval=1000/60.0)
	fig._ani = ani
	canvas._ani = ani
	apply_perf_flags()
	return fig, canvas

# ===============================
# Control Panel (Qt, side-by-side fields + old colors)
# ===============================

def run_control_panel(sim: GantrySim):
	# Shared values for sim click handler
	smart_vx_val = {"v": 0.0}
	smart_vy_val = {"v": 200.0}

	# Normal target (T)
	tgt_x_val    = {"v": 150.0}
	tgt_y_val    = {"v": 250.0}

	# Smart target (U) — separate from normal target
	smart_tgt_x_val = {"v": 150.0}
	smart_tgt_y_val = {"v": 250.0}

	cx_val       = {"v": 0.0}
	cy_val       = {"v": 0.0}
	sqw_val      = {"v": min(300.0, sim.X_MAX)}
	sqh_val      = {"v": min(300.0, sim.Y_MAX)}

	show_trace_val = {"v": True}

	w = QtWidgets.QWidget()
	w.setMaximumWidth(400)
	# w.setObjectName("controlPanel")
	root = QtWidgets.QVBoxLayout(w)
	root.setSpacing(10)

	# ---------- small helpers ----------
	def mk_spin(val, step, minv, maxv, cb, decimals=3, width=60):
		spin = QtWidgets.QDoubleSpinBox()
		spin.setRange(minv, maxv); spin.setSingleStep(step); spin.setDecimals(decimals)
		spin.setValue(val["v"]); spin.setMaximumWidth(width)
		def on_change(v):
			val["v"] = float(v); cb(float(v))
		spin.valueChanged.connect(on_change)
		return spin

	def pair_row(label_left, spin_left, label_right, spin_right):
		row = QtWidgets.QHBoxLayout()
		row.addWidget(QtWidgets.QLabel(label_left))
		row.addWidget(spin_left)
		row.addSpacing(10)
		row.addWidget(QtWidgets.QLabel(label_right))
		row.addWidget(spin_right)
		row.addStretch(1)
		return row
	
	def pair_row_but(label_left, spin_left, label_right, spin_right, button):
		row = QtWidgets.QHBoxLayout()
		row.addWidget(QtWidgets.QLabel(label_left))
		row.addWidget(spin_left)
		row.addSpacing(10)
		row.addWidget(QtWidgets.QLabel(label_right))
		row.addWidget(spin_right)
		row.addStretch(1)
		row.addWidget(button)
		return row

	def pair_label_row(label_left, label_right):
		row = QtWidgets.QHBoxLayout()
		row.addStretch(1)
		row.addWidget(QtWidgets.QLabel(label_left))
		row.addSpacing(10)
		row.addWidget(QtWidgets.QLabel(label_right))
		row.addStretch(1)
		return row

	# Keep references so we can enable/disable whole groups in LIVE
	_cards_sim_only = []

	rb_sim  = QtWidgets.QRadioButton("Control Physical")
	rb_live = QtWidgets.QRadioButton("Mirror Physical")
	rb_sim.setChecked(sim.authority == "SIM")
	rb_live.setChecked(sim.authority == "LIVE")

	chk_send = QtWidgets.QCheckBox("Enable Output")
	chk_send.setChecked(bool(getattr(sim, "send_arduino", False)))
	def on_send_toggled(v):
		with sim.lock:
			enabled = bool(v)
			sim.send_arduino = enabled
    
		if not enabled and sim.hw is not None:
			print("[SIM] Disabling Arduino output - closing hardware connection...")
			try:
				sim.disconnect_hw()
				print("[SIM] Hardware disconnected successfully")
			except Exception as e:
				print(f"[SIM] Error closing hardware: {e}")	
			
	chk_send.toggled.connect(on_send_toggled)

	# Title
	if os.path.exists(GANTRY_W):
		small_logo = QtWidgets.QLabel()
		pm = QtGui.QPixmap(GANTRY_W).scaledToHeight(25, QtCore.Qt.SmoothTransformation)
		small_logo.setPixmap(pm)
		small_logo.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
		small_logo.setMinimumWidth(pm.width())
		spaced = QtWidgets.QHBoxLayout()
		for ch in " GANTRY SIM ":
			lbl = QtWidgets.QLabel(ch)
			lbl.setObjectName("titleLabel")
			spaced.addWidget(lbl, 1, QtCore.Qt.AlignCenter)
		spaced.addWidget(small_logo, 1, QtCore.Qt.AlignCenter) 
		spaced.addWidget(QtWidgets.QLabel('  '), 1, QtCore.Qt.AlignCenter) 
	root.addLayout(spaced)

	# Put a faint background logo behind everything; expanding events covers it
	if os.path.exists(W_LOGO_PATH):
		_bg_logo = BackgroundLogo(W_LOGO_PATH, opacity=0.08, parent=w)

		def _place_bg_logo_once():
			# scale to match the visible right-root width (with a small margin)
			margin = 50
			target_w = max(80, w.width() - 2*margin)  # avoid zero/silly values
			_bg_logo.set_scaled_width(target_w)

			# bottom-center placement (fixed; no future resizing)
			pw, ph = w.width(), w.height()
			lw, lh = _bg_logo.width(), _bg_logo.height()
			x = (pw - lw) // 2
			y = ph//2 - lh + 240
			_bg_logo.move(x, y)
			_bg_logo.lower()
			_bg_logo.show()

		QtCore.QTimer.singleShot(0, _place_bg_logo_once)

	row_auth = QtWidgets.QHBoxLayout()
	# row_auth.setSpacing(50)
	row_auth.addWidget(rb_sim); row_auth.addWidget(rb_live); row_auth.addStretch(1); row_auth.addWidget(chk_send)

	root.addLayout(row_auth)

	# --- Right sidebar (cards) ---
	scroll = QtWidgets.QScrollArea()
	scroll.setWidgetResizable(True)
	root.addWidget(scroll, 1)

	right_host = QtWidgets.QWidget()
	right = QtWidgets.QVBoxLayout(right_host)
	right.setContentsMargins(0,0,0,0)
	right.setSpacing(12)
	scroll.setWidget(right_host)

	# ---------- HARDWARE I/O ----------
	if 1:
		hw_card = CollapsibleCard("HARDWARE I/O", start_collapsed=True, parent=w)
		hw_card._button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
		hw_card._button.setStyleSheet(hw_card._button.styleSheet() + " text-align:center;")
		c_hw = hw_card.content_layout()

		row_port = QtWidgets.QHBoxLayout()
		port_edit = QtWidgets.QLineEdit()
		port_edit.setPlaceholderText("e.g. COM3 or /dev/ttyACM0")
		port_edit.setText(sim.hw_port)
		port_edit.setMaximumWidth(50)
		baud_spin = QtWidgets.QSpinBox(); baud_spin.setRange(1200, 1000000); baud_spin.setSingleStep(1200); baud_spin.setValue(sim.hw_baud)
		btn_connect = QtWidgets.QPushButton("Connect")
		btn_disconnect = QtWidgets.QPushButton("Disconnect")
		status_lbl = QtWidgets.QLabel(sim.hw_status)

		def do_connect():
			port = port_edit.text().strip()
			baud = int(baud_spin.value())
			try:
				sim.connect_hw(port, baud)
			except Exception:
				pass
			status_lbl.setText(sim.hw_status)

		def do_disconnect():
			sim.disconnect_hw()
			status_lbl.setText(sim.hw_status)

		btn_connect.clicked.connect(do_connect)
		btn_disconnect.clicked.connect(do_disconnect)

		row_port.addWidget(QtWidgets.QLabel("Port:")); row_port.addWidget(port_edit, 1)
		row_port.addWidget(QtWidgets.QLabel("Baud:")); row_port.addWidget(baud_spin)
		row_port.addWidget(btn_connect); row_port.addWidget(btn_disconnect)
		c_hw.addLayout(row_port)
		c_hw.addWidget(status_lbl)
		right.addWidget(hw_card)
		_cards_sim_only.append(hw_card)

	# ---------- GEOMETRY & PARAMS ----------
	if 1:
		geo_card = CollapsibleCard("SIM PARAMS", start_collapsed=True, parent=w)
		geo_card._button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
		geo_card._button.setStyleSheet(geo_card._button.styleSheet() + " text-align:center;")
		c_geo = geo_card.content_layout()

		def on_gearr(v):
			global GEAR_RADIUS_MM
			GEAR_RADIUS_MM = max(1.0, v)
		def on_motor_rpm(v):
			global MOTOR_RPM_MAX
			MOTOR_RPM_MAX = max(1.0, v)

		reveal_chk = QtWidgets.QCheckBox("Reveal")
		reveal_chk.setChecked(False)  # default OFF, as requested

		# If you have a toolbar/row for controls:
		row_reveal = QtWidgets.QHBoxLayout()
		row_reveal.addStretch(1); row_reveal.addWidget(reveal_chk); row_reveal.addStretch(1)
		c_geo.addLayout(row_reveal)

		c_geo.addLayout(pair_label_row(f"Workspace X: {sim.X_MAX}",  f"Workspace Y: {sim.Y_MAX}"))
		spin_gearr  = mk_spin({"v": GEAR_RADIUS_MM}, 0.5, 1.0, 200.0, on_gearr, decimals=2)
		spin_rpm    = mk_spin({"v": MOTOR_RPM_MAX}, 10.0, 1.0, 50000.0, on_motor_rpm, decimals=0)
		c_geo.addLayout(pair_row("Gear radius", spin_gearr, "Motor RPM", spin_rpm))

		chk_trace = QtWidgets.QCheckBox("Show actual cart path")
		chk_trace.setChecked(True)
		def on_toggle(v): show_trace_val["v"] = bool(v)
		chk_trace.stateChanged.connect(on_toggle)

		row_over = QtWidgets.QHBoxLayout()
		row_over.addStretch(1); row_over.addWidget(chk_trace); row_over.addStretch(1)
		c_geo.addLayout(row_over)

		chk_perf = QtWidgets.QCheckBox("Performance mode (lean UI)")
		chk_perf.setChecked(False)

		chk_hist = QtWidgets.QCheckBox("Live speed history (non-SMART)")
		chk_hist.setToolTip("Disable to remove the scrolling 2s plot.")
		chk_hist.setChecked(True)

		def on_perf_toggled(checked):
			with sim.lock:
				sim.performance_mode = bool(checked)
			QtCore.QTimer.singleShot(0, lambda: None)

		def on_hist_toggled(checked):
			with sim.lock:
				sim.live_hist_enabled = bool(checked)

		chk_perf.toggled.connect(on_perf_toggled)
		chk_hist.toggled.connect(on_hist_toggled)

		row_vis = QtWidgets.QHBoxLayout()
		row_vis.addStretch(1)
		row_vis.addWidget(chk_perf)
		row_vis.addWidget(chk_hist)
		row_vis.addStretch(1)
		c_geo.addLayout(row_vis)

		btn_clear_targets = QtWidgets.QPushButton("Clear Mirror Targets")
		def _clear_prev_targets():
			with sim.lock:
				sim.prev_targets.clear()
		btn_clear_targets.clicked.connect(_clear_prev_targets)

		row_clear = QtWidgets.QHBoxLayout()
		row_clear.addStretch(1)
		row_clear.addWidget(btn_clear_targets)
		row_clear.addStretch(1)
		c_geo.addLayout(row_clear)

		row_speed = QtWidgets.QHBoxLayout()
		row_speed.addWidget(QtWidgets.QLabel("Max speed"))
		speed_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
		speed_slider.setRange(0, 100)
		speed_slider.setValue(20)  # default 60%
		speed_label = QtWidgets.QLabel("20%")
		# speed_slider.setFixedWidth(180)
		row_speed.addWidget(speed_slider)
		row_speed.addWidget(speed_label)
		c_geo.addLayout(row_speed)

		def apply_speed_pct(pct: int):
			# Convert percent → mm/s cap and reflect in sim + Arduino
			vmax_hw = motor_vmax_mm_s()     # mechanical/top theoretical in sim
			new_v = max(1.0, (pct / 100.0) * vmax_hw)

			# 1) Update sim’s own limit so path colors/physics match
			sim.handle_command(f"P,MAX_V,{new_v}")

			# 2) If streaming to Arduino, forward as well (one-shot on change)
			if sim.send_arduino:
				sim._hw_send(f"P,MAX_V,{new_v:.1f}", force=True)

		speed_slider.valueChanged.connect(lambda v: (speed_label.setText(f"{v}%"), apply_speed_pct(int(v))))

		right.addWidget(geo_card)

	# ---------- TARGETS & SMART ----------
	if 1:
		tgt_card = CollapsibleCard("TARGETS + PATHS", start_collapsed=True, parent=w)
		tgt_card._button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
		tgt_card._button.setStyleSheet(tgt_card._button.styleSheet() + " text-align:center;")
		c_tgt = tgt_card.content_layout()

		def do_target():
			x = tgt_x_val["v"]+sim.X_MAX/2; y = tgt_y_val["v"]+sim.Y_MAX/2
			sim.handle_command(f"{MODE_TARGET},{x},{y}")

		def do_smart():
			x = smart_tgt_x_val["v"]+sim.X_MAX/2; y = smart_tgt_y_val["v"]+sim.Y_MAX/2
			vx = smart_vx_val["v"];   vy = smart_vy_val["v"]
			sim.handle_command(f"{MODE_SMART},{x},{y},{vx},{vy}")

		def do_circle():
			sim.handle_command(f"{MODE_CIRCLE},{cx_val['v']+sim.X_MAX/2},{cy_val['v']+sim.Y_MAX/2}")

		def do_square():
			sim.handle_command(f"{MODE_SQUARE},{sqw_val['v']},{sqh_val['v']}")

		# Normal Target (T)
		c_tgt.addWidget(QtWidgets.QLabel(f'Targets 0 Centred, X: -{sim.X_MAX/2} to {sim.X_MAX/2}, Y: -{sim.Y_MAX/2} to {sim.Y_MAX/2} (mm)'))
		c_tgt.addWidget(QtWidgets.QLabel('Normal Target'))
		spin_tx = mk_spin(tgt_x_val, 5.0, -10000.0, 10000.0, lambda _: None, decimals=1)
		spin_ty = mk_spin(tgt_y_val, 5.0, -10000.0, 10000.0, lambda _: None, decimals=1)
		target_b = QtWidgets.QPushButton("Send")
		target_b.clicked.connect(do_target)
		c_tgt.addLayout(pair_row_but("X", spin_tx, "Y", spin_ty, target_b))

		# Smart Target (U)
		c_tgt.addWidget(QtWidgets.QLabel('Smart Target (Set Intercept Velocity)'))
		spin_stx = mk_spin(smart_tgt_x_val, 5.0, -10000.0, 10000.0, lambda _: None, decimals=1)
		spin_sty = mk_spin(smart_tgt_y_val, 5.0, -10000.0, 10000.0, lambda _: None, decimals=1)
		c_tgt.addLayout(pair_row("X", spin_stx, "Y", spin_sty))
		spin_svx = mk_spin(smart_vx_val, 10.0, -5000.0, 5000.0, lambda _: None, decimals=1)
		spin_svy = mk_spin(smart_vy_val, 10.0, -5000.0, 5000.0, lambda _: None, decimals=1)
		smart_b = QtWidgets.QPushButton("Send Smart")
		smart_b.clicked.connect(do_smart)
		c_tgt.addLayout(pair_row_but("vx", spin_svx, "vy", spin_svy, smart_b))
		
		# ---------- CIRCLE & SQUARE ----------
		c_tgt.addWidget(QtWidgets.QLabel('Circular Path'))
		spin_cx = mk_spin(cx_val, 5.0, -10000.0, 10000.0, lambda _: None, decimals=1)
		spin_cy = mk_spin(cy_val, 5.0, -10000.0, 10000.0, lambda _: None, decimals=1)
		circle_b = QtWidgets.QPushButton("Run Circle")
		circle_b.clicked.connect(do_circle)
		c_tgt.addLayout(pair_row_but("Centre X", spin_cx, "Centre Y", spin_cy, circle_b))

		c_tgt.addWidget(QtWidgets.QLabel('Rect Path'))
		spin_sw = mk_spin(sqw_val, 5.0, 1.0, 10000.0, lambda _: None, decimals=1)
		spin_sh = mk_spin(sqh_val, 5.0, 1.0, 10000.0, lambda _: None, decimals=1)
		square_b = QtWidgets.QPushButton("Run Rect")
		square_b.clicked.connect(do_square)
		c_tgt.addLayout(pair_row_but("Width", spin_sw, "Height", spin_sh, square_b))

		right.addWidget(tgt_card)
		_cards_sim_only.append(tgt_card)

	# ---------- QUICK TEST ----------
	if 1:
		tests_card = CollapsibleCard("RUN TESTING", start_collapsed=True, parent=w)
		tests_card._button.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
		tests_card._button.setStyleSheet(tests_card._button.styleSheet() + " text-align:center;")
		c_tests = tests_card.content_layout()

		row_opts = QtWidgets.QHBoxLayout()
		wait_chk = QtWidgets.QCheckBox("Wait for settle"); wait_chk.setChecked(True)
		dwell_lbl = QtWidgets.QLabel("Dwell:")
		dwell_spin = QtWidgets.QDoubleSpinBox(); dwell_spin.setRange(0.0, 5.0)
		dwell_spin.setSingleStep(0.1); dwell_spin.setDecimals(1); dwell_spin.setSuffix(" s"); dwell_spin.setValue(0.1)
		row_opts.addWidget(wait_chk); row_opts.addStretch(1); row_opts.addWidget(dwell_lbl); row_opts.addWidget(dwell_spin)
		c_tests.addLayout(row_opts)

		btn_seq = QtWidgets.QPushButton("Run Target → Smart")
		btn_cancel = QtWidgets.QPushButton("Cancel Pending Sequence")
		row_btns = QtWidgets.QHBoxLayout(); row_btns.addWidget(btn_seq); row_btns.addWidget(btn_cancel)
		c_tests.addLayout(row_btns)
		right.addWidget(tests_card)
		_cards_sim_only.append(tests_card)

	right.addStretch(1)
	for card in (hw_card, geo_card, tgt_card, tests_card):
		card.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Maximum)

	# ---------- COMMANDS ----------
	if 1:
		grid = QtWidgets.QGridLayout()

		def add_btn(r, c, text, f):
			b = QtWidgets.QPushButton(text); b.clicked.connect(f); grid.addWidget(b, r, c)

		add_btn(0, 0, "Idle (I)",   lambda: sim.handle_command(MODE_IDLE))
		add_btn(0, 1, "Stop (X)",   lambda: sim.handle_command(MODE_STOP))
		add_btn(1, 0, "Home (H)", lambda: sim.handle_command(MODE_HOME))
		add_btn(1, 1, "Mouse (M)",  lambda: sim.handle_command(MODE_MOUSE))
		add_btn(2, 0, "Joystick (J)",  lambda: sim.handle_command(MODE_JOYSTICK))
		add_btn(2, 1, "Clear", lambda: sim.clear_received_intercepts())
		root.addLayout(grid)
		_cards_sim_only.append(grid)

	# ---------- SIM/LIVE switching disables SIM-only cards ----------
	def on_auth_changed():
		with sim.lock:
			sim.authority = "LIVE" if rb_live.isChecked() else "SIM"
		enabled = rb_sim.isChecked()
		for card in _cards_sim_only:
			card.setEnabled(enabled)

	rb_sim.toggled.connect(on_auth_changed)
	rb_live.toggled.connect(on_auth_changed)
	# Apply once initially
	on_auth_changed()

	# ---------- Sequence logic (Qt timer) ----------
	seq = {"active": False, "phase": 0, "t_dwell": 0.0, "tx": 0.0, "ty": 0.0}

	def is_settled(tx, ty):
		with sim.lock:
			st = sim.state
			return (abs(st.x - tx) <= SNAP_POS and abs(st.y - ty) <= SNAP_POS
					and abs(st.vx) <= SNAP_VEL and abs(st.vy) <= SNAP_VEL)
	
	def get_reveal():
		return reveal_chk.isChecked()

	def start_seq():
		if seq["active"]: return
		tx = tgt_x_val["v"]; ty = tgt_y_val["v"]
		sim.handle_command(f"{MODE_TARGET},{tx},{ty}")
		seq.update({"active": True, "phase": 1, "t_dwell": 0.0, "tx": tx, "ty": ty})

	def cancel_seq():
		seq.update({"active": False, "phase": 0})

	btn_seq.clicked.connect(start_seq)
	btn_cancel.clicked.connect(cancel_seq)

	def apply_rcv_status(st):
		# Authority reflection
		rb_sim.blockSignals(True);  rb_live.blockSignals(True)
		rb_sim.setChecked(sim.authority == "SIM")
		rb_live.setChecked(sim.authority == "LIVE")
		rb_sim.blockSignals(False); rb_live.blockSignals(False)
		# Send-to-Arduino reflection
		chk_send.blockSignals(True)
		chk_send.setChecked(bool(sim.send_arduino))
		chk_send.blockSignals(False)

	def tick_seq():
		if seq["active"]:
			if seq["phase"] == 1:
				if (not wait_chk.isChecked()) or is_settled(seq["tx"], seq["ty"]):
					if wait_chk.isChecked() and dwell_spin.value() > 0.0:
						seq["phase"] = 2
						seq["t_dwell"] = time.time()
					else:
						seq["phase"] = 3
			elif seq["phase"] == 2:
				if time.time() - seq["t_dwell"] >= float(dwell_spin.value()):
					seq["phase"] = 3
			if seq["phase"] == 3:
				x = smart_tgt_x_val["v"]; y = smart_tgt_y_val["v"]
				vx = smart_vx_val["v"];   vy = smart_vy_val["v"]
				sim.handle_command(f"{MODE_SMART},{x},{y},{vx},{vy}")
				seq["active"] = False; seq["phase"] = 0

		st = sim.ui_status.latest()
		if st: apply_rcv_status(st)

	seq_timer = QtCore.QTimer(w)
	seq_timer.timeout.connect(tick_seq)
	seq_timer.start(50)

	def _apply_from_sim():
		st = sim.ui_status.latest()
		# authority is derived in sim.update() from incoming status (send_to_arduino)
		with sim.lock:
			is_live = (sim.authority == "LIVE")
			send_arduino = bool(sim.send_arduino)

		# reflect radio buttons
		rb_sim.blockSignals(True); rb_live.blockSignals(True)
		rb_live.setChecked(is_live)
		rb_sim.setChecked(not is_live)
		rb_sim.blockSignals(False); rb_live.blockSignals(False)

		# reflect checkbox
		chk_send.blockSignals(True)
		chk_send.setChecked(send_arduino)
		chk_send.blockSignals(False)

	# poll at ~10 Hz (cheap + robust)
	_panel_refresh = QtCore.QTimer(w)
	_panel_refresh.timeout.connect(_apply_from_sim)
	_panel_refresh.start(100)

	# Return widget + getters used by sim click handler
	return (w, lambda: smart_vx_val["v"], lambda: smart_vy_val["v"], lambda: show_trace_val["v"], get_reveal)
# ===============================
# Main Window (dockable panel)
# ===============================

class MainWindow(QtWidgets.QMainWindow):
	def __init__(self, sim: GantrySim):
		super().__init__()
		self.setWindowTitle("Thesis Digital Twin")

		# Build control panel first to pass getters into the sim canvas
		panel_widget, get_svx, get_svy, get_show_trace, get_reveal = run_control_panel(sim)
		fig, canvas = build_sim_canvas(sim, get_svx, get_svy, get_show_trace, get_reveal)

		# Central: sim canvas
		self.setCentralWidget(canvas)

		# Dock: control panel
		dock = QtWidgets.QDockWidget("", self)
		dock.setAllowedAreas(QtCore.Qt.LeftDockWidgetArea | QtCore.Qt.RightDockWidgetArea |
							QtCore.Qt.TopDockWidgetArea  | QtCore.Qt.BottomDockWidgetArea)
		dock.setWidget(panel_widget)
		self.addDockWidget(QtCore.Qt.RightDockWidgetArea, dock)

		# Keep refs alive
		self._keep = (fig, canvas, dock, panel_widget)

def load_scene_config():
	cfg_path = pathlib.Path(__file__).resolve().parents[1] / "Arduino" / "gantry_settings.json" 
	try:
		with open(cfg_path, "r", encoding="utf-8") as f:
			data = json.load(f)
			X_MAX = data["MAX_X"]
			Y_MAX = data["MAX_Y"]
			MARGIN = data["MARGIN"]
	except Exception:
		pass

	return [X_MAX, Y_MAX, MARGIN]

# ===============================
# Main
# ===============================

def main():
	sim = GantrySim()
	th_server = threading.Thread(target=sim.server_thread, daemon=True); th_server.start()
	th_sim    = threading.Thread(target=sim.sim_loop_thread, daemon=True); th_sim.start()

	try:
		app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
		apply_dark_theme(app)
		win = MainWindow(sim)
		win.resize(1300, 760)
		win.show()
		app.exec_()
	finally:
		sim.running = False
		th_server.join(timeout=1.0); th_sim.join(timeout=1.0)

if __name__ == "__main__":
	main()