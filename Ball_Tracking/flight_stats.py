# flight_stats.py

import os, json, math
from dataclasses import dataclass, field
from typing import List, Dict, Optional
import re
from datetime import datetime

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg

from Ball_Tracking.graphics_objects import apply_dark_theme

CAPTURES_ROOT = "captures"

TS_RE = re.compile(r"(\d{8}_\d{6})")  # matches YYYYMMDD_HHMMSS


def _extract_ts_from_name(name: str) -> Optional[str]:
	"""
	Extract a YYYYMMDD_HHMMSS substring from a folder name like:
	- 'session_20251119_140512'
	- 'session_int_20251119_140520'
	Returns the timestamp string or None.
	"""
	m = TS_RE.search(name)
	return m.group(1) if m else None


def _parse_ts_str(ts_str: str) -> Optional[float]:
	"""Convert 'YYYYMMDD_HHMMSS' → Unix timestamp (seconds)."""
	try:
		return datetime.strptime(ts_str, "%Y%m%d_%H%M%S").timestamp()
	except Exception:
		return None


def _build_intercept_index() -> list:
	"""
	Scan captures/intercept_feedback for folders like:
		session_int_YYYYMMDD_HHMMSS
	and return a list of (timestamp_sec, full_path).
	"""
	root = os.path.join(CAPTURES_ROOT, "intercept_feedback")
	items = []
	if not os.path.isdir(root):
		return items

	for d in os.listdir(root):
		path = os.path.join(root, d)
		if not os.path.isdir(path):
			continue
		ts_str = _extract_ts_from_name(d)
		if not ts_str:
			continue
		t = _parse_ts_str(ts_str)
		if t is None:
			continue
		items.append((t, path))
	return items


def _find_matching_intercept(sess_dir: str, intercept_index: list,
							max_delta_s: float = 10.0) -> Optional[str]:
	"""
	Given a session folder (captures/session_YYYYMMDD_HHMMSS) and an index
	of intercept sessions, return the intercept folder whose timestamp is
	closest, as long as |Δt| <= max_delta_s. Otherwise return None.
	"""
	sess_name = os.path.basename(sess_dir)
	ts_str = _extract_ts_from_name(sess_name)
	if not ts_str or not intercept_index:
		return None

	t_sess = _parse_ts_str(ts_str)
	if t_sess is None:
		return None

	best_path = None
	best_dt = None
	for t_int, path in intercept_index:
		dt = abs(t_int - t_sess)
		if (best_dt is None) or (dt < best_dt):
			best_dt = dt
			best_path = path

	if best_dt is None or best_dt > max_delta_s:
		# No intercept within the allowed window
		return None

	return best_path


def _load_sim_feedback_from_dir(intercept_dir: str) -> Optional[Dict]:
	"""
	Load the gantry sim's interception summary from an intercept session folder.

	Assumes there's a JSON file in that folder containing something like:
	{
		"success": true/false,
		"miss_dist_mm": ...,
		"cup_x_mm": ...,
		"cup_y_mm": ...,
		"travel_distance_mm": ...,
		"response_time_s": ...
	}

	You can adjust the filename/keys to whatever you actually write in gantry_sim.
	"""
	# First, try a couple of obvious filenames
	candidates = [
		os.path.join(intercept_dir, "intercept_feedback.json"),
		os.path.join(intercept_dir, "sim_feedback.json"),
	]

	for p in candidates:
		if os.path.isfile(p):
			try:
				with open(p, "r", encoding="utf-8") as f:
					return json.load(f)
			except Exception as e:
				print(f"Failed to load sim feedback {p}: {e}")
				return None

	# Fallback: first .json in the folder
	try:
		for name in os.listdir(intercept_dir):
			if not name.lower().endswith(".json"):
				continue
			p = os.path.join(intercept_dir, name)
			try:
				with open(p, "r", encoding="utf-8") as f:
					return json.load(f)
			except Exception as e:
				print(f"Failed to load sim feedback {p}: {e}")
				continue
	except OSError:
		pass

	return None


@dataclass
class InterceptResult:
	t_first_det: float
	t_first_intercept: float
	first_intercept_dt: float
	height_max: float
	duration_total: float
	duration_ascending: float
	duration_apex: float
	duration_descending: float
	n_detections: int
	n_dropouts: int
	t_in_frame: float
	t_pred_only: float
	arduino_latency_ms: Optional[float]
	sim_success: Optional[bool]
	sim_miss_dist_mm: Optional[float]
	sim_cup_x_mm: Optional[float]
	sim_cup_y_mm: Optional[float]
	sim_travel_mm: Optional[float]
	sim_response_s: Optional[float]

	predictor_name: Optional[str] = None
	predictor_iterations: Optional[int] = None
	predictor_error_mm: Optional[float] = None

def segment_flights(meta_list: List[Dict]) -> List[List[Dict]]:
	flights = []
	current = []
	active = False

	for m in meta_list:
		state = (m.get("det_state") or m.get("state") or "IDLE").upper()
		if state in ("ASCENDING", "PENDING", "APEX", "DESCENDING", "INTERCEPTED"):
			current.append(m)
			active = True
		else:  # IDLE / LOST etc
			if active and current:
				flights.append(current)
			current = []
			active = False

	if active and current:
		flights.append(current)
	return flights

def summarise_flight(meta_flight, meta_header=None):
	"""
	Summarise a single flight segment into an InterceptResult.

	meta_flight: list of per-frame dicts (subset of meta.json)
	meta_header: optional header dict (typically meta_all[0]) containing
				session-wide info like plane, predictor config,
				Arduino timing stats, sim feedback, etc.
	"""
	if not meta_flight:
		return None

	first_meta = meta_flight[0]
	header = meta_header or first_meta or {}

	# ---------------- Basic timing ----------------
	ts = np.array([m.get("ts", np.nan) for m in meta_flight], dtype=float)
	ts = ts[np.isfinite(ts)]
	if ts.size == 0:
		return None

	start_ts = float(ts[0])
	end_ts   = float(ts[-1])
	total_flight_time = end_ts - start_ts

	# ---------------- State durations -------------
	states = [m.get("state") for m in meta_flight]
	unique_states = sorted({s for s in states if s is not None})
	state_durations = {s: 0.0 for s in unique_states}

	# accumulate dt per frame into that frame's state
	for i in range(len(meta_flight) - 1):
		s = states[i]
		if s is None:
			continue
		dt = meta_flight[i + 1].get("ts", ts[-1]) - meta_flight[i].get("ts", ts[0])
		if dt > 0:
			state_durations[s] = state_durations.get(s, 0.0) + dt

	# ---------------- Detections vs predictions ----
	num_frames = len(meta_flight)
	num_detections = 0
	num_predictions = 0

	heights = []
	in_frame_mask = []

	for m in meta_flight:
		# A "detection" = we had a measurement (meas_xyz / meas_px)
		has_detection = bool(m.get("has_detection")) or (m.get("meas_xyz") is not None) or (m.get("meas_px") is not None)
		# A "prediction-only" = no meas_xyz but we do have a predictor output
		using_prediction = bool(m.get("using_prediction")) or (m.get("meas_xyz") is None and m.get("ekf_pred") is not None)

		if has_detection:
			num_detections += 1
		if using_prediction:
			num_predictions += 1

		# Height: compute here instead of logging in DEADSHOT
		h = m.get("height_m")
		if h is None:
			if m.get("meas_xyz") is not None:
				# RealSense camera frame: use Z as "height" proxy (distance)
				h = float(m["meas_xyz"][2])
			elif m.get("ekf_pred") is not None:
				h = float(m["ekf_pred"][2])
		if h is not None:
			heights.append(h)

		# "In frame" ≈ we have a detection
		in_frame_mask.append(bool(has_detection))

	heights = np.asarray(heights, dtype=float) if heights else np.array([], dtype=float)
	avg_height = float(heights.mean()) if heights.size else None
	max_height = float(heights.max()) if heights.size else None

	# Dropouts = contiguous spans of frames with no detection
	total_time_in_frame = 0.0
	total_time_out_of_frame = 0.0
	num_dropouts = 0

	for i in range(len(meta_flight) - 1):
		dt = meta_flight[i + 1].get("ts", ts[-1]) - meta_flight[i].get("ts", ts[0])
		if dt <= 0:
			continue
		if in_frame_mask[i]:
			total_time_in_frame += dt
		else:
			total_time_out_of_frame += dt

	# Count dropout segments (False-runs in in_frame_mask)
	was_out = False
	for inside in in_frame_mask:
		if not inside and not was_out:
			num_dropouts += 1
			was_out = True
		elif inside:
			was_out = False

	# ---------------- Intercepts & predictor stats ----
	sent_intercepts = [m for m in meta_flight if m.get("sent_intercept")]
	num_intercepts = len(sent_intercepts)

	first_intercept_ts = None
	first_detection_ts = None
	if num_intercepts > 0:
		first_intercept_ts = float(sent_intercepts[0].get("ts", np.nan))

	for m in meta_flight:
		has_detection = bool(m.get("has_detection")) or (m.get("meas_xyz") is not None) or (m.get("meas_px") is not None)
		if has_detection:
			first_detection_ts = float(m.get("ts", np.nan))
			break

	time_to_first_intercept = None
	if first_intercept_ts is not None and first_detection_ts is not None:
		time_to_first_intercept = first_intercept_ts - first_detection_ts

	# Predictors: iterations etc are optional; don't assume they're logged
	predictor_name = header.get("predictor_name") or header.get("predictor_mode")
	predictor_params = header.get("predictor_params")

	predictor_iterations = None
	if first_meta.get("predictor_iters") is not None:
		try:
			predictor_iterations = int(first_meta["predictor_iters"])
		except Exception:
			predictor_iterations = None

	# ---------------- Arduino latency from meta[0]["arduino_stats"] ----
	arduino_latency_ms = None
	lat_samples = []

	# Preferred path: aggregated stats on header
	if meta_header:
		st = meta_header.get("arduino_stats")
		if isinstance(st, list):
			for row in st:
				# row format expected: [x_ack, y_ack, ack_ms, lat_ms, send_ts, sync_ms, sync_host_ts]
				if isinstance(row, (list, tuple)) and len(row) >= 4:
					try:
						lat_samples.append(float(row[3]))
					except (TypeError, ValueError):
						pass

	# Fallback: older-style list of latencies in header or first frame
	if not lat_samples:
		header_like = meta_header or first_meta
		ack_list = header_like.get("ack_arduino_ms") or header_like.get("arduino_latency_ms")
		if ack_list:
			try:
				arr = np.asarray(ack_list, dtype=float)
				lat_samples = arr[np.isfinite(arr)].tolist()
			except Exception:
				lat_samples = []

	if lat_samples:
		arr = np.asarray(lat_samples, dtype=float)
		if arr.size:
			arduino_latency_ms = float(np.nanmedian(arr))

	# ---------------- Sim feedback (if present on header) -------------
	sim_fb = header.get("sim_feedback") or {}
	sim_success = sim_fb.get("success")
	sim_distance_mm = sim_fb.get("distance_mm")
	sim_cup_travel_mm = sim_fb.get("cup_travel_mm")

	# ---------------- Assemble result ----------------
	return InterceptResult(
		t_first_det = float(first_detection_ts) if first_detection_ts is not None else None,
		t_first_intercept = float(first_intercept_ts) if first_intercept_ts is not None else None,
		first_intercept_dt = float(time_to_first_intercept) if time_to_first_intercept is not None else None,

		height_max = float(max_height) if max_height is not None else None,
		duration_total = float(total_flight_time),

		duration_ascending = state_durations.get("ASCENDING", 0.0),
		duration_apex = state_durations.get("APEX", 0.0),
		duration_descending = state_durations.get("DESCENDING", 0.0),

		n_detections = int(num_detections),
		n_dropouts = int(num_dropouts),

		t_in_frame = float(total_time_in_frame),
		t_pred_only = float(total_time_out_of_frame),

		arduino_latency_ms = arduino_latency_ms,

		sim_success = sim_success,
		sim_miss_dist_mm = sim_fb.get("distance_mm") if sim_fb else None,
		sim_cup_x_mm = sim_fb.get("impact_pos_mm", [None, None])[0] if sim_fb else None,
		sim_cup_y_mm = sim_fb.get("impact_pos_mm", [None, None])[1] if sim_fb else None,
		sim_travel_mm = sim_fb.get("travel_distance_mm") if sim_fb else None,
		sim_response_s = sim_fb.get("response_time_s") if sim_fb else None,

		predictor_name = predictor_name,
		predictor_iterations = predictor_iterations,
		predictor_error_mm = None  # you can fill this later
	)


def load_sessions_meta(session_dirs):
	"""
	Load meta.json from each capture directory, segment into flights,
	and summarise into InterceptResult objects.
	"""
	all_results = []

	# Build a one-time index of all intercept sessions we have on disk
	intercept_index = _build_intercept_index()

	for sess_dir in session_dirs:
		meta_path = os.path.join(sess_dir, "meta.json")
		if not os.path.isfile(meta_path):
			continue

		with open(meta_path, "r", encoding="utf-8") as f:
			try:
				meta_all = json.load(f)
			except Exception as e:
				print(f"Failed to load {meta_path}: {e}")
				continue

		if not isinstance(meta_all, list) or not meta_all:
			continue

		# Header = meta[0] (session-wide info)
		meta_header = meta_all[0] if isinstance(meta_all[0], dict) else {}

		# --- NEW: attach sim_feedback from closest intercept session (≤10 s) ---
		intercept_dir = _find_matching_intercept(sess_dir, intercept_index, max_delta_s=10.0)
		if intercept_dir:
			sim_fb = _load_sim_feedback_from_dir(intercept_dir)
			if isinstance(sim_fb, dict) and sim_fb:
				# Make a shallow copy so we don't mutate the original list entry
				meta_header = dict(meta_header)
				meta_header["sim_feedback"] = sim_fb

		# Segment into flights and summarise
		flights = segment_flights(meta_all)
		for idx, meta_flight in enumerate(flights):
			res = summarise_flight(meta_flight, meta_header=meta_header)
			if res is None:
				continue

			# If you want flight IDs, keep or drop this depending on your dataclass
			# res.flight_id = f"{os.path.basename(sess_dir)}_f{idx}"

			all_results.append(res)

	return all_results



class FlightStatsWindow(QtWidgets.QWidget):
	def __init__(self, parent=None):
		super().__init__(parent)
		self.setWindowTitle("DEADSHOT – Flight Stats")
		layout = QtWidgets.QVBoxLayout(self)
		layout.setContentsMargins(8, 8, 8, 8)
		layout.setSpacing(6)

		# Top: file selector
		top = QtWidgets.QHBoxLayout()
		self.btn_load = QtWidgets.QPushButton("Load Sessions…")
		self.lbl_summary = QtWidgets.QLabel("No sessions loaded.")
		self.lbl_summary.setStyleSheet("color:#ccc;")
		top.addWidget(self.btn_load)
		top.addStretch(1)
		top.addWidget(self.lbl_summary)
		layout.addLayout(top)

		# Tabs
		self.tabs = QtWidgets.QTabWidget()
		layout.addWidget(self.tabs, 1)

		# Data
		self.results: List[InterceptResult] = []

		# Build pages
		self._build_page1()
		self._build_page2()
		self._build_page3()
		self._build_page4()

		self.btn_load.clicked.connect(self._on_load)

		apply_dark_theme(QtWidgets.QApplication.instance() or QtWidgets.QApplication.instance())
	
	def _on_load(self):
		# Multi-select directory dialog
		dlg = QtWidgets.QFileDialog(self, "Select one or more flight folders")
		dlg.setFileMode(QtWidgets.QFileDialog.Directory)
		dlg.setOption(QtWidgets.QFileDialog.DontUseNativeDialog, True)
		dlg.setOption(QtWidgets.QFileDialog.ShowDirsOnly, True)
		dlg.setDirectory(CAPTURES_ROOT)
		list_view = dlg.findChild(QtWidgets.QListView)
		if list_view:
			list_view.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)

		tree_view = dlg.findChild(QtWidgets.QTreeView)
		if tree_view:
			tree_view.setSelectionMode(QtWidgets.QAbstractItemView.MultiSelection)

		if dlg.exec_() != QtWidgets.QDialog.Accepted:
			return

		picked_paths = dlg.selectedFiles()  # list of dirs
		session_dirs = []

		for path in picked_paths:
			# Case 1: this folder itself is a flight folder (has meta.json)
			meta_path = os.path.join(path, "meta.json")
			if os.path.isfile(meta_path):
				session_dirs.append(path)
				continue

			# Case 2: treat as parent – scan immediate children for meta.json
			try:
				for name in os.listdir(path):
					child = os.path.join(path, name)
					if not os.path.isdir(child):
						continue
					if os.path.isfile(os.path.join(child, "meta.json")):
						session_dirs.append(child)
			except OSError:
				pass

		# Deduplicate and sort for stable order
		session_dirs = sorted(set(session_dirs))

		if not session_dirs:
			self.lbl_summary.setText("No flight folders with meta.json found.")
			self.results = []
			self._update_page1()
			self._update_page2()
			self._update_page3()
			self._update_page4()
			return

		# Load all selected flights
		self.results = load_sessions_meta(session_dirs)
		self.lbl_summary.setText(
			f"Loaded {len(self.results)} flights from {len(session_dirs)} folders"
		)

		self._update_page1()
		self._update_page2()
		self._update_page3()
		self._update_page4()	

	def _build_page1(self):
		page = QtWidgets.QWidget()
		grid = QtWidgets.QGridLayout(page)
		grid.setContentsMargins(0,0,0,0)
		grid.setSpacing(6)

		self.plot_first_dt = pg.PlotWidget(title="Time to First Intercept (s)")
		self.plot_height   = pg.PlotWidget(title="Max Flight Height (m)")
		self.plot_states   = pg.PlotWidget(title="State Durations (avg)")
		self.plot_latency  = pg.PlotWidget(title="Arduino Latency (ms)")

		for p in (self.plot_first_dt, self.plot_height, self.plot_states, self.plot_latency):
			p.setBackground((10, 10, 12))

		grid.addWidget(self.plot_first_dt, 0, 0)
		grid.addWidget(self.plot_height,   0, 1)
		grid.addWidget(self.plot_states,   1, 0)
		grid.addWidget(self.plot_latency,  1, 1)

		self.tabs.addTab(page, "Page 1 – Flights/Latency")

	def _update_page1(self):
		if not self.results:
			for p in (self.plot_first_dt, self.plot_height, self.plot_states, self.plot_latency):
				p.clear()
			return

		arr_dt   = np.array([r.first_intercept_dt for r in self.results if r.first_intercept_dt is not None], float)
		arr_h    = np.array([r.height_max for r in self.results if r.height_max is not None], float)
		arr_lat  = np.array([r.arduino_latency_ms for r in self.results if r.arduino_latency_ms is not None], float)

		# Hist helper
		def plot_hist(widget, data, bins=20):
			widget.clear()
			if data.size == 0:
				return
			y, x = np.histogram(data, bins=bins)
			x_centers = 0.5*(x[1:] + x[:-1])
			bar = pg.BarGraphItem(x=x_centers, height=y, width=(x[1]-x[0])*0.9,
								brush=pg.mkBrush(0, 200, 255, 160))
			widget.addItem(bar)

		plot_hist(self.plot_first_dt, arr_dt)
		plot_hist(self.plot_height, arr_h)
		plot_hist(self.plot_latency, arr_lat)

		# State durations
		asc  = np.array([r.duration_ascending for r in self.results], float)
		apex = np.array([r.duration_apex for r in self.results], float)
		desc = np.array([r.duration_descending for r in self.results], float)
		asc_m, apex_m, desc_m = asc.mean(), apex.mean(), desc.mean()

		self.plot_states.clear()
		x = np.array([0,1,2])
		labels = ["Ascending", "Apex", "Descending"]
		vals = [asc_m, apex_m, desc_m]
		bar = pg.BarGraphItem(x=x, height=vals, width=0.6,
							brushes=[pg.mkBrush(0,180,255,200),
									pg.mkBrush(255,200,0,200),
									pg.mkBrush(255,80,80,200)])
		self.plot_states.addItem(bar)
		ax = self.plot_states.getAxis('bottom')
		ax.setTicks([[ (xi, lbl) for xi, lbl in zip(x, labels) ]])

	def _build_page2(self):
		page = QtWidgets.QWidget()
		vbox = QtWidgets.QVBoxLayout(page)
		vbox.setContentsMargins(0,0,0,0)
		vbox.setSpacing(6)

		self.plot_heat = pg.PlotWidget()
		self.plot_heat.setAspectLocked(True)
		self.plot_heat.setBackground((10,10,12))

		self.lbl_perf = QtWidgets.QLabel("")
		self.lbl_perf.setStyleSheet("color:#ccc;")

		vbox.addWidget(self.plot_heat, 1)
		vbox.addWidget(self.lbl_perf)

		self.tabs.addTab(page, "Page 2 – Intercept Perf")

	def _update_page2(self):
		self.plot_heat.clear()
		if not self.results:
			self.lbl_perf.setText("No results.")
			return

		xs = []
		ys = []
		colours = []
		successes = []

		for r in self.results:
			if r.sim_cup_x_mm is None or r.sim_cup_y_mm is None or r.sim_miss_dist_mm is None:
				continue
			xs.append(r.sim_cup_x_mm)
			ys.append(r.sim_cup_y_mm)
			successes.append(bool(r.sim_success))
			# map miss_dist to colour (green good, red bad)
			d = float(r.sim_miss_dist_mm)
			t = min(1.0, d / 50.0)  # 0-50mm → 0-1
			# simple lerp: green→red
			r_c = int(255 * t)
			g_c = int(255 * (1.0 - t))
			colours.append((r_c, g_c, 80, 200))

		if not xs:
			self.lbl_perf.setText("No sim feedback in results.")
			return

		xs = np.array(xs, float)
		ys = np.array(ys, float)

		sp = pg.ScatterPlotItem(x=xs, y=ys, size=8,
								brush=[pg.mkBrush(*c) for c in colours],
								pen=None)
		self.plot_heat.addItem(sp)
		self.plot_heat.setLabel('bottom', 'Cup X (mm)')
		self.plot_heat.setLabel('left',   'Cup Y (mm)')

		successes_arr = np.array(successes, bool)
		success_rate = successes_arr.mean()*100.0 if successes_arr.size else 0.0
		avg_miss = np.mean([r.sim_miss_dist_mm for r in self.results if r.sim_miss_dist_mm is not None])
		self.lbl_perf.setText(f"Success rate: {success_rate:.1f}% – mean miss distance: {avg_miss:.1f} mm")


	def _build_page3(self):
		"""
		Page 3:
		- height of flight vs interception miss distance
		- cup travel distance vs miss distance
		- time to first intercept vs miss distance
		Each point coloured by success (green) / fail (red) with a horizontal
		'success threshold' line.
		"""
		page = QtWidgets.QWidget()
		grid = QtWidgets.QGridLayout(page)
		grid.setContentsMargins(0, 0, 0, 0)
		grid.setSpacing(6)

		self.plot_h_vs_miss = pg.PlotWidget(title="Max Height vs Miss Distance")
		self.plot_travel_vs_miss = pg.PlotWidget(title="Cup Travel vs Miss Distance")
		self.plot_tfirst_vs_miss = pg.PlotWidget(title="Time to First Intercept vs Miss Distance")

		for p in (self.plot_h_vs_miss, self.plot_travel_vs_miss, self.plot_tfirst_vs_miss):
			p.setBackground((10, 10, 12))
			p.showGrid(x=True, y=True, alpha=0.2)

		grid.addWidget(self.plot_h_vs_miss,    0, 0)
		grid.addWidget(self.plot_travel_vs_miss, 1, 0)
		grid.addWidget(self.plot_tfirst_vs_miss, 2, 0)

		self.tabs.addTab(page, "Page 3 – Height/Timing")

	def _update_page3(self):
		# Clear plots if no data
		for p in (self.plot_h_vs_miss,
				self.plot_travel_vs_miss,
				self.plot_tfirst_vs_miss):
			p.clear()

		if not self.results:
			return

		# Collect arrays
		heights = []
		travels = []
		tfirst  = []
		misses  = []
		success_flags = []

		for r in self.results:
			if r.sim_miss_dist_mm is None:
				continue
			h = r.height_max
			d = r.sim_travel_mm
			t = r.first_intercept_dt

			if h is None or d is None or t is None:
				continue

			heights.append(float(h))
			travels.append(float(d))
			tfirst.append(float(t))
			misses.append(float(r.sim_miss_dist_mm))
			success_flags.append(bool(r.sim_success))

		if not misses:
			return

		heights = np.array(heights, float)
		travels = np.array(travels, float)
		tfirst  = np.array(tfirst, float)
		misses  = np.array(misses, float)
		success_flags = np.array(success_flags, bool)

		# Colour maps
		brushes = []
		for ok in success_flags:
			if ok:
				brushes.append(pg.mkBrush(0, 220, 120, 200))   # green-ish
			else:
				brushes.append(pg.mkBrush(230, 80, 80, 200))   # red-ish

		# Threshold line (mm)
		threshold_mm = 30.0

		# Height vs miss
		sp1 = pg.ScatterPlotItem(
			x=heights,
			y=misses,
			size=8,
			brush=brushes,
			pen=None,
		)
		self.plot_h_vs_miss.addItem(sp1)
		self.plot_h_vs_miss.setLabel("bottom", "Max Height (m)")
		self.plot_h_vs_miss.setLabel("left", "Miss Distance (mm)")
		self.plot_h_vs_miss.addLine(y=threshold_mm, pen=pg.mkPen(255, 255, 0, 160))  # yellow threshold

		# Travel vs miss
		sp2 = pg.ScatterPlotItem(
			x=travels,
			y=misses,
			size=8,
			brush=brushes,
			pen=None,
		)
		self.plot_travel_vs_miss.addItem(sp2)
		self.plot_travel_vs_miss.setLabel("bottom", "Cup Travel Distance (mm)")
		self.plot_travel_vs_miss.setLabel("left", "Miss Distance (mm)")
		self.plot_travel_vs_miss.addLine(y=threshold_mm, pen=pg.mkPen(255, 255, 0, 160))

		# Time to first intercept vs miss
		sp3 = pg.ScatterPlotItem(
			x=tfirst,
			y=misses,
			size=8,
			brush=brushes,
			pen=None,
		)
		self.plot_tfirst_vs_miss.addItem(sp3)
		self.plot_tfirst_vs_miss.setLabel("bottom", "Time to First Intercept (s)")
		self.plot_tfirst_vs_miss.setLabel("left", "Miss Distance (mm)")
		self.plot_tfirst_vs_miss.addLine(y=threshold_mm, pen=pg.mkPen(255, 255, 0, 160))

	def _build_page4(self):
		"""
		Page 4 – Predictor analysis:
		- Bar chart of avg iterations / error per predictor
		- Scatter of iterations vs miss distance, coloured by success
		"""
		page = QtWidgets.QWidget()
		grid = QtWidgets.QGridLayout(page)
		grid.setContentsMargins(0, 0, 0, 0)
		grid.setSpacing(6)

		self.plot_pred_summary = pg.PlotWidget(title="Predictor Averages")
		self.plot_pred_iter_vs_miss = pg.PlotWidget(title="Iterations vs Miss Distance")

		for p in (self.plot_pred_summary, self.plot_pred_iter_vs_miss):
			p.setBackground((10, 10, 12))
			p.showGrid(x=True, y=True, alpha=0.2)

		grid.addWidget(self.plot_pred_summary,       0, 0)
		grid.addWidget(self.plot_pred_iter_vs_miss,  1, 0)

		self.tabs.addTab(page, "Page 4 – Predictor")

	def _update_page4(self):
		self.plot_pred_summary.clear()
		self.plot_pred_iter_vs_miss.clear()

		if not self.results:
			return

		# --- Collect predictor stats per interceptor ---
		names = []
		iters = []
		errs  = []
		successes = []

		for r in self.results:
			if r.predictor_name is None or r.predictor_iterations is None:
				continue
			names.append(str(r.predictor_name))
			iters.append(int(r.predictor_iterations))
			# if predictor_error_mm is not logged, fall back to sim miss distance
			err_val = r.predictor_error_mm
			if err_val is None:
				err_val = r.sim_miss_dist_mm
			errs.append(float(err_val) if err_val is not None else np.nan)
			successes.append(bool(r.sim_success))

		if not names:
			return

		names = np.array(names, dtype=object)
		iters = np.array(iters, float)
		errs  = np.array(errs, float)
		successes = np.array(successes, bool)

		# --- Predictor averages (by name) ---
		uniq = np.unique(names)
		avg_iters = []
		avg_errs  = []

		for name in uniq:
			mask = (names == name)
			avg_iters.append(float(np.nanmean(iters[mask])))
			avg_errs.append(float(np.nanmean(errs[mask])))

		x = np.arange(len(uniq))

		# Left side: iterations, right side: error (two bar series)
		self.plot_pred_summary.clear()
		# Normalise bar offsets slightly
		width = 0.35
		bar_iters = pg.BarGraphItem(
			x=x - width/2,
			height=avg_iters,
			width=width,
			brush=pg.mkBrush(0, 180, 255, 200)
		)
		bar_errs = pg.BarGraphItem(
			x=x + width/2,
			height=avg_errs,
			width=width,
			brush=pg.mkBrush(255, 150, 0, 200)
		)
		self.plot_pred_summary.addItem(bar_iters)
		self.plot_pred_summary.addItem(bar_errs)

		ax = self.plot_pred_summary.getAxis('bottom')
		ax.setTicks([[(xi, uniq[xi]) for xi in x]])
		self.plot_pred_summary.setLabel("left", "Value")
		self.plot_pred_summary.addLegend(offset=(10, 10))
		# Fake legend by adding invisible curves
		it_curve = pg.PlotDataItem(pen=pg.mkPen(0,0,0,0), name="Avg iterations")
		er_curve = pg.PlotDataItem(pen=pg.mkPen(0,0,0,0), name="Avg error (mm)")
		self.plot_pred_summary.addItem(it_curve)
		self.plot_pred_summary.addItem(er_curve)

		# --- Iterations vs miss distance (per flight) ---
		valid_mask = np.isfinite(iters) & np.isfinite(errs)
		if not valid_mask.any():
			return

		iters_v = iters[valid_mask]
		errs_v  = errs[valid_mask]
		succ_v  = successes[valid_mask]

		brushes = []
		for ok in succ_v:
			if ok:
				brushes.append(pg.mkBrush(0, 220, 120, 200))   # green success
			else:
				brushes.append(pg.mkBrush(230, 80, 80, 200))   # red failure

		sp = pg.ScatterPlotItem(
			x=iters_v,
			y=errs_v,
			size=8,
			brush=brushes,
			pen=None,
		)
		self.plot_pred_iter_vs_miss.addItem(sp)
		self.plot_pred_iter_vs_miss.setLabel("bottom", "Iterations to Convergence")
		self.plot_pred_iter_vs_miss.setLabel("left", "Predictor Error / Miss Distance (mm)")
		self.plot_pred_iter_vs_miss.addLine(y=30.0, pen=pg.mkPen(255, 255, 0, 160))  # same 30mm threshold



def main():
	import sys
	app = QtWidgets.QApplication(sys.argv)
	apply_dark_theme(app)
	win = FlightStatsWindow()
	win.resize(1400, 900)
	win.show()
	sys.exit(app.exec_())

if __name__ == "__main__":
	main()
