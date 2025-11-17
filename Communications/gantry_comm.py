# gantry_comm.py
from serial import SerialTimeoutException, SerialException
import time, threading, queue, serial

class Gantry:
    def __init__(self, port: str, baud: int = 115200,
                 timeout: float = 0.02, write_timeout: float = 0.01):
        # Non-blocking-ish open: short read+write timeouts
        self.ser = serial.Serial(
            port, baud,
            timeout=timeout,
            write_timeout=write_timeout,
            rtscts=False, dsrdtr=False
        )
        try:
            # Many boards reset when DTR is True; keep it low
            try: self.ser.setDTR(False)
            except Exception: pass
            self.ser.reset_input_buffer(); self.ser.reset_output_buffer()
        except Exception:
            pass

        # TX lanes: hi-priority coalesced pose, low-priority FIFO
        self._coalesced: dict[str, str] = {}              # e.g. {"pose": "U,..."}
        self._tx_lo = queue.Queue(maxsize=256)
        self._tx_run = True
        self._tx_thread = threading.Thread(target=self._tx_loop, daemon=True)
        self._tx_thread.start()

        self._last_sent = ""
        self._tx_lock = threading.Lock()
        self._hb_period = 0.5
        self._last_hb = 0.0

    # ----- lifecycle -------
    def close(self):
        """Stop TX thread and close serial port"""
        self._tx_run = False
        try:
            self._tx_thread.join(timeout=0.5)
        except Exception:
            pass
        try:
            self.ser.close()
        except Exception:
            pass
        print("[Gantry] Connection closed")

    # ---- public API ----
    def target(self, x, y):
        msg = f"T,{x:.3f},{y:.3f}"
        if not self._try_write_now(msg):               # fast-path
            self._enqueue(msg, priority="hi", tag="pose", dedupe=False)

    def smart(self, x, y, vx=0.0, vy=0.0):
        msg = f"U,{x:.3f},{y:.3f},{vx:.3f},{vy:.3f}"
        if not self._try_write_now(msg):
            self._enqueue(msg, priority="hi", tag="pose", dedupe=False)

    def set_param(self, k, v): self._enqueue(f"P,{k},{v}", priority="lo")
    def idle(self):            self._enqueue("I", priority="lo")
    def stop(self):            self._enqueue("X", priority="lo")
    def rehome(self):          self._enqueue("H", priority="lo")

    def query(self):
        # Send 'Q' at most 2 Hz and read one line quickly; always non-blocking-ish.
        now = time.monotonic()
        if (now - self._last_hb) >= self._hb_period:
            self._enqueue("Q", priority="lo", dedupe=False)
            self._last_hb = now
        try:
            line = self.ser.readline().decode("ascii", "ignore").strip()
            if line.startswith("POS,"):
                _, sx, sy, sm = line.split(",", 3)
                return float(sx), float(sy), sm
        except Exception:
            pass
        return None

    # ---- internals ----
    def _try_write_now(self, s: str) -> bool:
        try:
            if not s.endswith("\n"): s += "\n"
            with self._tx_lock:
                self.ser.write(s.encode("ascii", "replace"))  # honors write_timeout
            return True
        except SerialTimeoutException:
            # Buffer briefly full; do NOT reconnect; let TX loop pick it up next tick
            return False
        except SerialException:
            # Real port fault; let TX thread handle reopen
            return False
        except Exception:
            return False

    def _enqueue(self, s: str, priority="lo", tag: str | None = None, dedupe=True):
        if dedupe and s == self._last_sent:
            return
        if priority == "hi":
            self._coalesced[tag or "hi"] = s  # keep only latest for that tag
        else:
            try:
                self._tx_lo.put_nowait(s)
            except queue.Full:
                # Drop oldest to keep control path alive
                try: _ = self._tx_lo.get_nowait()
                except Exception: pass
                try: self._tx_lo.put_nowait(s)
                except Exception: pass
        self._last_sent = s

    def _safe_write(self, line: str):
        if not line.endswith("\n"): line += "\n"
        # Never raise to caller; swallow everything
        try:
            with self._tx_lock:
                self.ser.write(line.encode("ascii", "replace"))
        except SerialTimeoutException:
            # Soft drop: keep running
            pass
        except SerialException:
            # Try gentle reopen without toggling DTR
            try:
                try: self.ser.close()
                except Exception: pass
                time.sleep(0.1)
                self.ser.open()
                try: self.ser.setDTR(False)
                except Exception: pass
                try:
                    self.ser.reset_input_buffer(); self.ser.reset_output_buffer()
                except Exception: pass
            except Exception:
                # If reopen fails, keep loop alive; next writes will retry
                pass
        except Exception:
            pass

    def _tx_loop(self):
        while self._tx_run:
            # 1) Always try to send latest HI (pose) if present
            hi = None
            if self._coalesced:
                # pop any one item; “latest only” per tag semantics still hold
                tag, hi = self._coalesced.popitem()
            if hi is not None:
                self._safe_write(hi)
                continue

            # 2) Otherwise send one LO if available
            try:
                lo = self._tx_lo.get(timeout=0.01)  # OPTIMIZED: 10ms for better responsiveness
            except queue.Empty:
                continue
            self._safe_write(lo)


    def play_schedule(self, schedule, lead_time_s: float = 0.0):
        """
        Stream a time-stamped waypoint schedule: list of (t_monotonic, x_mm, y_mm).
        Uses enqueue (non-blocking); won’t stall UI even if device is busy.
        """
        t0 = time.monotonic() + max(0.0, lead_time_s)
        for (t_when, x, y) in schedule:
            # Sleep cooperatively; avoid tight busy loop
            while True:
                dt = (t0 + t_when) - time.monotonic()
                if dt <= 0.0:
                    break
                time.sleep(0.002 if dt > 0.01 else 0.0005)
            self.target(x, y)
    
    def poll_print(self, max_lines: int = 20):
        """Drain and print any pending serial lines from the Arduino (non-blocking)."""
        if not self.ser or not self.ser.is_open:
            return []
        
        lines = []
        for _ in range(max_lines):
            try:
                # Only read if data is waiting (truly non-blocking)
                if self.ser.in_waiting == 0:
                    break
                raw = self.ser.readline()
            except Exception:
                break
            
            if not raw:
                break
            
            try:
                line = raw.decode("ascii", "ignore").strip()
                if line:
                    lines.append(line)
            except Exception:
                pass
        return lines