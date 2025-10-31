# ekf_drag.py
# Extended Kalman Filter (EKF) for 3D projectile with quadratic drag.
# State x = [px, py, pz, vx, vy, vz]^T  (metres, metres/second)
# Dynamics (continuous):
#   ṗ = v
#   v̇ = g - beta * ||v|| * v
# Discrete-time propagation uses RK4 for the mean, and a first-order EKF covariance update:
#   x_{k+1} ≈ x_k + dt * f(x_k)
#   F_k ≈ I + dt * ∂f/∂x |_{x̂_k}
#
# Measurement model: position only, z = H x + noise, with H = [I3  03x3]
#
# Usage in your loop:
#   from ekf_drag import EKF3DDrag
#   ekf = EKF3DDrag(dt=1/90, g=(0,9.81,0), beta_drag=0.02)
#   ekf.initialize(p_xyz=first_point, v_xyz=None)
#   ekf.predict()
#   ekf.update_xyz(measured_point, gate_alpha=0.99)   # optional gating

from __future__ import annotations
import time
import numpy as np
from collections import deque

_EPS = 1e-9

def _accel_with_drag(v: np.ndarray, g: np.ndarray, beta: float) -> np.ndarray:
    """Compute acceleration g - beta*||v||*v"""
    speed = np.linalg.norm(v)
    if speed > _EPS:
        return g - beta * speed * v
    else:
        return g.copy()

def _jacobian_dvdt_dv(v: np.ndarray, beta: float) -> np.ndarray:
    """
    Jacobian ∂(v̇)/∂v for a = g - beta * ||v|| * v
      ∂a/∂v = -beta * ( ||v|| I + (v v^T) / ||v|| )
    Handle ||v|| ~ 0 with a small epsilon.
    """
    speed = np.linalg.norm(v)
    if speed < _EPS:
        # Near zero speed, approximate with -beta * ||v|| I ≈ 0
        return np.zeros((3, 3))
    I = np.eye(3)
    vvT = np.outer(v, v)
    return -beta * (speed * I + vvT / speed)

def _f(x: np.ndarray, g: np.ndarray, beta: float) -> np.ndarray:
    """Continuous-time dynamics f(x) = [v; g - beta*||v||*v]"""
    v = x[3:]
    a = _accel_with_drag(v, g, beta)
    return np.hstack((v, a))

def _rk4_step(x: np.ndarray, dt: float, g: np.ndarray, beta: float) -> np.ndarray:
    """RK4 step for the nonlinear mean propagation."""
    k1 = _f(x, g, beta)
    k2 = _f(x + 0.5*dt*k1, g, beta)
    k3 = _f(x + 0.5*dt*k2, g, beta)
    k4 = _f(x + dt*k3, g, beta)
    return x + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)

class EKF3DDrag:
    """
    EKF for ballistic motion with quadratic drag.

    Parameters
    ----------
    dt : float
        Sampling period (s), e.g., 1/90 for D435 depth @ 90 FPS.
    g : array-like(3,)
        Gravity in the SAME frame as your measurements (e.g., RealSense camera frame).
        Example: (0, 9.81, 0) for x:right, y:down, z:forward.
    beta_drag : float
        Quadratic drag coefficient (1/m). Start ~0.01–0.05 and tune.
    Q_pos, Q_vel : float
        Process noise variances for position and velocity (diagonal Q).
    R_xyz : tuple of 3 floats
        Measurement noise variances (m^2) for x,y,z.
    init_pos_var, init_vel_var : float
        Initial covariance diagonals for pos/vel.

    Notes
    -----
    - Uses RK4 for the state mean to reduce discretization error.
    - Uses first-order linearization for covariance: F ≈ I + dt * df/dx.
    - Measurement model: z = H x + noise, H = [I3  03x3].
    - Optional Mahalanobis gating in update_xyz().
    """
    def __init__(
        self,
        dt: float = 1/90.0,
        g: np.ndarray | list = (0.0, 9.81, 0.0),
        beta_drag: float = 0.02,
        Q_pos: float = 1e-5,
        Q_vel: float = 1e-3,
        R_xyz: tuple[float, float, float] = (5e-4, 5e-4, 1e-3),
        init_pos_var: float = 1e-2,
        init_vel_var: float = 1e-1,
    ):
        self.n = 6
        self.dt = float(dt)
        self.g = np.asarray(g, dtype=float).reshape(3)
        self.beta_drag = float(beta_drag)

        # State and covariance
        self.x = np.zeros(self.n, dtype=float)
        self.P = np.diag([init_pos_var]*3 + [init_vel_var]*3).astype(float)

        # Process/measurement noise
        self.Q = np.diag([Q_pos]*3 + [Q_vel]*3).astype(float)
        self.R = np.diag(R_xyz).astype(float)

        # Measurement matrix H (position only)
        self.H = np.zeros((3, self.n), dtype=float)
        self.H[0,0] = self.H[1,1] = self.H[2,2] = 1.0

        # Identity
        self.I = np.eye(self.n, dtype=float)

    # -------- API --------

    def initialize(self, p_xyz: np.ndarray, v_xyz: np.ndarray | None = None):
        p = np.asarray(p_xyz, dtype=float).reshape(3)
        v = np.zeros(3, dtype=float) if v_xyz is None else np.asarray(v_xyz, dtype=float).reshape(3)
        self.x[:3] = p
        self.x[3:] = v

    def set_noise(self, Q_pos: float | None = None, Q_vel: float | None = None,
                  R_xyz: tuple[float, float, float] | None = None):
        if Q_pos is not None:
            for i in range(3): self.Q[i, i] = Q_pos
        if Q_vel is not None:
            for i in range(3,6): self.Q[i, i] = Q_vel
        if R_xyz is not None:
            self.R = np.diag(R_xyz).astype(float)

    def predict(self) -> tuple[np.ndarray, np.ndarray]:
        """
        EKF time update.
        - Mean: RK4(x, dt) under drag dynamics.
        - Covariance: P <- F P F^T + Qd  (with F ≈ I + dt*df/dx)
          Here Qd is taken as continuous Q applied discretely (diagonal, tunable).
        """
        dt = self.dt
        # Mean propagation
        x_prev = self.x.copy()
        self.x = _rk4_step(self.x, dt, self.g, self.beta_drag)

        # Jacobian df/dx evaluated at x_prev (or midpoint; x_prev is standard)
        # f(x) = [ v ; g - beta*||v||*v ], df/dx = [[0 I],[0 J]]
        F = np.eye(self.n)
        # upper-right block: ∂ṗ/∂v = I
        F[0:3, 3:6] = dt * np.eye(3)
        # lower-right block: ∂v̇/∂v = J(v)
        v_prev = x_prev[3:]
        J = _jacobian_dvdt_dv(v_prev, self.beta_drag)      # 3x3
        F[3:6, 3:6] += dt * J

        # Covariance propagation
        self.P = F @ self.P @ F.T + self.Q
        return self.x.copy(), self.P.copy()

    def update_xyz(self, z_xyz: np.ndarray, gate_alpha: float | None = None):
        """
        EKF measurement update with 3D position (metres). Optional Mahalanobis gating.

        Returns
        -------
        x, P, d2, thresh : ndarray, ndarray, float|None, float|None
            Filter state/cov after (possible) update, plus gating stats if gating applied.
        """
        z = np.asarray(z_xyz, dtype=float).reshape(3)
        H = self.H
        R = self.R

        # Innovation
        z_pred = H @ self.x
        y = z - z_pred

        # Innovation covariance
        S = H @ self.P @ H.T + R

        # Optional Mahalanobis gate
        d2 = thresh = None
        if gate_alpha is not None:
            try:
                d2 = float(y.reshape(1,3) @ np.linalg.solve(S, y.reshape(3,1)))
            except np.linalg.LinAlgError:
                d2 = float("inf")
            # Chi-square thresholds for df=3
            if gate_alpha >= 0.997:       thresh = 14.160  # ~99.7%
            elif gate_alpha >= 0.99:      thresh = 11.345  # ~99%
            else:                          thresh = 7.815   # ~95%
            if d2 > thresh:
                # Reject update; keep prediction
                return self.x.copy(), self.P.copy(), d2, thresh

        # Kalman gain
        try:
            K = self.P @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            K = self.P @ H.T @ np.linalg.inv(S + 1e-9*np.eye(3))

        # State & covariance update
        self.x = self.x + K @ y
        self.P = (self.I - K @ H) @ self.P
        return self.x.copy(), self.P.copy(), d2, thresh

    # -------- Utilities --------

    def simulate_trajectory( self, T, step = None, stop_on_plane = None, return_on_cross =True):
        if step is None:
            step = self.dt
        steps = max(1, int(np.ceil(T / step)))

        out = []
        xi = self.x.copy()
        p = xi[:3].copy()

        n = d = None
        if stop_on_plane is not None:
            n, d = stop_on_plane
            n = np.asarray(n, float).reshape(3)
            def phi(pp): return float(n @ pp + d)

        out.append(p)
        if stop_on_plane is not None and phi(p) < 0.0:
            return np.asarray(out)

        for _ in range(steps):
            xi = _rk4_step(xi, step, self.g, self.beta_drag)
            p = xi[:3].copy()
            if stop_on_plane is not None and phi(p) < 0.0:
                if not return_on_cross:
                    # drop the below-plane sample and stop
                    break
                # keep this first below-plane point then stop
                out.append(p)
                break
            out.append(p)

        return np.asarray(out)

    def predict_intercept_with_plane(
        self, n: np.ndarray, d: float, t_max: float = 2.0, step: float | None = None
    ):
        """
        Find first intercept of mean trajectory with plane n·p + d = 0 within t_max.
        Returns (t_hit, p_hit) or (None, None).
        """
        if step is None:
            step = self.dt
        n = np.asarray(n, dtype=float).reshape(3)

        def phi(p):
            return float(n @ p + d)

        t = 0.0
        xi = self.x.copy()
        p_prev = xi[:3].copy()
        phi_prev = phi(p_prev)

        while t < t_max:
            x_next = _rk4_step(xi, step, self.g, self.beta_drag)
            t_next = t + step
            p_next = x_next[:3]
            phi_next = phi(p_next)

            if abs(phi_prev) < _EPS:
                return t, p_prev
            if phi_prev * phi_next < 0.0:
                # Bisection refine between t and t_next
                a_t, a_x = t, xi.copy()
                b_t, b_x = t_next, x_next.copy()
                for _ in range(24):
                    m_t = 0.5 * (a_t + b_t)
                    m_x = _rk4_step(a_x, (m_t - a_t), self.g, self.beta_drag)
                    m_p = m_x[:3]
                    if phi_prev * phi(m_p) <= 0.0:
                        b_t, b_x = m_t, m_x
                    else:
                        a_t, a_x = m_t, m_x
                t_hit = 0.5 * (a_t + b_t)
                p_hit = _rk4_step(self.x.copy(), t_hit, self.g, self.beta_drag)[:3]
                return t_hit, p_hit

            # advance
            t, xi = t_next, x_next
            p_prev, phi_prev = p_next, phi_next

        return None, None
    

from collections import deque
import time
import numpy as np

class BallisticLSQ:
    """
    Deterministic least-squares ballistic predictor with an EKF-like interface.
    Exposes: initialize, predict, update_xyz, simulate_trajectory, predict_intercept_with_plane.
    Not a Kalman filter.
    """
    def __init__(self, g=(0.0, 9.81, 0.0), dt=1/90.0, R_xyz=(5e-4, 5e-4, 1e-3), max_points=64, init_pos_var=1e-2, init_vel_var=1e-1):
        self.g = np.asarray(g, float).reshape(3)
        self.dt = float(dt)
        self.R = np.diag(R_xyz).astype(float)
        self.obs = deque(maxlen=int(max_points))  # stores (t_rel, p_xyz)
        self._t0 = None
        # EKF-like state/cov placeholders
        self.x = np.zeros(6, float)  # [p(3), v(3)]
        self.P = np.diag([init_pos_var]*3 + [init_vel_var]*3).astype(float)

    # ---------------- utilities ----------------
    def set_noise(self, R_xyz=None):
        if R_xyz is not None:
            self.R = np.diag(R_xyz).astype(float)

    def clear(self):
        self.obs.clear()
        self._t0 = None

    def add(self, t_abs, p_xyz, t0=None):
        if self._t0 is None:
            self._t0 = float(t_abs) if t0 is None else float(t0)
        t_rel = float(t_abs) - self._t0
        self.obs.append((t_rel, np.asarray(p_xyz, float).reshape(3)))

    # ---------------- fitting / state ----------------
    def _fit_axis(self, t, y, g_axis):
        # y = p - 0.5 g t^2 = p0 + v0 t
        A = np.column_stack([np.ones_like(t), t])
        b = y - 0.5 * g_axis * t**2
        theta, *_ = np.linalg.lstsq(A, b, rcond=None)
        return float(theta[0]), float(theta[1])

    def fit(self):
        if len(self.obs) < 2:
            return None
        t = np.array([ti for (ti, _) in self.obs], float)
        P = np.stack([pi for (_, pi) in self.obs], axis=0)  # Nx3
        p0 = np.zeros(3); v0 = np.zeros(3)
        for k in range(3):
            p0[k], v0[k] = self._fit_axis(t, P[:, k], self.g[k])
        return p0, v0

    def _state_at(self, t_abs):
        if self._t0 is None or len(self.obs) == 0:
            return self.x.copy()
        t_rel = float(t_abs) - self._t0
        if len(self.obs) == 1:
            p = self.obs[-1][1].copy()
            v = np.zeros(3)
        else:
            fv = self.fit()
            if fv is None:
                p = self.obs[-1][1].copy()
                v = np.zeros(3)
            else:
                p0, v0 = fv
                p = p0 + v0 * t_rel + 0.5 * self.g * t_rel**2
                v = v0 + self.g * t_rel
        x = np.zeros(6)
        x[:3] = p; x[3:] = v
        return x

    # ---------------- EKF-like API ----------------
    def initialize(self, p_xyz, v_xyz=None, t_abs=None):
        if t_abs is None:
            t_abs = time.time()
        self.clear()
        self.add(t_abs, p_xyz)
        if v_xyz is not None:
            v = np.asarray(v_xyz, float).reshape(3)
            self.add(t_abs + self.dt, np.asarray(p_xyz, float).reshape(3) + v * self.dt)
        self.x = self._state_at(t_abs)

    def predict(self):
        now = time.time() if self._t0 is None else (self._t0 + (self.obs[-1][0] if self.obs else 0.0))
        self.x = self._state_at(now)
        return self.x.copy(), self.P.copy()

    def update_xyz(self, z_xyz, gate_alpha=None, t_abs=None):
        if t_abs is None:
            t_abs = time.time()
        z = np.asarray(z_xyz, float).reshape(3)
        x_pred = self._state_at(t_abs)
        y = z - x_pred[:3]
        try:
            d2 = float(y.reshape(1,3) @ np.linalg.inv(self.R) @ y.reshape(3,1))
        except np.linalg.LinAlgError:
            d2 = float(y @ (np.linalg.pinv(self.R) @ y))
        thresh = None
        if gate_alpha is not None:
            if gate_alpha >= 0.997:  thresh = 14.160
            elif gate_alpha >= 0.99: thresh = 11.345
            else:                    thresh = 7.815
            if d2 > thresh:
                return self.x.copy(), self.P.copy(), d2, thresh
        self.add(t_abs, z)
        self.x = self._state_at(t_abs)
        return self.x.copy(), self.P.copy(), d2, thresh

    def simulate_trajectory(self, T, step=None, stop_on_plane=None, return_on_cross=True, t_start_abs=None):
        if step is None:
            step = self.dt
        if self._t0 is None or len(self.obs) == 0:
            return np.zeros((1,3))
        if t_start_abs is None:
            t_start_abs = self._t0 + self.obs[-1][0]

        fv = self.fit()
        if fv is None:
            return np.asarray([self.obs[-1][1].copy()])
        p0, v0 = fv

        n = d = None
        if stop_on_plane is not None:
            n, d = stop_on_plane
            n = np.asarray(n, float).reshape(3)
            def phi(pp): return float(n @ pp + d)

        out = []
        t_rel0 = float(t_start_abs) - self._t0
        p = p0 + v0 * t_rel0 + 0.5 * self.g * t_rel0**2
        out.append(p.copy())
        if stop_on_plane is not None and phi(p) < 0.0:
            return np.asarray(out)

        steps = max(1, int(np.ceil(T / step)))
        for k in range(1, steps + 1):
            t_rel = t_rel0 + k*step
            p = p0 + v0 * t_rel + 0.5 * self.g * t_rel**2
            if stop_on_plane is not None and phi(p) < 0.0:
                if not return_on_cross:
                    break
                out.append(p.copy())
                break
            out.append(p.copy())

        return np.asarray(out)

    def predict_intercept_with_plane(self, n, d, t_max=2.0, step=None):
        if step is None:
            step = self.dt
        if self._t0 is None or len(self.obs) == 0:
            return None, None

        fv = self.fit()
        if fv is None:
            return None, None
        p0, v0 = fv

        n = np.asarray(n, float).reshape(3)
        def pos_at(dt): return p0 + v0*dt + 0.5*self.g*dt*dt
        def phi(pp): return float(n @ pp + d)

        t = 0.0
        p_prev = pos_at(0.0)
        phi_prev = phi(p_prev)

        while t < t_max:
            t_next = t + step
            p_next = pos_at(t_next)
            phi_next = phi(p_next)
            if abs(phi_prev) < 1e-9:
                return t, p_prev
            if phi_prev * phi_next < 0.0:
                a_t, a_p = t, p_prev
                b_t, b_p = t_next, p_next
                for _ in range(24):
                    m_t = 0.5*(a_t + b_t)
                    m_p = pos_at(m_t)
                    if phi_prev * phi(m_p) <= 0.0:
                        b_t, b_p = m_t, m_p
                    else:
                        a_t, a_p = m_t, m_p
                m_t = 0.5*(a_t + b_t)
                return m_t, pos_at(m_t)
            t, p_prev, phi_prev = t_next, p_next, phi_next

        return None, None
