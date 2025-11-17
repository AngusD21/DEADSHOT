# ekf.py
# Ball trajectory predictors with unified interface
# All predictors support:
#   - Variable timesteps (dt not assumed constant)
#   - Initialisation from multiple (t, xyz) observations
#   - Common API: initialise, predict, update_xyz, simulate_trajectory, predict_intercept_with_plane

from __future__ import annotations
import time
import numpy as np
from collections import deque

_EPS = 1e-9

# ===================== Helper Functions =====================

def _accel_with_drag(v: np.ndarray, g: np.ndarray, beta: float) -> np.ndarray:
    """Compute acceleration g - beta*||v||*v (quadratic drag)"""
    speed = np.linalg.norm(v)
    if speed > _EPS:
        return g - beta * speed * v
    else:
        return g.copy()

def _accel_linear_drag(v: np.ndarray, g: np.ndarray, gamma: float) -> np.ndarray:
    """Compute acceleration g - gamma*v (linear drag)"""
    return g - gamma * v

def _jacobian_dvdt_dv_quadratic(v: np.ndarray, beta: float) -> np.ndarray:
    """Jacobian ∂(v̇)/∂v for quadratic drag"""
    speed = np.linalg.norm(v)
    if speed < _EPS:
        return np.zeros((3, 3))
    I = np.eye(3)
    vvT = np.outer(v, v)
    return -beta * (speed * I + vvT / speed)

def _f_quadratic(x: np.ndarray, g: np.ndarray, beta: float) -> np.ndarray:
    """Dynamics with quadratic drag: f(x) = [v; g - beta*||v||*v]"""
    v = x[3:]
    a = _accel_with_drag(v, g, beta)
    return np.hstack((v, a))

def _f_linear(x: np.ndarray, g: np.ndarray, gamma: float) -> np.ndarray:
    """Dynamics with linear drag: f(x) = [v; g - gamma*v]"""
    v = x[3:]
    a = _accel_linear_drag(v, g, gamma)
    return np.hstack((v, a))

def _rk4_step(x: np.ndarray, dt: float, g: np.ndarray, drag_coef: float, drag_type='quadratic') -> np.ndarray:
    """RK4 step for nonlinear mean propagation"""
    f = _f_quadratic if drag_type == 'quadratic' else _f_linear
    k1 = f(x, g, drag_coef)
    k2 = f(x + 0.5*dt*k1, g, drag_coef)
    k3 = f(x + 0.5*dt*k2, g, drag_coef)
    k4 = f(x + dt*k3, g, drag_coef)
    return x + (dt/6.0)*(k1 + 2*k2 + 2*k3 + k4)


# ==================== Standard Kalman Filter (Linear Drag or No Drag) ====================

class KalmanFilter3D:
    """
    Standard Kalman Filter for ballistic motion with LINEAR drag or no drag.
    
    State: x = [px, py, pz, vx, vy, vz]
    Dynamics: 
        ṗ = v
        v̇ = g - gamma*v  (or g if gamma=0)
    
    Parameters
    ----------
    g : array-like(3,)
        Gravity vector in camera frame
    gamma : float
        Linear drag coefficient. Set to 0 for no drag.
    Q_pos, Q_vel : float
        Process noise variances
    R_xyz : tuple of 3 floats
        Measurement noise variances
    """
    def __init__(
        self,
        g: np.ndarray | list = (0.0, 9.81, 0.0),
        gamma: float = 0.0,
        Q_pos: float = 1e-4,
        Q_vel: float = 1e-2,
        R_xyz: tuple[float, float, float] = (5e-4, 5e-4, 1e-3),
        init_pos_var: float = 1e-2,
        init_vel_var: float = 1e-1,
    ):
        self.n = 6
        self.g = np.asarray(g, dtype=float).reshape(3)
        self.gamma = float(gamma)
        
        self.x = np.zeros(self.n, dtype=float)
        self.P = np.diag([init_pos_var]*3 + [init_vel_var]*3).astype(float)
        
        self.Q_pos = float(Q_pos)
        self.Q_vel = float(Q_vel)
        self.R = np.diag(R_xyz).astype(float)
        
        self.H = np.zeros((3, self.n), dtype=float)
        self.H[0,0] = self.H[1,1] = self.H[2,2] = 1.0
        
        self.I = np.eye(self.n, dtype=float)
        self._last_t = None

    def initialise(self, observations: list[tuple[float, np.ndarray]]):
        """Initialise from list of (time, position) observations"""
        if len(observations) == 0:
            return
        
        obs = sorted(observations, key=lambda x: x[0])
        
        if len(obs) == 1:
            t0, p0 = obs[0]
            self.x[:3] = np.asarray(p0, float).reshape(3)
            self.x[3:] = 0.0
            self._last_t = t0
        else:
            t_arr = np.array([t for t, _ in obs], float)
            p_arr = np.array([p for _, p in obs], float)
            
            self.x[:3] = p_arr[-1]
            
            dt = t_arr[-1] - t_arr[-2]
            if dt > 1e-6:
                v_est = (p_arr[-1] - p_arr[-2]) / dt
                self.x[3:] = v_est
            else:
                self.x[3:] = 0.0
            
            self._last_t = t_arr[-1]

    def predict(self, dt: float = None, t_abs: float = None) -> tuple[np.ndarray, np.ndarray]:
        """Predict step with variable timestep"""
        if dt is None:
            if t_abs is not None and self._last_t is not None:
                dt = t_abs - self._last_t
                self._last_t = t_abs
            else:
                raise ValueError("Must provide either dt or t_abs")
        else:
            dt = float(dt)
            if t_abs is not None:
                self._last_t = t_abs
            elif self._last_t is not None:
                self._last_t += dt
        
        F = np.eye(6)
        F[0:3, 3:6] = dt * np.eye(3)
        F[3:6, 3:6] = (1 - self.gamma * dt) * np.eye(3)
        
        self.x[:3] = self.x[:3] + self.x[3:] * dt
        self.x[3:] = self.x[3:] + (self.g - self.gamma * self.x[3:]) * dt
        
        Q = np.diag([self.Q_pos * dt]*3 + [self.Q_vel * dt]*3)
        self.P = F @ self.P @ F.T + Q
        
        return self.x.copy(), self.P.copy()

    def update_xyz(self, z_xyz: np.ndarray, gate_alpha: float | None = None, t_abs: float = None):
        """Measurement update with 3D position"""
        if t_abs is not None:
            self._last_t = t_abs
        
        z = np.asarray(z_xyz, dtype=float).reshape(3)
        H = self.H
        R = self.R
        
        z_pred = H @ self.x
        y = z - z_pred
        S = H @ self.P @ H.T + R
        
        d2 = thresh = None
        if gate_alpha is not None:
            try:
                d2 = float(y.reshape(1,3) @ np.linalg.solve(S, y.reshape(3,1)))
            except np.linalg.LinAlgError:
                d2 = float("inf")
            
            if gate_alpha >= 0.997:       thresh = 14.160
            elif gate_alpha >= 0.99:      thresh = 11.345
            else:                          thresh = 7.815
            
            if d2 > thresh:
                return self.x.copy(), self.P.copy(), d2, thresh
        
        try:
            K = self.P @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            K = self.P @ H.T @ np.linalg.inv(S + 1e-9*np.eye(3))
        
        self.x = self.x + K @ y
        self.P = (self.I - K @ H) @ self.P
        
        return self.x.copy(), self.P.copy(), d2, thresh

    def simulate_trajectory(self, T: float, step: float = 0.05, stop_on_plane=None, return_on_cross=True):
        """Simulate trajectory forward in time"""
        n = d = None
        if stop_on_plane is not None:
            n, d = stop_on_plane
            n = np.asarray(n, float).reshape(3)
            def phi(pp): return float(n @ pp + d)
        
        out = []
        xi = self.x.copy()
        p = xi[:3].copy()
        out.append(p)
        
        if stop_on_plane is not None and phi(p) < 0.0:
            return np.asarray(out)
        
        steps = max(1, int(np.ceil(T / step)))
        for _ in range(steps):
            v = xi[3:]
            xi[:3] = xi[:3] + v * step
            xi[3:] = xi[3:] + (self.g - self.gamma * v) * step
            p = xi[:3].copy()
            
            if stop_on_plane is not None and phi(p) < 0.0:
                if not return_on_cross:
                    break
                out.append(p)
                break
            out.append(p)
        
        return np.asarray(out)

    def predict_intercept_with_plane(self, n: np.ndarray, d: float, t_max: float = 2.0, step: float = 0.01):
        """Find intercept with plane"""
        n = np.asarray(n, dtype=float).reshape(3)
        def phi(p): return float(n @ p + d)
        
        t = 0.0
        xi = self.x.copy()
        p_prev = xi[:3].copy()
        phi_prev = phi(p_prev)
        
        while t < t_max:
            v = xi[3:]
            xi[:3] = xi[:3] + v * step
            xi[3:] = xi[3:] + (self.g - self.gamma * v) * step
            
            t += step
            p_next = xi[:3]
            phi_next = phi(p_next)
            
            if abs(phi_prev) < _EPS:
                return t - step, p_prev
            
            if phi_prev * phi_next < 0.0:
                a_t, a_p = t - step, p_prev
                b_t, b_p = t, p_next
                
                for _ in range(24):
                    m_t = 0.5 * (a_t + b_t)
                    dt_mid = m_t - (t - step)
                    xi_temp = self.x.copy()
                    
                    n_steps = max(1, int(dt_mid / step))
                    for _ in range(n_steps):
                        v_temp = xi_temp[3:]
                        xi_temp[:3] += v_temp * (dt_mid / n_steps)
                        xi_temp[3:] += (self.g - self.gamma * v_temp) * (dt_mid / n_steps)
                    m_p = xi_temp[:3]
                    
                    if phi_prev * phi(m_p) <= 0.0:
                        b_t, b_p = m_t, m_p
                    else:
                        a_t, a_p = m_t, m_p
                
                return 0.5 * (a_t + b_t), 0.5 * (a_p + b_p)
            
            p_prev, phi_prev = p_next, phi_next
        
        return None, None


# ==================== Extended Kalman Filter (Quadratic Drag) ====================

class EKF3DDrag:
    """Extended Kalman Filter for ballistic motion with QUADRATIC drag"""
    def __init__(
        self,
        g: np.ndarray | list = (0.0, 9.81, 0.0),
        beta_drag: float = 0.02,
        Q_pos: float = 1e-4,
        Q_vel: float = 1e-2,
        R_xyz: tuple[float, float, float] = (5e-4, 5e-4, 1e-3),
        init_pos_var: float = 1e-2,
        init_vel_var: float = 1e-1,
    ):
        self.n = 6
        self.g = np.asarray(g, dtype=float).reshape(3)
        self.beta_drag = float(beta_drag)
        
        self.x = np.zeros(self.n, dtype=float)
        self.P = np.diag([init_pos_var]*3 + [init_vel_var]*3).astype(float)
        
        self.Q_pos = float(Q_pos)
        self.Q_vel = float(Q_vel)
        self.R = np.diag(R_xyz).astype(float)
        
        self.H = np.zeros((3, self.n), dtype=float)
        self.H[0,0] = self.H[1,1] = self.H[2,2] = 1.0
        
        self.I = np.eye(self.n, dtype=float)
        self._last_t = None

    def initialise(self, observations: list[tuple[float, np.ndarray]]):
        """Initialise from list of (time, position) observations"""
        if len(observations) == 0:
            return
        
        obs = sorted(observations, key=lambda x: x[0])
        
        if len(obs) == 1:
            t0, p0 = obs[0]
            self.x[:3] = np.asarray(p0, float).reshape(3)
            self.x[3:] = 0.0
            self._last_t = t0
        else:
            t_arr = np.array([t for t, _ in obs], float)
            p_arr = np.array([p for _, p in obs], float)
            
            self.x[:3] = p_arr[-1]
            
            dt = t_arr[-1] - t_arr[-2]
            if dt > 1e-6:
                v_est = (p_arr[-1] - p_arr[-2]) / dt
                self.x[3:] = v_est
            else:
                self.x[3:] = 0.0
            
            self._last_t = t_arr[-1]

    def predict(self, dt: float = None, t_abs: float = None) -> tuple[np.ndarray, np.ndarray]:
        """Predict with variable timestep"""
        if dt is None:
            if t_abs is not None and self._last_t is not None:
                dt = t_abs - self._last_t
                self._last_t = t_abs
            else:
                raise ValueError("Must provide either dt or t_abs")
        else:
            dt = float(dt)
            if t_abs is not None:
                self._last_t = t_abs
            elif self._last_t is not None:
                self._last_t += dt
        
        x_prev = self.x.copy()
        self.x = _rk4_step(self.x, dt, self.g, self.beta_drag, 'quadratic')
        
        F = np.eye(self.n)
        F[0:3, 3:6] = dt * np.eye(3)
        v_prev = x_prev[3:]
        J = _jacobian_dvdt_dv_quadratic(v_prev, self.beta_drag)
        F[3:6, 3:6] += dt * J
        
        Q = np.diag([self.Q_pos * dt]*3 + [self.Q_vel * dt]*3)
        self.P = F @ self.P @ F.T + Q
        
        return self.x.copy(), self.P.copy()

    def update_xyz(self, z_xyz: np.ndarray, gate_alpha: float | None = None, t_abs: float = None):
        """Measurement update"""
        if t_abs is not None:
            self._last_t = t_abs
        
        z = np.asarray(z_xyz, dtype=float).reshape(3)
        H, R = self.H, self.R
        
        z_pred = H @ self.x
        y = z - z_pred
        S = H @ self.P @ H.T + R
        
        d2 = thresh = None
        if gate_alpha is not None:
            try:
                d2 = float(y.reshape(1,3) @ np.linalg.solve(S, y.reshape(3,1)))
            except np.linalg.LinAlgError:
                d2 = float("inf")
            
            if gate_alpha >= 0.997:       thresh = 14.160
            elif gate_alpha >= 0.99:      thresh = 11.345
            else:                          thresh = 7.815
            
            if d2 > thresh:
                return self.x.copy(), self.P.copy(), d2, thresh
        
        try:
            K = self.P @ H.T @ np.linalg.inv(S)
        except np.linalg.LinAlgError:
            K = self.P @ H.T @ np.linalg.inv(S + 1e-9*np.eye(3))
        
        self.x = self.x + K @ y
        self.P = (self.I - K @ H) @ self.P
        
        return self.x.copy(), self.P.copy(), d2, thresh

    def simulate_trajectory(self, T: float, step: float = 0.05, stop_on_plane=None, return_on_cross=True):
        """Simulate using RK4"""
        n = d = None
        if stop_on_plane is not None:
            n, d = stop_on_plane
            n = np.asarray(n, float).reshape(3)
            def phi(pp): return float(n @ pp + d)
        
        out = []
        xi = self.x.copy()
        p = xi[:3].copy()
        out.append(p)
        
        if stop_on_plane is not None and phi(p) < 0.0:
            return np.asarray(out)
        
        steps = max(1, int(np.ceil(T / step)))
        for _ in range(steps):
            xi = _rk4_step(xi, step, self.g, self.beta_drag, 'quadratic')
            p = xi[:3].copy()
            
            if stop_on_plane is not None and phi(p) < 0.0:
                if not return_on_cross:
                    break
                out.append(p)
                break
            out.append(p)
        
        return np.asarray(out)

    def predict_intercept_with_plane(self, n: np.ndarray, d: float, t_max: float = 2.0, step: float = 0.01):
        """Find intercept using RK4"""
        n = np.asarray(n, dtype=float).reshape(3)
        def phi(p): return float(n @ p + d)
        
        t = 0.0
        xi = self.x.copy()
        p_prev = xi[:3].copy()
        phi_prev = phi(p_prev)
        
        while t < t_max:
            x_next = _rk4_step(xi, step, self.g, self.beta_drag, 'quadratic')
            t_next = t + step
            p_next = x_next[:3]
            phi_next = phi(p_next)
            
            if abs(phi_prev) < _EPS:
                return t, p_prev
            
            if phi_prev * phi_next < 0.0:
                a_t, a_x = t, xi.copy()
                b_t, b_x = t_next, x_next.copy()
                
                for _ in range(24):
                    m_t = 0.5 * (a_t + b_t)
                    m_x = _rk4_step(a_x, (m_t - a_t), self.g, self.beta_drag, 'quadratic')
                    m_p = m_x[:3]
                    
                    if phi_prev * phi(m_p) <= 0.0:
                        b_t, b_x = m_t, m_x
                    else:
                        a_t, a_x = m_t, m_x
                
                t_hit = 0.5 * (a_t + b_t)
                p_hit = _rk4_step(self.x.copy(), t_hit, self.g, self.beta_drag, 'quadratic')[:3]
                return t_hit, p_hit
            
            t, xi = t_next, x_next
            p_prev, phi_prev = p_next, phi_next
        
        return None, None


# ==================== Least Squares Ballistic ====================

class BallisticLSQ:
    """Least-squares ballistic predictor: p(t) = p0 + v0*t + 0.5*g*t^2"""
    def __init__(self, g=(0.0, 9.81, 0.0), R_xyz=(5e-4, 5e-4, 1e-3), max_points=100, init_pos_var=1e-2, init_vel_var=1e-1, halflife_t=0.0, gate_alpha=0.0):

        self.g = np.asarray(g, float).reshape(3)
        self.R = np.diag(R_xyz).astype(float)
        self.obs = deque(maxlen=int(max_points))
        
        self.x = np.zeros(6, float)
        self.P = np.diag([init_pos_var]*3 + [init_vel_var]*3).astype(float)

        self.weight_halflife = float(halflife_t)
        self.gate_alpha = gate_alpha

    def initialise(self, observations: list[tuple[float, np.ndarray]]):
        """Initialise from list of (time, position) observations"""
        self.obs.clear()
        
        if len(observations) == 0:
            return
        
        for t, p in observations:
            self.obs.append((float(t), np.asarray(p, float).reshape(3)))
        
        self._update_state_from_fit()

    def _fit_axis(self, t, y, g_axis, w=None):
        """Fit one axis: y = p0 + v0*t (after removing gravity term). Optional weights."""
        A = np.column_stack([np.ones_like(t), t])
        b = y - 0.5 * g_axis * t**2

        if w is None:
            theta, *_ = np.linalg.lstsq(A, b, rcond=None)
        else:
            w = np.asarray(w, float)
            # sqrt-weights trick: solve (sqrt(W)A) θ = sqrt(W)b
            W_sqrt = np.sqrt(w)[:, None]  # (n,1)
            A_w = W_sqrt * A
            b_w = W_sqrt[:, 0] * b
            theta, *_ = np.linalg.lstsq(A_w, b_w, rcond=None)

        return float(theta[0]), float(theta[1])


    def _fit(self):
        if len(self.obs) < 2:
            return None

        t_arr = np.array([ti for (ti, _) in self.obs], float)
        P = np.stack([pi for (_, pi) in self.obs], axis=0)

        t0 = t_arr[0]
        t_rel = t_arr - t0

        w = None
        if self.weight_halflife > 0.0:
            t_last = t_arr[-1]
            dt = t_last - t_arr
            # half-life scheme: every 'weight_halflife' seconds weight halves
            hl = max(self.weight_halflife, 1e-6)
            w = 0.5 ** (dt / hl)
            # avoid completely zero weights
            w = np.clip(w, 1e-3, 1.0)

        p0 = np.zeros(3)
        v0 = np.zeros(3)
        for k in range(3):
            p0[k], v0[k] = self._fit_axis(t_rel, P[:, k], self.g[k], w=w)

        return t0, p0, v0


    def _update_state_from_fit(self):
        """Update x from current fit"""
        if len(self.obs) == 0:
            return
        
        if len(self.obs) == 1:
            t, p = self.obs[0]
            self.x[:3] = p
            self.x[3:] = 0.0
        else:
            fit = self._fit()
            if fit is None:
                t, p = self.obs[-1]
                self.x[:3] = p
                self.x[3:] = 0.0
            else:
                t0, p0, v0 = fit
                t_last = self.obs[-1][0]
                dt = t_last - t0
                
                self.x[:3] = p0 + v0 * dt + 0.5 * self.g * dt**2
                self.x[3:] = v0 + self.g * dt

    def predict(self, dt: float = None, t_abs: float = None):
        """
        Predict state at t_abs or dt after last observation using the fitted LSQ parabola.
        """
        if len(self.obs) == 0:
            return self.x.copy(), self.P.copy()

        fit = self._fit()
        if fit is None:
            self._update_state_from_fit()
            return self.x.copy(), self.P.copy()

        t0, p0, v0 = fit

        if t_abs is not None:
            t_rel = float(t_abs - t0)
        elif dt is not None:
            t_last = self.obs[-1][0]
            t_rel = float((t_last + dt) - t0)
        else:
            t_last = self.obs[-1][0]
            t_rel = float(t_last - t0)

        self.x[:3] = p0 + v0 * t_rel + 0.5 * self.g * t_rel**2
        self.x[3:] = v0 + self.g * t_rel
        # print('successful predict')
        return self.x.copy(), self.P.copy()

    def update_xyz(self, z_xyz: np.ndarray, t_abs: float = None):
        """Add new observation and refit"""
        if t_abs is None:
            t_abs = time.time()
        
        z = np.asarray(z_xyz, dtype=float).reshape(3)
        
        if self.gate_alpha > 0.0 and len(self.obs) >= 2:
            self._update_state_from_fit()
            y = z - self.x[:3]
            
            try:
                d2 = float(y.reshape(1,3) @ np.linalg.inv(self.R) @ y.reshape(3,1))
            except np.linalg.LinAlgError:
                d2 = float(y @ (np.linalg.pinv(self.R) @ y))
            
            thresh = None
            if self.gate_alpha >= 0.997:  thresh = 14.160
            elif self.gate_alpha >= 0.99: thresh = 11.345
            else:                    thresh = 7.815
            
            if d2 > thresh:
                return self.x.copy(), self.P.copy(), d2, thresh
        
        self.obs.append((float(t_abs), z.copy()))
        self._update_state_from_fit()
        
        return self.x.copy(), self.P.copy(), None, None

    def simulate_trajectory(self, T: float, step: float = 0.05, stop_on_plane=None, return_on_cross=True):
        """Simulate trajectory using fitted parabola"""
        fit = self._fit()
        if fit is None or len(self.obs) == 0:
            return np.asarray([self.x[:3]])
        
        t0, p0, v0 = fit
        t_start = self.obs[-1][0]
        
        n = d = None
        if stop_on_plane is not None:
            n, d = stop_on_plane
            n = np.asarray(n, float).reshape(3)
            def phi(pp): return float(n @ pp + d)
        
        out = []
        t_rel_start = t_start - t0
        
        def pos_at_rel_time(t_rel):
            return p0 + v0 * t_rel + 0.5 * self.g * t_rel**2
        
        p = pos_at_rel_time(t_rel_start)
        out.append(p.copy())
        
        if stop_on_plane is not None and phi(p) < 0.0:
            return np.asarray(out)
        
        steps = max(1, int(np.ceil(T / step)))
        for k in range(1, steps + 1):
            t_rel = t_rel_start + k * step
            p = pos_at_rel_time(t_rel)
            
            if stop_on_plane is not None and phi(p) < 0.0:
                if not return_on_cross:
                    break
                out.append(p.copy())
                break
            out.append(p.copy())
        
        return np.asarray(out)

    def predict_intercept_with_plane(self, n: np.ndarray, d: float, t_max: float = 2.0, step: float = 0.01):
        """Find intercept with plane using fitted parabola.
        Returns (t_hit_from_now, p_hit) or (None, None) if no crossing within t_max.
        """
        fit = self._fit()
        if fit is None or len(self.obs) == 0:
            return None, None

        t0, p0, v0 = fit
        n = np.asarray(n, dtype=float).reshape(3)

        def pos_at_rel_time(t_rel):
            return p0 + v0 * t_rel + 0.5 * self.g * t_rel**2

        def phi(pp):
            return float(n @ pp + d)

        # start marching from the last observation time
        t_start = self.obs[-1][0]
        t_rel_start = t_start - t0

        t = 0.0
        p_prev = pos_at_rel_time(t_rel_start)
        phi_prev = phi(p_prev)

        while t < t_max:
            t_next = t + step
            p_next = pos_at_rel_time(t_rel_start + t_next)
            phi_next = phi(p_next)

            # exact hit at previous point
            if abs(phi_prev) < _EPS:
                return t, p_prev

            # sign change -> bracketed root, refine with bisection
            if phi_prev * phi_next < 0.0:
                a_t, b_t = t, t_next
                for _ in range(24):
                    m_t = 0.5 * (a_t + b_t)
                    m_p = pos_at_rel_time(t_rel_start + m_t)
                    if phi_prev * phi(m_p) <= 0.0:
                        b_t = m_t
                    else:
                        a_t = m_t
                t_hit = 0.5 * (a_t + b_t)
                p_hit = pos_at_rel_time(t_rel_start + t_hit)
                return t_hit, p_hit

            # advance
            t, p_prev, phi_prev = t_next, p_next, phi_next

        return None, None


# SIMPLE_BALLISTIC_PREDICTOR.py
_EPS = 1e-9

class SimpleBallisticPolyfit:
    
    def __init__(
        self,
        g=(0.0, 9.81, 0.0),
        R_xyz=(5e-4, 5e-4, 1e-3),
        max_points=64,
        init_pos_var=1e-2,
        init_vel_var=1e-1
    ):
        self.g = np.asarray(g, float).reshape(3)
        self.R = np.diag(R_xyz).astype(float)
        self.obs = deque(maxlen=int(max_points))
        
        self.x = np.zeros(6, float)  # [px, py, pz, vx, vy, vz]
        self.P = np.diag([init_pos_var]*3 + [init_vel_var]*3).astype(float)
        
        # Diagnostics
        self.last_fit_info = {}

    def initialise(self, observations: list[tuple[float, np.ndarray]]):
        """Initialise from list of (time, position) observations"""
        self.obs.clear()
        
        if len(observations) == 0:
            return
        
        for t, p in observations:
            self.obs.append((float(t), np.asarray(p, float).reshape(3)))
        
        self._update_state_from_fit()

    def _fit_simple(self):
   
        if len(self.obs) < 2:
            return None
        
        # Get time and position arrays
        t_arr = np.array([ti for (ti, _) in self.obs], float)
        P = np.stack([pi for (_, pi) in self.obs], axis=0)  # shape: (n_obs, 3)
        
        # Reference time (make relative to first observation)
        t0 = t_arr[0]
        t_rel = t_arr - t0
        
        # Fit each axis independently
        p0 = np.zeros(3)
        v0 = np.zeros(3)
        a_fitted = np.zeros(3)
        
        fit_quality = np.zeros(3)  # R² for each axis
        
        for k in range(3):
            if len(self.obs) >= 3:
                # Fit quadratic: p(t) = a*t² + b*t + c
                coeffs = np.polyfit(t_rel, P[:, k], deg=2)
                a_fitted[k] = coeffs[0]  # coefficient of t²
                v0[k] = coeffs[1]        # coefficient of t
                p0[k] = coeffs[2]        # constant
                
                # Compute R² to assess fit quality
                p_pred = np.polyval(coeffs, t_rel)
                ss_res = np.sum((P[:, k] - p_pred)**2)
                ss_tot = np.sum((P[:, k] - np.mean(P[:, k]))**2)
                fit_quality[k] = 1 - (ss_res / (ss_tot + 1e-10))
                
            else:
                # Only 2 points: fit line
                coeffs = np.polyfit(t_rel, P[:, k], deg=1)
                a_fitted[k] = 0.0
                v0[k] = coeffs[0]
                p0[k] = coeffs[1]
                fit_quality[k] = 1.0  # Perfect fit for 2 points with line
        
        # Store diagnostic info
        self.last_fit_info = {
            't0': t0,
            'n_obs': len(self.obs),
            't_span': t_rel[-1] - t_rel[0] if len(t_rel) > 1 else 0.0,
            'p0': p0.copy(),
            'v0': v0.copy(),
            'a_fitted': a_fitted.copy(),
            'g_estimated': 2.0 * a_fitted,
            'fit_quality_R2': fit_quality.copy(),
            'speed': np.linalg.norm(v0),
            'direction': v0 / (np.linalg.norm(v0) + 1e-10),
        }
        
        return t0, p0, v0, a_fitted

    def _update_state_from_fit(self):
        """Update x from current fit"""
        if len(self.obs) == 0:
            return
        
        if len(self.obs) == 1:
            t, p = self.obs[0]
            self.x[:3] = p
            self.x[3:] = 0.0
        else:
            fit = self._fit_simple()
            if fit is None:
                t, p = self.obs[-1]
                self.x[:3] = p
                self.x[3:] = 0.0
            else:
                t0, p0, v0, a = fit
                t_last = self.obs[-1][0]
                dt = t_last - t0
                
                # Propagate to last observation time using fitted parabola
                self.x[:3] = p0 + v0 * dt + a * dt**2
                self.x[3:] = v0 + 2.0 * a * dt

    def predict(self, dt: float = None, t_abs: float = None) -> tuple[np.ndarray, np.ndarray]:
        """Predict state (refits on each call)"""
        self._update_state_from_fit()
        return self.x.copy(), self.P.copy()

    def update_xyz(self, z_xyz: np.ndarray, gate_alpha: float | None = None, t_abs: float = None):
        """Add new observation"""
        if t_abs is None:
            t_abs = time.time()
        
        z = np.asarray(z_xyz, dtype=float).reshape(3)
        
        # Simple gating (if requested)
        if gate_alpha is not None and len(self.obs) >= 2:
            self._update_state_from_fit()
            y = z - self.x[:3]
            
            try:
                d2 = float(y.reshape(1,3) @ np.linalg.inv(self.R) @ y.reshape(3,1))
            except np.linalg.LinAlgError:
                d2 = float(y @ (np.linalg.pinv(self.R) @ y))
            
            thresh = 11.345 if gate_alpha >= 0.99 else 7.815
            
            if d2 > thresh:
                return self.x.copy(), self.P.copy(), d2, thresh
        
        # Add observation
        self.obs.append((float(t_abs), z.copy()))
        self._update_state_from_fit()
        
        return self.x.copy(), self.P.copy(), None, None

    def simulate_trajectory(self, T: float, step: float = 0.05, stop_on_plane=None, return_on_cross=True):
        """Simulate trajectory using fitted parabola"""
        fit = self._fit_simple()
        if fit is None or len(self.obs) == 0:
            return np.asarray([self.x[:3]])
        
        t0, p0, v0, a = fit
        t_start = self.obs[-1][0]
        
        n = d = None
        if stop_on_plane is not None:
            n, d = stop_on_plane
            n = np.asarray(n, float).reshape(3)
            def phi(pp): return float(n @ pp + d)
        
        out = []
        t_rel_start = t_start - t0
        
        def pos_at_rel_time(t_rel):
            return p0 + v0 * t_rel + a * t_rel**2
        
        p = pos_at_rel_time(t_rel_start)
        out.append(p.copy())
        
        if stop_on_plane is not None and phi(p) < 0.0:
            return np.asarray(out)
        
        steps = max(1, int(np.ceil(T / step)))
        for k in range(1, steps + 1):
            t_rel = t_rel_start + k * step
            p = pos_at_rel_time(t_rel)
            
            if stop_on_plane is not None and phi(p) < 0.0:
                if not return_on_cross:
                    break
                out.append(p.copy())
                break
            out.append(p.copy())
        
        return np.asarray(out)

    def predict_intercept_with_plane(self, n: np.ndarray, d: float, t_max: float = 2.0, step: float = 0.01):
        """Find intercept with plane using fitted parabola"""
        fit = self._fit_simple()
        if fit is None or len(self.obs) == 0:
            return None, None

        t0, p0, v0, a = fit
        n = np.asarray(n, dtype=float).reshape(3)

        def pos_at_rel_time(t_rel):
            return p0 + v0 * t_rel + a * t_rel**2

        def phi(pp):
            return float(n @ pp + d)

        # Start from last observation
        t_start = self.obs[-1][0]
        t_rel_start = t_start - t0

        t = 0.0
        p_prev = pos_at_rel_time(t_rel_start)
        phi_prev = phi(p_prev)

        while t < t_max:
            t_next = t + step
            p_next = pos_at_rel_time(t_rel_start + t_next)
            phi_next = phi(p_next)

            if abs(phi_prev) < _EPS:
                return t, p_prev

            # Sign change → crossing
            if phi_prev * phi_next < 0.0:
                a_t, b_t = t, t_next
                for _ in range(24):
                    m_t = 0.5 * (a_t + b_t)
                    m_p = pos_at_rel_time(t_rel_start + m_t)
                    if phi_prev * phi(m_p) <= 0.0:
                        b_t = m_t
                    else:
                        a_t = m_t
                t_hit = 0.5 * (a_t + b_t)
                p_hit = pos_at_rel_time(t_rel_start + t_hit)
                return t_hit, p_hit

            t, p_prev, phi_prev = t_next, p_next, phi_next

        return None, None

    def get_diagnostics(self):
        """Return diagnostic information from last fit"""
        return self.last_fit_info.copy()

    def print_diagnostics(self):
        """Print diagnostic information"""
        if not self.last_fit_info:
            print("No fit performed yet")
            return
        
        info = self.last_fit_info
        print("\n" + "="*70)
        print("SIMPLE BALLISTIC FIT DIAGNOSTICS")
        print("="*70)
        print(f"Number of observations: {info['n_obs']}")
        print(f"Time span: {info['t_span']*1000:.1f} ms")
        print(f"\nFitted initial state:")
        print(f"  p0 = [{info['p0'][0]:7.4f}, {info['p0'][1]:7.4f}, {info['p0'][2]:7.4f}] m")
        print(f"  v0 = [{info['v0'][0]:7.4f}, {info['v0'][1]:7.4f}, {info['v0'][2]:7.4f}] m/s")
        print(f"  Speed: {info['speed']:.3f} m/s")
        print(f"  Direction: [{info['direction'][0]:6.3f}, {info['direction'][1]:6.3f}, {info['direction'][2]:6.3f}]")
        print(f"\nFitted acceleration (should be ≈ g/2):")
        print(f"  a = [{info['a_fitted'][0]:7.4f}, {info['a_fitted'][1]:7.4f}, {info['a_fitted'][2]:7.4f}] m/s²")
        print(f"  g_est = [{info['g_estimated'][0]:7.3f}, {info['g_estimated'][1]:7.3f}, {info['g_estimated'][2]:7.3f}] m/s²")
        print(f"\nFit quality (R²) per axis:")
        print(f"  X: {info['fit_quality_R2'][0]:.4f}")
        print(f"  Y: {info['fit_quality_R2'][1]:.4f}")
        print(f"  Z: {info['fit_quality_R2'][2]:.4f}")
        print("="*70)


