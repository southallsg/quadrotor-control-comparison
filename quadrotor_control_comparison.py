"""Quadrotor trajectory tracking: PID vs LQR+I vs SMC vs MPC.

Outer-loop model: per-axis double integrator with actuator saturation and a
wind-gust disturbance. All controllers get reference position/velocity/
acceleration feedforward where applicable and are tuned for comparable
control energy.
"""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import lsq_linear
from scipy.linalg import solve_discrete_are

DT, T, A_MAX = 0.02, 21.0, 6.0
N = int(T / DT)
t = np.arange(N) * DT
# Piecewise-constant (step) waypoint reference: the desired position jumps
# between waypoints and dwells there -- no smooth/continuous trajectory.
# Initial position is displaced from the first waypoint.
ref = np.zeros((N, 3))
ref[t < 7] = [0.0, 0.0, 1.0]
ref[(t >= 7) & (t < 14)] = [3.0, 1.5, 2.5]
ref[t >= 14] = [-2.0, 3.5, 0.5]
X0 = np.array([-3.5, 2.5, 0.0])
ref_v = np.zeros_like(ref)  # step setpoints: no velocity/accel feedforward
ref_a = np.zeros_like(ref)
dist = np.zeros((N, 3))
gust = (t >= 10.0) & (t <= 11.5)
dist[gust, 0], dist[gust, 1] = 2.2, -1.5


def simulate(ctrl):
    x, v, uh = np.zeros((N, 3)), np.zeros((N, 3)), np.zeros((N, 3))
    x[0] = X0
    st = ctrl.init()
    rng = np.random.default_rng(7)
    for k in range(N):
        xm = x[k] + rng.normal(0, 0.002, 3)   # position measurement noise
        vm = v[k] + rng.normal(0, 0.008, 3)    # velocity measurement noise
        u = np.clip(ctrl.step(k, xm, vm, st), -A_MAX, A_MAX)
        uh[k] = u
        if k + 1 < N:
            a = 0.85 * u + dist[k]  # 15% actuator/model mismatch
            v[k + 1] = v[k] + a * DT
            x[k + 1] = x[k] + v[k] * DT + 0.5 * a * DT ** 2
    return x, uh


class CascadedPID:
    """Position-P / velocity-PI cascade + acceleration feedforward.
    Gains from DE search minimizing RMSE + control-energy penalty."""
    def __init__(self, kp_pos=1.47, kp_vel=5.07, ki_vel=3.04):  # DE-tuned
        self.k = (kp_pos, kp_vel, ki_vel)
    def init(self): return {"int": np.zeros(3)}
    def step(self, k, x, v, st):
        kp_pos, kp_vel, ki = self.k
        e_v = (ref_v[k] + kp_pos * (ref[k] - x)) - v
        st["int"] = np.clip(st["int"] + e_v * DT, -3, 3)
        return ref_a[k] + kp_vel * e_v + ki * st["int"]


class LQRI:
    """LQR on augmented state [pos_err, vel_err, integral] per axis."""
    def __init__(self, q=(536.0, 80.0, 1.0), r=5.0):  # DE-tuned weights
        A = np.array([[1, DT, 0], [0, 1, 0], [DT, 0, 1]], float)
        B = np.array([[0.5 * DT ** 2], [DT], [0.0]])
        P = solve_discrete_are(A, B, np.diag(q), np.array([[r]]))
        self.K = (np.linalg.inv(np.array([[r]]) + B.T @ P @ B)
                  @ B.T @ P @ A).ravel()
    def init(self): return {"int": np.zeros(3)}
    def step(self, k, x, v, st):
        ep, ev = ref[k] - x, ref_v[k] - v
        st["int"] = np.clip(st["int"] + ep * DT, -3, 3)
        return ref_a[k] + self.K[0] * ep + self.K[1] * ev + self.K[2] * st["int"]


class SMC:
    """Sliding-mode control with boundary layer (tanh) + integral surface."""
    def __init__(self, lam=2.25, ki=0.0, eta=5.54, phi=0.5):  # DE-tuned
        self.lam, self.ki, self.eta, self.phi = lam, ki, eta, phi
    def init(self): return {"int": np.zeros(3)}
    def step(self, k, x, v, st):
        ep, ev = ref[k] - x, ref_v[k] - v
        st["int"] = np.clip(st["int"] + ep * DT, -3, 3)
        s = ev + self.lam * ep + self.ki * st["int"]
        return (ref_a[k] + self.lam * ev + self.ki * ep
                + self.eta * np.tanh(s / self.phi))


class LinearMPC:
    def __init__(self, horizon=25, q_pos=40.0, q_vel=2.0, r_u=0.3):
        H = horizon
        Sx, Su = np.zeros((2 * H, 2)), np.zeros((2 * H, H))
        for i in range(H):
            Sx[2 * i], Sx[2 * i + 1] = [1.0, (i + 1) * DT], [0.0, 1.0]
            for j in range(i + 1):
                Su[2 * i, j] = (i - j + 0.5) * DT ** 2
                Su[2 * i + 1, j] = DT
        self.H, self.Sx = H, Sx
        self.W = np.diag([q_pos, q_vel] * H)
        self.A = np.vstack([np.sqrt(self.W) @ Su,
                            np.sqrt(r_u) * np.eye(H)])
    def init(self): return {}
    def step(self, k, x, v, st):
        H, u = self.H, np.zeros(3)
        idx = np.full(H, k)  # no preview: current setpoint held
        for ax in range(3):
            target = np.empty(2 * H)
            target[0::2], target[1::2] = ref[idx, ax], ref_v[idx, ax]
            free = self.Sx @ np.array([x[ax], v[ax]])
            b = np.concatenate([np.sqrt(self.W) @ (target - free),
                                np.zeros(H)])
            u[ax] = lsq_linear(self.A, b, bounds=(-A_MAX, A_MAX),
                               method="bvls", max_iter=60).x[0]
        return u


def metrics(x, u):
    err = np.linalg.norm(x - ref, axis=1)
    ss = err[(t > 19)].mean()
    return (np.sqrt(np.mean(err ** 2)), err.max(), err[gust].max(), ss,
            np.sum(u ** 2) * DT)


controllers = [("Cascaded PID", CascadedPID()), ("LQR + integral", LQRI()),
               ("Sliding mode", SMC()), ("Linear MPC", LinearMPC())]
results = {}
print(f"{'method':<16}{'RMSE':>8}{'max':>8}{'gust':>8}{'ss_err':>9}{'energy':>9}")
for name, ctrl in controllers:
    x, u = simulate(ctrl)
    m = metrics(x, u)
    results[name] = (x, u)
    print(f"{name:<16}" + "".join(f"{val:>8.4f}" if i < 3 else
          f"{val:>9.4f}" for i, val in enumerate(m)))

fig, axes = plt.subplots(2, 2, figsize=(11, 7))
for name, (x, u) in results.items():
    axes[0, 0].plot(t, np.linalg.norm(x - ref, axis=1), label=name)
axes[0, 0].axvspan(10.0, 11.5, color="gray", alpha=0.15, label="wind gust")
axes[0, 0].set(xlabel="time (s)", ylabel="tracking error (m)",
               title="Error vs step waypoints (initial offset + gust)")
axes[0, 0].legend(); axes[0, 0].grid(alpha=0.3)

fig.delaxes(axes[0, 1])
ax3 = fig.add_subplot(2, 2, 2, projection="3d")
wp = np.array([[0, 0, 1], [3, 1.5, 2.5], [-2, 3.5, 0.5]], float)
ax3.plot(wp[:, 0], wp[:, 1], wp[:, 2], "k--o", ms=7,
         label="waypoints (step ref)")
ax3.scatter(*X0, color="red", s=60, marker="x", label="initial position")
for name, (x, u) in results.items():
    ax3.plot(x[:, 0], x[:, 1], x[:, 2], label=name)
ax3.set(xlabel="x (m)", ylabel="y (m)", zlabel="z (m)",
        title="3D path between step waypoints")
ax3.view_init(elev=35.264, azim=45)
ax3.set_xlim(-4.2, 3.8); ax3.set_ylim(-1.0, 4.4); ax3.set_zlim(0, 3.2)
ax3.set_box_aspect((8.0, 5.4, 3.2))
ax3.legend(fontsize=7, loc="upper left")

for name, (x, u) in results.items():
    axes[1, 0].plot(t, x[:, 0], label=name)
axes[1, 0].plot(t, ref[:, 0], "k--", label="ref x")
axes[1, 0].set(xlabel="time (s)", ylabel="x position (m)",
               title="X-axis response (gust direction)")
axes[1, 0].legend(fontsize=8); axes[1, 0].grid(alpha=0.3)

for name, (x, u) in results.items():
    axes[1, 1].plot(t, u[:, 0], label=name)
axes[1, 1].axhline(A_MAX, color="r", ls=":", label="saturation")
axes[1, 1].axhline(-A_MAX, color="r", ls=":")
axes[1, 1].set(xlabel="time (s)", ylabel="commanded accel (m/s²)",
               title="Control effort, X axis")
axes[1, 1].legend(fontsize=8); axes[1, 1].grid(alpha=0.3)

fig.tight_layout()
fig.savefig("quadrotor_step_waypoints_v4.png", dpi=160)
print("saved quadrotor_step_waypoints_v4.png")
