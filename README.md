# Quadrotor Control Comparison: PID vs LQR vs Sliding Mode vs MPC

Four controllers, one plant, same disturbance — tuned fairly and compared
on step-waypoint regulation (not smooth trajectory tracking, where every
method looks alike).

![comparison](assets/quadrotor_fourpanel_v5.gif)

## Scenario
- Outer-loop double-integrator model per axis, actuator saturation ±6 m/s²
- Initial position (-3.5, 2.5, 0) m, displaced from the first waypoint
- Step waypoints (0,0,1) → (3,1.5,2.5) → (-2,3.5,0.5) m, 7 s dwell each
- Wind gust 2.2 / -1.5 m/s² during t = 10–11.5 s
- 15% actuator/model mismatch + measurement noise
- All controllers tuned by differential-evolution search on the same
  objective (RMSE + control energy + steady-state error)

## Results (21 s)
| Method | RMSE (m) | Gust err (m) | Steady err (m) | Energy |
|---|---|---|---|---|
| Cascaded PID | 1.429 | 0.302 | 0.033 | 280 |
| LQR + integral | 1.450 | 0.415 | 0.119 | 261 |
| Sliding mode | 1.657 | 0.129 | 0.001 | 128 |
| Linear MPC | 1.429 | 0.379 | 0.002 | 306 |

Takeaways: sliding mode rejects the gust best at the lowest energy but
settles slowest; MPC matches PID on RMSE with near-zero steady-state
error at the highest energy cost; a properly tuned PID remains
competitive. Controller choice should follow actuator limits, noise
level and disturbance profile.

## Run
```bash
pip install numpy scipy matplotlib
python quadrotor_control_comparison.py
```

## About
Control engineering PhD — flight vehicle control & intelligent control
algorithms. I offer consulting, simulation studies and 1-on-1 mentoring:
PID/Simulink quick tasks, MPC/SMC/LQR/adaptive design, UAV flight
control & GNC (6DOF modeling, EKF, autopilot). MATLAB/Simulink, Python, C++.
Engineering consulting and mentoring only — no thesis writing or exam
completion. Reach me via GitHub issues/discussions on this repo.
