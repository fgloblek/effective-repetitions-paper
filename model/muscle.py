# Copyright (C) 2026 Fran Globlek
# SPDX-License-Identifier: AGPL-3.0-or-later
"""The full model: a muscle of 130 motor units that lifts a bar.

Drive E -> firing rate of every unit -> calcium -> active force -> bar. Fatigue acts back on force, calcium and
drive. The paper writes the drive as delta, because E counts effective sets there. The bar obeys Newton's law (Eq. 1 of the paper),

    c L x'' = F - L B(x),        B(x) = b0 + b1 x + b2 sin(pi x),

where x runs from 0 (bottom) to 1 (top), L is the load and B the resistance curve of the exercise. The bar goes up
as fast as the muscle can push it, unless a lifting time is prescribed, and comes down at a fixed speed. A lift that
stalls or lasts longer than T_F has failed.

Symbols follow the paper. Lengths are in units of the fiber's best length, forces in units of the fresh isometric
force of a fast fiber, times in seconds.
"""
from dataclasses import dataclass, fields, replace

import numpy as np
from numba import njit

# columns of the table that Muscle.lift returns, one row per repetition; MEAN_LIFT is the active force of the whole muscle,
# relative to its fresh strength, integrated over the lift
T_LIFT, T_LOWER, T_HOLD, DOSE_LIFT, DOSE_LOWER, DOSE_HOLD, FAILED, X_FAIL, MEAN_LIFT = range(9)


@dataclass(frozen=True)
class Params:
    # fatigue and recovery: the nine fitted numbers and the longest lift (calibration P13 of the paper)
    k_fat: float = 0.006227540031316719     # fatigue of a fast fiber per second of full activity
    theta: float = 0.4559818254678182      # share of the fatigue that recovers fast
    kappa_S: float = 1.1434330138835804      # weight of the part that lasts for the session
    tau_F: float = 19.395525925550487       # fast recovery time
    tau_M: float = 199.39280742129904        # slow recovery time
    c_H: float = 36.11300507173061          # extra cost of shortening
    beta: float = 0.1308732110109496       # drive lost to fatigue
    eta: float = 0.00709176922932048       # drive lost to accumulated effort
    tau_Phi: float = 8.724355707509293      # decay time of accumulated effort
    T_F: float = 3.6                        # longest lift; a slower one counts as failed
    # fatigue, not fitted
    slow_ratio: float = 0.2857142857142857  # slow units fatigue 3.5 times more slowly than fast ones
    tau_S: float = 3600.0                   # recovery time of the part that lasts for the session
    cost_lowering: float = 0.5              # cost of a second of lowering
    # exercise and execution
    b0: float = 2.0                         # resistance curve, here 2 - x: hardest at the bottom
    b1: float = -1.0
    b2: float = 0.0
    lift_time: float = 0.0                  # 0: as fast as possible, otherwise seconds per lift
    lower_speed: float = 0.2                # fiber lengths per second; 0.6 / lower_speed = 3 s
    hold_top: float = 0.0
    hold_bottom: float = 0.0
    inertia: float = 0.05                   # c in Eq. 1
    # fibers
    length_bottom: float = 1.5
    length_top: float = 0.9
    k_slow: float = 0.125                   # Hill's curvature
    k_fast: float = 0.25
    vmax_slow: float = 2.0
    vmax_fast: float = 6.0
    ecc_plateau: float = 1.2
    passive: float = 4.0
    # recruitment and calcium
    f_min: float = 8.0                      # Hz, firing rate at recruitment
    f_half: float = 20.0
    K_ca: float = 0.4
    dt: float = 0.01
    # the pool of units
    n_units: int = 130
    fibers_first: float = 5.0
    fibers_last: float = 1000.0
    share_slow: float = 0.4                 # of the fibers
    force_slow: float = 0.5                 # force of a slow fiber relative to a fast one
    last_threshold: float = 88.0            # % of full drive at which the last unit joins
    threshold_shape: float = 40.0
    f_peak_first: float = 35.0
    f_peak_drop: float = 10.0
    n_top: int = 10                         # units whose tension is the dose


SCALARS = [f.name for f in fields(Params)][: [f.name for f in fields(Params)].index("dt") + 1]


class Muscle:
    """Motor unit pool with the parameters p. A state holds the three parts of fatigue of every unit and the effort."""

    def __init__(self, p: Params = Params()):
        self.p = p
        n = p.n_units
        i = np.arange(1, n + 1)
        self.fibers = np.floor(p.fibers_first * (p.fibers_last / p.fibers_first) ** ((i - 1) / (n - 1)))
        n_slow = int(np.argmin(np.abs(np.cumsum(self.fibers) - p.share_slow * self.fibers.sum()))) + 1
        self.slow = (i <= n_slow).astype(np.int64)
        self.w = self.fibers * np.where(self.slow == 1, p.force_slow, 1.0)
        self.W = self.w.sum()
        self.threshold = (p.threshold_shape * i / n) * (p.last_threshold / p.threshold_shape) ** (i / n) / 100.0
        self.f_peak = p.f_peak_first - p.f_peak_drop * self.threshold / self.threshold[-1]
        self.gain = (self.f_peak[-1] - p.f_min) / (1.0 - self.threshold[-1])
        c = self.f_peak / (self.f_peak + p.f_half)
        self.h_peak = c ** 3.0 / (p.K_ca ** 3.0 + c ** 3.0)
        self.k = p.k_fat * np.where(self.slow == 1, p.slow_ratio, 1.0)
        self.top = np.arange(n - p.n_top, n)
        self.par = np.array([float(getattr(p, s)) for s in SCALARS])
        self.fresh = (np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(1))

    def lift(self, L, state=None, reps=-1, lower_last=True):
        """Lift the load L until `reps` repetitions are done or one fails (reps = -1: to failure)."""
        fF, fM, fS, phi = (a.copy() for a in (self.fresh if state is None else state))
        rows = np.zeros((600, 9))
        n, done, t = _simulate(self.par, self.fibers, self.w, self.slow, self.threshold, self.f_peak, self.h_peak,
                               self.gain, self.k, self.top, self.W, float(L), fF, fM, fS, phi, reps, lower_last, rows)
        return dict(reps=done, rows=rows[:n].copy(), state=(fF, fM, fS, phi), t=t)

    def rest(self, state, seconds):
        p = self.p
        return tuple(a * np.exp(-seconds / tau) for a, tau in zip(state, (p.tau_F, p.tau_M, p.tau_S, p.tau_Phi)))

    def one_rm(self, lo=200.0, tol=2.0):
        """The heaviest load that can be lifted once, by bisection."""
        hi = 1.5 * self.W
        while hi - lo > tol:
            mid = 0.5 * (lo + hi)
            if self.lift(mid, reps=1, lower_last=False)["reps"] >= 1:
                lo = mid
            else:
                hi = mid
        return lo


class Lifter:
    """A muscle with loads as shares of its one-repetition maximum (1RM). This is what the set types work with."""

    def __init__(self, p: Params = Params(), **changes):
        self.p = replace(p, **changes)
        self.muscle = Muscle(self.p)
        self._patient = Muscle(replace(self.p, T_F=12.0))     # follows a lift past T_F, for fractions of a repetition
        self.rm = self.muscle.one_rm()
        self.fresh = self.muscle.fresh
        self._loads = {}
        self.unit = None

    def count(self, load, state=None, up_to=-1):
        """Repetitions that are possible, as a continuous number: squared speed falls linearly to that of T_F."""
        rows = self._patient.lift(load * self.rm, state, up_to)["rows"]
        v_F = 1.0 / self.p.T_F
        v = []
        for q in rows:
            v.append(0.0 if q[FAILED] else 1.0 / q[T_LIFT])
            if v[-1] <= v_F:
                break
        n = len(v) - 1
        if v[-1] > v_F:
            return float(len(v))
        return 0.0 if n == 0 else n + (v[n - 1] ** 2 - v_F ** 2) / (v[n - 1] ** 2 - v[n] ** 2)

    def can_do(self, load, state, reps):
        return self.count(load, state, reps) >= reps

    def rm_load(self, n):
        """The load that can be lifted n times: half way between n and n + 1 possible repetitions."""
        if n not in self._loads:
            lo, hi = 0.3, 1.0
            for _ in range(16):
                mid = (lo + hi) / 2
                if self.count(mid) >= n + 0.5:
                    lo = mid
                else:
                    hi = mid
            self._loads[n] = lo
        return self._loads[n]

    def do(self, load, state, reps=-1):
        """One set. Returns its repetitions as (seconds up, seconds down, seconds held, dose, failed) and the state."""
        r = self.muscle.lift(load * self.rm, state, reps)
        table = [(q[T_LIFT], q[T_LOWER], q[T_HOLD], self.dose(q), q[FAILED] > 0) for q in r["rows"]]
        return table, r["reps"], r["state"]

    def dose(self, row):
        """Force on the fibers of the ten largest units, integrated over time. Failed attempts do not count."""
        return 0.0 if row[FAILED] else float(row[DOSE_LIFT] + row[DOSE_LOWER] + row[DOSE_HOLD])

    def rest(self, state, seconds):
        return self.muscle.rest(state, seconds)

    def fresh_set(self, rm=10):
        """Dose of one fresh set to failure, the unit of dose."""
        if self.unit is None:
            self.unit = sum(q[3] for q in self.do(self.rm_load(rm), None)[0])
        return self.unit


# ---------------------------------------------------------------------------------------------- the inner loop
@njit(cache=True)
def _fV(v, vmax, k, plateau):
    "force at the speed v: Hill's hyperbola in shortening, a rising curve with a plateau in lengthening"
    u = v / vmax
    if u >= 1.0:
        return 0.0
    if u >= 0.0:
        return (1.0 - u) / (1.0 + u / k)
    c = (1.0 + k) / (plateau - 1.0)
    return (1.0 - u * plateau * c) / (1.0 - u * c)


@njit(cache=True)
def _activate(E, threshold, f_peak, h_peak, gain, fS, f_min, f_half, K, A):
    "activation of every unit at the drive E: firing rate, calcium, force"
    K3 = K ** 3.0
    for i in range(threshold.shape[0]):
        if E < threshold[i]:
            A[i] = 0.0
        else:
            f = min(f_min + gain * (E - threshold[i]), f_peak[i])
            c = f / (f + f_half) * (1.0 - fS[i])
            c3 = c * c * c
            A[i] = c3 / (K3 + c3) / h_peak[i]


@njit(cache=True)
def _strength(A, w, fF, fM, slow):
    "isometric force of all slow and of all fast units"
    s = 0.0
    f = 0.0
    for i in range(A.shape[0]):
        q = w[i] * (1.0 - fF[i] - fM[i]) * A[i]
        if slow[i] == 1:
            s += q
        else:
            f += q
    return s, f


@njit(cache=True)
def _drive_for(target, fl, fv_s, fv_f, E_max, E_prev, threshold, f_peak, h_peak, gain, fS, fF, fM, w, slow,
               f_min, f_half, K, A):
    "smallest drive whose force equals the target (false position, started near the last value); sets A"
    if target <= 0.0:
        A[:] = 0.0
        return 0.0
    _activate(E_max, threshold, f_peak, h_peak, gain, fS, f_min, f_half, K, A)
    s, f = _strength(A, w, fF, fM, slow)
    g_hi = fl * (fv_s * s + fv_f * f) - target
    if g_hi <= 0.0:
        return E_max
    lo, hi, g_lo = 0.0, E_max, -target
    if E_prev < E_max:
        a = max(0.0, E_prev - 0.02)
        b = min(E_max, E_prev + 0.02)
        _activate(a, threshold, f_peak, h_peak, gain, fS, f_min, f_half, K, A)
        s, f = _strength(A, w, fF, fM, slow)
        g_a = fl * (fv_s * s + fv_f * f) - target
        _activate(b, threshold, f_peak, h_peak, gain, fS, f_min, f_half, K, A)
        s, f = _strength(A, w, fF, fM, slow)
        g_b = fl * (fv_s * s + fv_f * f) - target
        if g_a <= 0.0 and g_b >= 0.0:
            lo, hi, g_lo, g_hi = a, b, g_a, g_b
    side = 0
    E = hi
    for _ in range(40):
        E = (lo * g_hi - hi * g_lo) / (g_hi - g_lo)
        _activate(E, threshold, f_peak, h_peak, gain, fS, f_min, f_half, K, A)
        s, f = _strength(A, w, fF, fM, slow)
        g = fl * (fv_s * s + fv_f * f) - target
        if abs(g) < 1e-5 * target or hi - lo < 1e-7:
            break
        if g < 0.0:
            lo, g_lo = E, g
            if side == -1:
                g_hi *= 0.5
            side = -1
        else:
            hi, g_hi = E, g
            if side == 1:
                g_lo *= 0.5
            side = 1
    return E


@njit(cache=True)
def _simulate(par, y, w, slow, threshold, f_peak, h_peak, gain, k, top, W, L, fF, fM, fS, phi, max_reps, lower_last,
              rows):
    (k_fat, theta, kappa_S, tau_F, tau_M, c_H, beta, eta, tau_Phi, T_F, slow_ratio, tau_S, cost_lowering, b0, b1, b2,
     lift_time, lower_speed, hold_top, hold_bottom, inertia, l_bottom, l_top, k_s, k_f, vm_s, vm_f, plateau, passive,
     f_min, f_half, K, dt) = par
    BOTTOM, UP, TOP, DOWN = 0, 1, 2, 3
    n = y.shape[0]
    span = l_bottom - l_top
    v_set = 1.0 / lift_time if lift_time > 0.0 else 0.0

    def resistance(x):
        return b0 + b1 * x + (b2 * np.sin(np.pi * x) if b2 != 0.0 else 0.0)

    y_all = 0.0
    for i in range(n):
        y_all += y[i]
    y_top = 0.0
    for j in range(top.shape[0]):
        y_top += y[top[j]]
    A = np.zeros(n)
    cur = np.zeros(rows.shape[1])
    x = v = t = t_phase = 0.0
    phase = BOTTOM if hold_bottom > 0.0 else UP
    reps = n_rows = 0
    last = False
    on_pace = True
    E_prev = 0.5
    while t < 900.0:
        fatigue = 0.0
        for i in range(n):
            fatigue += y[i] * (fF[i] + fM[i])
        fatigue /= y_all
        E_max = max(0.0, 1.0 - beta * fatigue - eta * phi[0])
        paced = False
        if phase == UP:
            if t_phase == 0.0:                                   # can the bar leave the bottom at all?
                _activate(E_max, threshold, f_peak, h_peak, gain, fS, f_min, f_half, K, A)
                s, f = _strength(A, w, fF, fM, slow)
                fl = np.exp(-(l_bottom - 1.0) ** 2 / 0.45)
                fp = passive * (l_bottom - 1.0) ** 2 if l_bottom > 1.0 else 0.0
                if fl * (s + f) + fp * W <= L * resistance(0.0):
                    cur[FAILED] = 1.0
                    rows[n_rows] = cur
                    n_rows += 1
                    break
                on_pace = True
            if lift_time > 0.0 and on_pace:                      # controlled lift: least drive that keeps the pace
                x_mid = x + 0.5 * v_set * dt
                l = l_bottom - span * x_mid
                fl = np.exp(-(l - 1.0) ** 2 / 0.45)
                fp = passive * (l - 1.0) ** 2 if l > 1.0 else 0.0
                v_fiber = span * v_set
                fv_s = _fV(v_fiber, vm_s, k_s, plateau)
                fv_f = _fV(v_fiber, vm_f, k_f, plateau)
                target = L * resistance(x_mid) - fp * W
                _activate(E_max, threshold, f_peak, h_peak, gain, fS, f_min, f_half, K, A)
                s, f = _strength(A, w, fF, fM, slow)
                if fl * (fv_s * s + fv_f * f) >= target:
                    paced = True
                    E = _drive_for(target, fl, fv_s, fv_f, E_max, E_prev, threshold, f_peak, h_peak, gain, fS, fF, fM,
                                   w, slow, f_min, f_half, K, A)
                    E_prev = E
                    v_new = v_set
                    x_new = x + v_set * dt
                else:
                    on_pace = False
            if not paced:                                        # full effort: Newton's law, midpoint step
                E = E_max
                _activate(E, threshold, f_peak, h_peak, gain, fS, f_min, f_half, K, A)
                s, f = _strength(A, w, fF, fM, slow)
                l = l_bottom - span * x
                fl = np.exp(-(l - 1.0) ** 2 / 0.45)
                fp = passive * (l - 1.0) ** 2 if l > 1.0 else 0.0
                vf = span * v
                F = fl * (_fV(vf, vm_s, k_s, plateau) * s + _fV(vf, vm_f, k_f, plateau) * f) + fp * W
                a = (F - L * resistance(x)) / (inertia * L)
                v_mid = v + 0.5 * a * dt
                x_mid = x + 0.5 * v * dt
                l = l_bottom - span * x_mid
                fl = np.exp(-(l - 1.0) ** 2 / 0.45)
                fp = passive * (l - 1.0) ** 2 if l > 1.0 else 0.0
                v_fiber = span * v_mid
                F = fl * (_fV(v_fiber, vm_s, k_s, plateau) * s + _fV(v_fiber, vm_f, k_f, plateau) * f) + fp * W
                a = (F - L * resistance(x_mid)) / (inertia * L)
                v_new = v + a * dt
                x_new = x + v_mid * dt
                if lift_time > 0.0 and v_new >= v_set:
                    v_new = v_set
                    on_pace = True
        else:                                                    # lowering or holding: force equals the load
            v_bar = -lower_speed / span if phase == DOWN else 0.0
            v_fiber = -lower_speed if phase == DOWN else 0.0
            x_mid = x + 0.5 * v_bar * dt
            l = l_bottom - span * x_mid
            fl = np.exp(-(l - 1.0) ** 2 / 0.45)
            fp = passive * (l - 1.0) ** 2 if l > 1.0 else 0.0
            E = _drive_for(L * resistance(x_mid) - fp * W, fl, _fV(v_fiber, vm_s, k_s, plateau),
                           _fV(v_fiber, vm_f, k_f, plateau), E_max, E_prev, threshold, f_peak, h_peak, gain, fS, fF,
                           fM, w, slow, f_min, f_half, K, A)
            E_prev = E
            v_new = v_bar
            x_new = x + v_bar * dt

        # tension on the ten largest units
        fv_s = _fV(v_fiber, vm_s, k_s, plateau)
        fv_f = _fV(v_fiber, vm_f, k_f, plateau)
        tension = 0.0
        for j in range(top.shape[0]):
            i = top[j]
            tension += y[i] * (1.0 - fF[i] - fM[i]) * A[i] * fl * fv_f
        tension /= y_top
        if phase == UP:
            s, f = _strength(A, w, fF, fM, slow)
            cur[T_LIFT] += dt
            cur[DOSE_LIFT] += dt * tension
            cur[MEAN_LIFT] += dt * fl * (fv_s * s + fv_f * f) / W
        elif phase == DOWN:
            cur[T_LOWER] += dt
            cur[DOSE_LOWER] += dt * tension
        else:
            cur[T_HOLD] += dt
            cur[DOSE_HOLD] += dt * tension

        # fatigue: cost of activity, higher in shortening; no recovery while the muscle works
        if v_fiber > 0.0:
            cost_s = 1.0 + c_H * (fv_s + k_s) * v_fiber / vm_s
            cost_f = 1.0 + c_H * (fv_f + k_f) * v_fiber / vm_f
        elif v_fiber < 0.0:
            cost_s = cost_f = cost_lowering
        else:
            cost_s = cost_f = 1.0
        for i in range(n):
            rate = k[i] * A[i] * (cost_s if slow[i] == 1 else cost_f)
            fF[i] += theta * rate * dt
            fM[i] += (1.0 - theta) * rate * dt
            fS[i] += kappa_S * rate * (fF[i] + fM[i]) * dt
            if fF[i] + fM[i] > 1.0:
                scale = 1.0 / (fF[i] + fM[i])
                fF[i] *= scale
                fM[i] *= scale
            if fS[i] > 1.0:
                fS[i] = 1.0
        phi[0] += (E - phi[0] / tau_Phi) * dt
        x = x_new
        v = v_new
        t += dt
        t_phase += dt

        # what comes next
        if phase == BOTTOM:
            if t_phase >= hold_bottom - 1e-9:
                phase, t_phase, v = UP, 0.0, 0.0
        elif phase == UP:
            if (not paced) and (v <= 0.0 or t_phase > T_F):
                cur[FAILED] = 1.0
                cur[X_FAIL] = x
                rows[n_rows] = cur
                n_rows += 1
                break
            if x >= 1.0:
                reps += 1
                x, v, t_phase, E_prev = 1.0, 0.0, 0.0, 0.5
                if max_reps > 0 and reps >= max_reps:
                    if not lower_last:
                        rows[n_rows] = cur
                        n_rows += 1
                        break
                    last = True
                phase = TOP if hold_top > 0.0 else DOWN
        elif phase == TOP:
            if t_phase >= hold_top - 1e-9:
                phase, t_phase = DOWN, 0.0
        elif x <= 0.0:
            rows[n_rows] = cur
            n_rows += 1
            if last or n_rows >= rows.shape[0] - 1:
                break
            cur[:] = 0.0
            x, v, t_phase, E_prev = 0.0, 0.0, 0.0, 0.5
            phase = BOTTOM if hold_bottom > 0.0 else UP
    return n_rows, reps, t
