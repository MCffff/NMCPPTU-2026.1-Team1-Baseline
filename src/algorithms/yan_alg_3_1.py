"""Algorithm 3.1"""

import math
import time
import numpy as np

from src.algorithms.base_solver import SolverResult
from src.problems.base_vip import Problem
from src.utils.projections import P_Tk, checked_vector


class YanAlg31:

    def __init__(self, problem: Problem, config: dict) -> None:
        self.problem = problem
        self.config = config

        self.shape = checked_vector(self.problem.x0).shape
        self.dim = int(self.shape[0])

        required_keys = [
            "theta0",
            "tau",
            "l",
            "mu",
            "gamma_F",
            "f_contraction",
            "rho_a",
            "rho_b",
            "tol",
            "max_iter",
        ]
        missing = [key for key in required_keys if config.get(key) is None]
        if missing:
            raise ValueError(f"Thiếu giá trị cấu hình trong yan_3_1.yaml cho các tham số: {missing}")

        self.theta0 = float(config["theta0"])
        self.tau = float(config["tau"])
        self.l = float(config["l"])
        self.mu = float(config["mu"])
        self.gamma_F = float(config["gamma_F"])
        self.rho_contraction = float(config["f_contraction"])
        self.rho_a = float(config["rho_a"])
        self.rho_b = float(config["rho_b"])
        self.tol = float(config["tol"])
        self.max_iter = int(config["max_iter"])

        self.use_inertia = bool(config.get("use_inertia", True))
        self.theta_inertial = float(config.get("theta_inertial") or 0.0)
        self.inertial_exponent = float(config.get("inertial_exponent") or 1.1)
        self.step_size_mode = config.get("step_size_mode") or "combined"
        self.max_linesearch_steps = int(config.get("max_linesearch_steps") or 50)
        self.stopping_criterion = config.get("stopping_criterion") or "error_l2"

        self._validate_parameters()
        self._build_viscosity_operators()

    def _validate_parameters(self) -> None:
        if self.theta0 <= 0.0 or self.tau <= 0.0:
            raise ValueError("Yêu cầu theta0 > 0 và tau > 0.")
        if not (0.0 < self.l < 1.0):
            raise ValueError("Yêu cầu l thuộc (0, 1).")
        if not (0.0 < self.mu < 1.0):
            raise ValueError("Yêu cầu mu thuộc (0, 1).")
        if not (0.0 <= self.rho_contraction < 1.0):
            raise ValueError("Yêu cầu f_contraction thuộc [0, 1).")
        if self.max_iter < 0 or self.tol <= 0.0:
            raise ValueError("Yêu cầu max_iter >= 0 và tol > 0.")
        if self.step_size_mode not in {"combined", "adaptive_only", "linesearch_only"}:
            raise ValueError(f"step_size_mode không hợp lệ: {self.step_size_mode}")
        if self.stopping_criterion not in {"error_l2", "residual"}:
            raise ValueError(f"stopping_criterion không hợp lệ: {self.stopping_criterion}")

    def _build_viscosity_operators(self) -> None:
        n = self.dim
        f_type = self.config.get("F_type") or "identity"

        if f_type == "identity":
            self._G_F = None
            self._v_F = None
            self.beta = 1.0
            self.L2 = 1.0
        elif f_type == "affine":
            seed = int(self.config.get("F_seed") or 42)
            rng = np.random.default_rng(seed)
            H = rng.uniform(-1.0, 1.0, size=(n, n))
            A_raw = rng.uniform(-1.0, 1.0, size=(n, n))
            S = 0.5 * (A_raw - A_raw.T)
            K = np.diag(rng.uniform(0.1, 1.0, size=n))
            self._G_F = H @ H.T + S + K
            self._v_F = rng.uniform(-1.0, 1.0, size=n)

            sym_part = 0.5 * (self._G_F + self._G_F.T)
            self.beta = float(np.min(np.linalg.eigvalsh(sym_part)))
            self.L2 = float(np.linalg.norm(self._G_F, ord=2))
        else:
            raise ValueError(f"F_type không hợp lệ: {f_type}")

        self.gamma = self.gamma_F * self.beta / (self.L2 ** 2)
        if not (0.0 < self.gamma < 2.0 * self.beta / (self.L2 ** 2)):
            raise ValueError("Tham số gamma vi phạm điều kiện 0 < gamma < 2*beta / L2^2.")

        eta = 1.0 - math.sqrt(1.0 - self.gamma * (2.0 * self.beta - self.gamma * (self.L2 ** 2)))
        if eta <= self.rho_contraction:
            raise ValueError(
                f"Vi phạm Assumption 3.2: eta ({eta:.6f}) phải lớn hơn f_contraction ({self.rho_contraction:.6f})."
            )

    def _f(self, x: np.ndarray) -> np.ndarray:
        return self.rho_contraction * x

    def _F(self, x: np.ndarray) -> np.ndarray:
        if self._G_F is None:
            return x
        return self._G_F @ x + self._v_F

    def _rho_k(self, k: int) -> float:
        return 1.0 / (self.rho_a * k + self.rho_b)

    def _compute_t_k(self, x_curr: np.ndarray, x_prev: np.ndarray, rho_k: float) -> float:
        if not self.use_inertia or self.theta_inertial <= 0.0:
            return 0.0
        diff_norm = float(np.linalg.norm(x_curr - x_prev))
        if diff_norm <= 1e-15:
            return 0.0
        return min(self.theta_inertial, (rho_k ** self.inertial_exponent) / diff_norm)

    def _update_step_size(
        self,
        theta_k: float,
        w_k: np.ndarray,
        y_k: np.ndarray,
        z_k: np.ndarray,
        G_wk: np.ndarray,
        G_yk: np.ndarray,
    ) -> float:
        inner_prod = float(np.dot(G_wk - G_yk, z_k - y_k))
        rhs_norm_sq = float(np.dot(w_k - y_k, w_k - y_k) + np.dot(z_k - y_k, z_k - y_k))

        # Eq. (3): Thành phần tự thích nghi \theta_{k+1}^{(1)}
        if inner_prod > 1e-15:
            theta_1 = min(self.mu * rhs_norm_sq / (2.0 * inner_prod), theta_k)
        else:
            theta_1 = theta_k

        # Eq. (4): Thành phần linesearch \theta_{k+1}^{(2)}
        if inner_prod <= 0.0:
            theta_tilde_2 = self.tau
        else:
            theta_tilde_2 = self.tau
            target = self.mu * rhs_norm_sq
            for _ in range(self.max_linesearch_steps):
                if 2.0 * theta_tilde_2 * inner_prod <= target:
                    break
                theta_tilde_2 *= self.l
        theta_2 = min(theta_tilde_2, theta_k)

        if self.step_size_mode == "adaptive_only":
            return theta_1
        if self.step_size_mode == "linesearch_only":
            return theta_2
        return min(theta_1, theta_2)

    def _compute_error_l2(self, x: np.ndarray) -> float:
        if self.problem.x_star is None:
            return float("nan")
        x_star = checked_vector(self.problem.x_star, self.shape)
        return float(np.linalg.norm(x - x_star))

    def solve(
        self,
        x0: np.ndarray | None = None,
        x1: np.ndarray | None = None,
        tol: float | None = None,
        max_iter: int | None = None,
    ) -> SolverResult:
        t_start = time.perf_counter()
        active_tol = self.tol if tol is None else float(tol)
        active_max_iter = self.max_iter if max_iter is None else int(max_iter)

        operator_calls = 0
        projection_calls = 0

        # Step 0: Chọn x_0, x_1 \in U
        raw_x0 = self.problem.x0 if x0 is None else x0
        x_prev = checked_vector(raw_x0, self.shape).copy()
        if self.problem.feasible.violation(x_prev) > 0.0:
            x_prev = self.problem.feasible.project(x_prev)
            projection_calls += 1

        if x1 is None:
            x_curr = x_prev.copy()
        else:
            x_curr = checked_vector(x1, self.shape).copy()
            if self.problem.feasible.violation(x_curr) > 0.0:
                x_curr = self.problem.feasible.project(x_curr)
                projection_calls += 1

        theta_k = self.theta0
        err_0 = self._compute_error_l2(x_curr)

        res_0 = float(
            np.linalg.norm(
                self.problem.feasible.project(x_curr - theta_k * self.problem.operator(x_curr)) - x_curr
            )
        )
        history: list[dict[str, Any]] = [
            {
                "iteration": 0,
                "error_l2": err_0,
                "residual": res_0,
                "theta": float(theta_k),
                "elapsed_wall_s": 0.0,
            }
        ]

        status = "max_iter"
        stop_reason = f"reached max_iter={active_max_iter}"

        if self.stopping_criterion == "error_l2" and err_0 <= active_tol:
            status = "converged"
            stop_reason = f"error_l2 <= {active_tol} at initialization"
        else:
            for k in range(1, active_max_iter + 1):
                rho_k = self._rho_k(k)

                # Step 1: Ngoại suy quán tính & chiếu thứ nhất lên tập ràng buộc
                t_k = self._compute_t_k(x_curr, x_prev, rho_k)
                w_k = x_curr + t_k * (x_curr - x_prev)
                G_wk = self.problem.operator(w_k)
                operator_calls += 1

                y_k = self.problem.feasible.project(w_k - theta_k * G_wk)
                projection_calls += 1

                residual = float(np.linalg.norm(y_k - w_k))
                if residual <= 1e-15:
                    x_curr = y_k
                    err_k = self._compute_error_l2(x_curr)
                    history.append(
                        {
                            "iteration": k,
                            "error_l2": err_k,
                            "residual": residual,
                            "theta": float(theta_k),
                            "elapsed_wall_s": time.perf_counter() - t_start,
                        }
                    )
                    status = "converged"
                    stop_reason = "y_k == w_k (exact VIP solution)"
                    break

                # Step 2: Chiếu lên nửa không gian T_k
                G_yk = self.problem.operator(y_k)
                operator_calls += 1

                z_k = P_Tk(
                    point=w_k - theta_k * G_yk,
                    w_k=w_k,
                    y_k=y_k,
                    G_wk=G_wk,
                    theta_k=theta_k,
                )
                projection_calls += 1

                # Step 3: Cập nhật Viscosity & bước nhảy \theta_{k+1}
                x_next = rho_k * self._f(x_curr) + z_k - rho_k * self.gamma * self._F(z_k)
                if not np.isfinite(x_next).all():
                    status = "diverged"
                    stop_reason = f"nonfinite iterate at iter={k}"
                    break

                theta_k = self._update_step_size(theta_k, w_k, y_k, z_k, G_wk, G_yk)
                x_prev, x_curr = x_curr, x_next

                err_k = self._compute_error_l2(x_curr)
                history.append(
                    {
                        "iteration": k,
                        "error_l2": err_k,
                        "residual": residual,
                        "theta": float(theta_k),
                        "elapsed_wall_s": time.perf_counter() - t_start,
                    }
                )

                if self.stopping_criterion == "error_l2" and err_k <= active_tol:
                    status = "converged"
                    stop_reason = f"error_l2 <= {active_tol}"
                    break
                if self.stopping_criterion == "residual" and residual <= active_tol:
                    status = "converged"
                    stop_reason = f"residual <= {active_tol}"
                    break

        elapsed_wall_s = time.perf_counter() - t_start
        final_violation = float(self.problem.feasible.violation(x_curr))

        return SolverResult(
            x_final=x_curr,
            status=status,
            stop_reason=stop_reason,
            history=history,
            elapsed_wall_s=elapsed_wall_s,
            operator_calls=operator_calls,
            projection_calls=projection_calls,
            final_violation=final_violation,
        )


def solve_yan_3_1(
    problem: Problem,
    config: dict,
    x0: np.ndarray | None = None,
    x1: np.ndarray | None = None,
    tol: float | None = None,
    max_iter: int | None = None,
) -> SolverResult:
    return YanAlg31(problem=problem, config=config).solve(x0=x0, x1=x1, tol=tol, max_iter=max_iter)