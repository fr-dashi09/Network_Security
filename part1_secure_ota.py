import numpy as np
from dataclasses import dataclass


@dataclass
class OTAConfig:
    # Network
    num_clients: int = 5
    irs_elements: int = 16
    payload_dim: int = 20
    num_rounds: int = 50

    # Alternating optimization
    alt_iters: int = 8
    phase_candidates: tuple = (0.0, np.pi / 2, np.pi, 3 * np.pi / 2)

    # Power / noise
    p_max: float = 5.0
    noise_var_bob: float = 1e-2
    noise_var_eve: float = 5e-2   # weaker Eve than before

    # DT / delay
    use_dt: bool = True
    tau: float = 0.05
    dt_base_error: float = 0.05   

    # Secrecy
    secrecy_rate_target: float = 0.1
    gamma_sec: float = 0.5        # tighter leakage threshold
    eve_mc_samples: int = 80

    # Time / mobility
    total_time_steps: int = 200
    trajectory_radius: float = 10.0  # IRS closer to server

    # Payload
    payload_std: float = 1.0

    # Debug
    verbose_rounds: bool = True

    seed: int = 42


def set_seed(seed: int):
    np.random.seed(seed)


def complex_gaussian(shape, std=1.0):
    real = np.random.normal(0, std / np.sqrt(2), shape)
    imag = np.random.normal(0, std / np.sqrt(2), shape)
    return real + 1j * imag


def capacity_from_snr(snr: float) -> float:
    return np.log2(1.0 + max(0.0, snr))


class UpgradedSecureOTASimulator:
    def __init__(self, cfg: OTAConfig):
        self.cfg = cfg
        self.t_index = 0

    # Payloads
    def generate_payloads(self):
        return np.random.normal(
            0.0,
            self.cfg.payload_std,
            size=(self.cfg.num_clients, self.cfg.payload_dim)
        )

    # Mobility
    def uav_position(self, t: int):
        angle = 2 * np.pi * (t % self.cfg.total_time_steps) / self.cfg.total_time_steps
        x = self.cfg.trajectory_radius * np.cos(angle)
        y = self.cfg.trajectory_radius * np.sin(angle)
        z = 12.0
        return np.array([x, y, z], dtype=float)

    def path_loss(self, d, alpha=2.2):
        return 1.0 / ((d + 1e-6) ** alpha)

    # Legitimate channels
    def generate_legitimate_channels(self, t: int):
        K = self.cfg.num_clients
        N = self.cfg.irs_elements

        client_xy = np.random.uniform(-20, 20, size=(K, 2))
        client_pos = np.concatenate([client_xy, np.zeros((K, 1))], axis=1)

        server_pos = np.array([0.0, 0.0, 0.0])
        irs_pos = self.uav_position(t)

        # IRS -> server slightly stronger than before
        d_is = np.linalg.norm(irs_pos - server_pos)
        pl_is = self.path_loss(d_is, alpha=1.8)
        G = 1.8 * np.sqrt(pl_is) * complex_gaussian((N,), std=1.0)

        h_d = np.zeros(K, dtype=np.complex128)
        h_r = np.zeros((K, N), dtype=np.complex128)

        for k in range(K):
            d_ds = np.linalg.norm(client_pos[k] - server_pos)
            pl_ds = self.path_loss(d_ds, alpha=2.3)
            h_d[k] = 0.8 * np.sqrt(pl_ds) * complex_gaussian((), std=1.0)

            d_ci = np.linalg.norm(client_pos[k] - irs_pos)
            pl_ci = self.path_loss(d_ci, alpha=2.0)
            h_r[k] = 1.5 * np.sqrt(pl_ci) * complex_gaussian((N,), std=1.0)

        return h_d, h_r, G

    def effective_legitimate_channels(self, h_d, h_r, G, v):
        K = self.cfg.num_clients
        h_eff = np.zeros(K, dtype=np.complex128)
        for k in range(K):
            h_eff[k] = h_d[k] + np.sum(G * h_r[k] * v)
        return h_eff

    # DT model
    def dt_error_std_from_tau(self):
        return self.cfg.dt_base_error * (1.0 + 3.0 * self.cfg.tau)

    def generate_dt_prediction(self, h_true):
        if not self.cfg.use_dt:
            return h_true.copy(), np.zeros_like(h_true)

        err_std = self.dt_error_std_from_tau()
        e_dt = complex_gaussian(h_true.shape, std=err_std)
        h_hat = h_true - e_dt
        return h_hat, e_dt

    # Statistical Eve model
    def generate_eve_statistics(self, h_r):
        K = self.cfg.num_clients
        N = self.cfg.irs_elements

        # Weaker Eve than before
        mu_d = complex_gaussian((K,), std=0.05)
        mu_g = complex_gaussian((N,), std=0.05)

        std_d = 0.25
        std_g = 0.25

        return {
            "mu_d": mu_d,
            "mu_g": mu_g,
            "std_d": std_d,
            "std_g": std_g,
            "h_r_template": 0.8 * h_r.copy(),  # weaker reflected Eve path
        }

    def sample_eve_effective_channels(self, eve_stats, v, num_samples):
        K = self.cfg.num_clients
        N = self.cfg.irs_elements

        mu_d = eve_stats["mu_d"]
        mu_g = eve_stats["mu_g"]
        std_d = eve_stats["std_d"]
        std_g = eve_stats["std_g"]
        h_r = eve_stats["h_r_template"]

        out = np.zeros((num_samples, K), dtype=np.complex128)

        for m in range(num_samples):
            h_ed = mu_d + complex_gaussian((K,), std=std_d)
            G_e = mu_g + complex_gaussian((N,), std=std_g)

            for k in range(K):
                out[m, k] = h_ed[k] + np.sum(G_e * h_r[k] * v)

        return out

    # Optimization
    def choose_precoders(self, h_hat, payloads):
        K = self.cfg.num_clients
        b = np.zeros(K, dtype=np.complex128)

        for k in range(K):
            denom = h_hat[k] if np.abs(h_hat[k]) > 1e-8 else (1e-8 + 0j)

            # regularized inversion
            b[k] = np.conj(denom) / (np.abs(denom) ** 2 + 0.05)

            tx_power = (np.abs(b[k]) ** 2) * np.linalg.norm(payloads[k]) ** 2
            if tx_power > self.cfg.p_max:
                scale = np.sqrt(self.cfg.p_max / (tx_power + 1e-12))
                b[k] *= scale

        return b

    def choose_eta(self, h_hat, b):
        eta = np.mean(np.abs(h_hat * b))
        return max(float(np.real(eta)), 0.1)

    def estimate_leakage_mc(self, eve_stats, v, b):
        h_e_samples = self.sample_eve_effective_channels(
            eve_stats, v, self.cfg.eve_mc_samples
        )
        vals = np.zeros(self.cfg.eve_mc_samples, dtype=float)

        for m in range(self.cfg.eve_mc_samples):
            vals[m] = np.abs(np.sum(h_e_samples[m] * b)) ** 2

        return float(np.mean(vals))

    def optimize_v_discrete(self, h_d, h_r, G, eve_stats, payloads, b, v_init):
        K = self.cfg.num_clients
        N = self.cfg.irs_elements
        candidates = self.cfg.phase_candidates
        v = v_init.copy()

        payload_weights = np.array([np.linalg.norm(payloads[k]) for k in range(K)])

        for _ in range(self.cfg.alt_iters):
            for n in range(N):
                best_score = -1e18
                best_val = v[n]

                for theta in candidates:
                    v_try = v.copy()
                    v_try[n] = np.exp(1j * theta)

                    h_try = self.effective_legitimate_channels(h_d, h_r, G, v_try)

                    legit_score = 0.0
                    for k in range(K):
                        legit_score += payload_weights[k] * np.abs(h_try[k] * b[k])

                    leakage = self.estimate_leakage_mc(eve_stats, v_try, b)

                    # much stronger Bob-vs-Eve objective
                    score = 1.5 * legit_score - 1.0 * leakage

                    if leakage > self.cfg.gamma_sec:
                        score -= 10.0 * (leakage - self.cfg.gamma_sec)

                    if score > best_score:
                        best_score = score
                        best_val = np.exp(1j * theta)

                v[n] = best_val

        return v

    def alternating_optimize(self, h_d, h_r, G, eve_stats, payloads):
        N = self.cfg.irs_elements
        candidates = self.cfg.phase_candidates

        init_phases = np.random.choice(candidates, size=N)
        v = np.exp(1j * init_phases)

        for _ in range(self.cfg.alt_iters):
            h_true = self.effective_legitimate_channels(h_d, h_r, G, v)
            h_hat, _ = self.generate_dt_prediction(h_true)

            b = self.choose_precoders(h_hat, payloads)
            eta = self.choose_eta(h_hat, b)

            v = self.optimize_v_discrete(h_d, h_r, G, eve_stats, payloads, b, v)

        h_true = self.effective_legitimate_channels(h_d, h_r, G, v)
        h_hat, e_dt = self.generate_dt_prediction(h_true)
        b = self.choose_precoders(h_hat, payloads)
        eta = self.choose_eta(h_hat, b)

        return v, b, eta, h_true, h_hat, e_dt

    # OTA aggregation and metrics
    def aggregate_at_bob(self, h_true, b, payloads, eta):
        d = self.cfg.payload_dim
        noise = np.sqrt(self.cfg.noise_var_bob / 2) * (
            np.random.randn(d) + 1j * np.random.randn(d)
        )

        y = np.zeros(d, dtype=np.complex128)
        for k in range(self.cfg.num_clients):
            y += h_true[k] * b[k] * payloads[k]
        y += noise

        s_hat = np.real(y / eta)
        return y, s_hat

    def bob_capacity(self, h_true, b, payloads):
        d = self.cfg.payload_dim
        comps = np.array([
            np.sum(h_true * b * payloads[:, j]) for j in range(d)
        ])
        power = np.mean(np.abs(comps) ** 2)
        snr = power / self.cfg.noise_var_bob
        return float(capacity_from_snr(float(np.real(snr))))

    def eve_capacity_from_stats(self, eve_stats, v, b, payloads):
        d = self.cfg.payload_dim
        samples = self.sample_eve_effective_channels(
            eve_stats, v, self.cfg.eve_mc_samples
        )

        caps = []
        for m in range(self.cfg.eve_mc_samples):
            comps = np.array([
                np.sum(samples[m] * b * payloads[:, j]) for j in range(d)
            ])
            power = np.mean(np.abs(comps) ** 2)
            snr = power / self.cfg.noise_var_eve
            caps.append(capacity_from_snr(float(np.real(snr))))
        return float(np.mean(caps))

    def compute_round_metrics(self):
        payloads = self.generate_payloads()
        ideal_sum = payloads.sum(axis=0)

        h_d, h_r, G = self.generate_legitimate_channels(self.t_index)
        eve_stats = self.generate_eve_statistics(h_r)

        v, b, eta, h_true, h_hat, e_dt = self.alternating_optimize(
            h_d, h_r, G, eve_stats, payloads
        )

        _, s_hat = self.aggregate_at_bob(h_true, b, payloads, eta)

        aggregation_mse = float(np.mean((ideal_sum - s_hat) ** 2))

        c_b = self.bob_capacity(h_true, b, payloads)
        c_e = self.eve_capacity_from_stats(eve_stats, v, b, payloads)
        c_s = max(0.0, c_b - c_e)

        outage = float(c_s < self.cfg.secrecy_rate_target)
        spsc = float(c_s > 0.0)

        tx_powers = np.array([
            (np.abs(b[k]) ** 2) * np.linalg.norm(payloads[k]) ** 2
            for k in range(self.cfg.num_clients)
        ])

        leakage_power = self.estimate_leakage_mc(eve_stats, v, b)
        leakage_ok = float(leakage_power <= self.cfg.gamma_sec)

        phase_angles = np.angle(v) % (2 * np.pi)

        self.t_index += 1

        return {
            "aggregation_mse": aggregation_mse,
            "bob_capacity": c_b,
            "eve_capacity": c_e,
            "secrecy_capacity": c_s,
            "secrecy_outage": outage,
            "spsc": spsc,
            "avg_tx_power": float(np.mean(tx_powers)),
            "max_tx_power": float(np.max(tx_powers)),
            "leakage_power": leakage_power,
            "leakage_ok": leakage_ok,
            "eta": float(eta),
            "avg_dt_error_norm": float(np.mean(np.abs(e_dt))),
            "mean_phase_angle": float(np.mean(phase_angles)),
        }

    def run(self):
        history = []

        for rnd in range(self.cfg.num_rounds):
            row = self.compute_round_metrics()
            row["round"] = rnd + 1
            history.append(row)

            if self.cfg.verbose_rounds:
                print(
                    f"Round {rnd+1:2d} | "
                    f"MSE={row['aggregation_mse']:.4f} | "
                    f"Bob={row['bob_capacity']:.4f} | "
                    f"Eve={row['eve_capacity']:.4f} | "
                    f"Sec={row['secrecy_capacity']:.4f} | "
                    f"Leak={row['leakage_power']:.4f}"
                )

        return history


def summarize(history):
    keys = [
        "aggregation_mse",
        "bob_capacity",
        "eve_capacity",
        "secrecy_capacity",
        "secrecy_outage",
        "spsc",
        "avg_tx_power",
        "max_tx_power",
        "leakage_power",
        "leakage_ok",
        "eta",
        "avg_dt_error_norm",
        "mean_phase_angle",
    ]
    out = {}
    for k in keys:
        vals = np.array([h[k] for h in history], dtype=float)
        out[k] = float(np.mean(vals))
    return out


def print_summary(title, summary):
    print("\n" + "=" * 65)
    print(title)
    print("=" * 65)
    for k, v in summary.items():
        print(f"{k:22s}: {v:.6f}")


if __name__ == "__main__":
    cfg = OTAConfig(
        num_clients=5,
        irs_elements=16,
        payload_dim=20,
        num_rounds=30,
        alt_iters=6,
        p_max=5.0,
        noise_var_bob=1e-2,
        noise_var_eve=5e-2,
        use_dt=True,
        tau=0.05,
        dt_base_error=0.05,
        gamma_sec=0.5,
        eve_mc_samples=80,
        trajectory_radius=10.0,
        verbose_rounds=True,
        seed=42,
    )

    print("Running ...")
    set_seed(cfg.seed)
    sim = UpgradedSecureOTASimulator(cfg)
    history = sim.run()
    summary = summarize(history)
    print_summary("SUMMARY", summary)
    print("\nFinished.")