import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass, replace


@dataclass
class CombinedConfig:
    # FL
    num_clients: int = 5
    train_size_per_client: int = 200
    test_size: int = 300
    input_dim: int = 10
    num_rounds: int = 30
    learning_rate: float = 0.05
    compression_ratio: float = 0.5

    # OTA / IRS / Security
    irs_elements: int = 16
    alt_iters: int = 6
    phase_candidates: tuple = (0.0, np.pi / 2, np.pi, 3 * np.pi / 2)

    p_max: float = 5.0
    noise_var_bob: float = 1e-2
    noise_var_eve: float = 5e-2

    use_dt: bool = True
    tau: float = 0.05
    dt_base_error: float = 0.05

    secrecy_rate_target: float = 0.1
    gamma_sec: float = 0.5
    eve_mc_samples: int = 80

    total_time_steps: int = 200
    trajectory_radius: float = 10.0

    verbose_rounds: bool = False
    seed: int = 42


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


# FL MODEL + DATA

class LogisticModel(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)


def generate_synthetic_data(num_clients, train_size_per_client, test_size, input_dim):
    true_w = torch.randn(input_dim, 1) * 0.8
    true_b = torch.randn(1) * 0.3

    clients = []
    for _ in range(num_clients):
        X = torch.randn(train_size_per_client, input_dim)
        logits = X @ true_w + true_b + 0.3 * torch.randn(train_size_per_client, 1)
        y = (torch.sigmoid(logits) > 0.5).float()
        clients.append((X, y))

    X_test = torch.randn(test_size, input_dim)
    logits_test = X_test @ true_w + true_b + 0.3 * torch.randn(test_size, 1)
    y_test = (torch.sigmoid(logits_test) > 0.5).float()

    return clients, X_test, y_test


def get_model_vector(model: nn.Module) -> torch.Tensor:
    return torch.cat([p.data.view(-1) for p in model.parameters()])


def set_model_vector(model: nn.Module, vec: torch.Tensor):
    pointer = 0
    for p in model.parameters():
        numel = p.numel()
        p.data = vec[pointer:pointer + numel].view_as(p).clone()
        pointer += numel


def get_gradient_vector(model: nn.Module) -> torch.Tensor:
    grads = []
    for p in model.parameters():
        grads.append(p.grad.view(-1))
    return torch.cat(grads)


def topk_compress(vec: np.ndarray, ratio: float) -> np.ndarray:
    if ratio >= 1.0:
        return vec.copy()

    k = max(1, int(len(vec) * ratio))
    idx = np.argsort(np.abs(vec))[-k:]
    out = np.zeros_like(vec)
    out[idx] = vec[idx]
    return out


def evaluate(model: nn.Module, X_test: torch.Tensor, y_test: torch.Tensor):
    model.eval()
    with torch.no_grad():
        logits = model(X_test)
        loss = nn.BCEWithLogitsLoss()(logits, y_test).item()
        probs = torch.sigmoid(logits)
        preds = (probs > 0.5).float()
        acc = (preds == y_test).float().mean().item()
    return loss, acc


# OTA / IRS / SECURITY HELPERS

def complex_gaussian(shape, std=1.0):
    real = np.random.normal(0, std / np.sqrt(2), shape)
    imag = np.random.normal(0, std / np.sqrt(2), shape)
    return real + 1j * imag


def capacity_from_snr(snr: float) -> float:
    return np.log2(1.0 + max(0.0, snr))


class UpgradedOTAAggregator:
    def __init__(self, cfg: CombinedConfig):
        self.cfg = cfg
        self.t_index = 0

    def uav_position(self, t: int):
        angle = 2 * np.pi * (t % self.cfg.total_time_steps) / self.cfg.total_time_steps
        x = self.cfg.trajectory_radius * np.cos(angle)
        y = self.cfg.trajectory_radius * np.sin(angle)
        z = 12.0
        return np.array([x, y, z], dtype=float)

    def path_loss(self, d, alpha=2.2):
        return 1.0 / ((d + 1e-6) ** alpha)

    def generate_legitimate_channels(self, t: int):
        K = self.cfg.num_clients
        N = self.cfg.irs_elements

        client_xy = np.random.uniform(-20, 20, size=(K, 2))
        client_pos = np.concatenate([client_xy, np.zeros((K, 1))], axis=1)

        server_pos = np.array([0.0, 0.0, 0.0])
        irs_pos = self.uav_position(t)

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

    def dt_error_std_from_tau(self):
        return self.cfg.dt_base_error * (1.0 + 3.0 * self.cfg.tau)

    def generate_dt_prediction(self, h_true):
        if not self.cfg.use_dt:
            return h_true.copy(), np.zeros_like(h_true)

        err_std = self.dt_error_std_from_tau()
        e_dt = complex_gaussian(h_true.shape, std=err_std)
        h_hat = h_true - e_dt
        return h_hat, e_dt

    def generate_eve_statistics(self, h_r):
        K = self.cfg.num_clients
        N = self.cfg.irs_elements

        mu_d = complex_gaussian((K,), std=0.05)
        mu_g = complex_gaussian((N,), std=0.05)

        std_d = 0.25
        std_g = 0.25

        return {
            "mu_d": mu_d,
            "mu_g": mu_g,
            "std_d": std_d,
            "std_g": std_g,
            "h_r_template": 0.8 * h_r.copy(),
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

    def choose_precoders(self, h_hat, payloads):
        K = self.cfg.num_clients
        b = np.zeros(K, dtype=np.complex128)

        for k in range(K):
            denom = h_hat[k] if np.abs(h_hat[k]) > 1e-8 else (1e-8 + 0j)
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

    def aggregate(self, payloads: np.ndarray):
        ideal_sum = payloads.sum(axis=0)

        h_d, h_r, G = self.generate_legitimate_channels(self.t_index)
        eve_stats = self.generate_eve_statistics(h_r)

        v, b, eta, h_true, h_hat, e_dt = self.alternating_optimize(
            h_d, h_r, G, eve_stats, payloads
        )

        d = payloads.shape[1]
        noise_bob = np.sqrt(self.cfg.noise_var_bob / 2) * (
            np.random.randn(d) + 1j * np.random.randn(d)
        )

        y_bob = np.zeros(d, dtype=np.complex128)
        for k in range(self.cfg.num_clients):
            y_bob += h_true[k] * b[k] * payloads[k]
        y_bob += noise_bob

        ota_sum_estimate = np.real(y_bob / eta)
        aggregation_mse = float(np.mean((ideal_sum - ota_sum_estimate) ** 2))

        bob_comps = np.array([
            np.sum(h_true * b * payloads[:, j]) for j in range(d)
        ])
        bob_power = np.mean(np.abs(bob_comps) ** 2)
        bob_snr = bob_power / self.cfg.noise_var_bob
        bob_capacity = float(capacity_from_snr(float(np.real(bob_snr))))

        samples = self.sample_eve_effective_channels(
            eve_stats, v, self.cfg.eve_mc_samples
        )
        eve_caps = []
        for m in range(self.cfg.eve_mc_samples):
            eve_comps = np.array([
                np.sum(samples[m] * b * payloads[:, j]) for j in range(d)
            ])
            eve_power = np.mean(np.abs(eve_comps) ** 2)
            eve_snr = eve_power / self.cfg.noise_var_eve
            eve_caps.append(capacity_from_snr(float(np.real(eve_snr))))
        eve_capacity = float(np.mean(eve_caps))

        secrecy_capacity = max(0.0, bob_capacity - eve_capacity)
        secrecy_outage = float(secrecy_capacity < self.cfg.secrecy_rate_target)
        leakage_power = self.estimate_leakage_mc(eve_stats, v, b)

        self.t_index += 1

        return {
            "ota_sum_estimate": ota_sum_estimate,
            "ideal_sum": ideal_sum,
            "aggregation_mse": aggregation_mse,
            "bob_capacity": bob_capacity,
            "eve_capacity": eve_capacity,
            "secrecy_capacity": secrecy_capacity,
            "secrecy_outage": secrecy_outage,
            "avg_dt_error_norm": float(np.mean(np.abs(e_dt))),
            "leakage_power": leakage_power,
            "eta": eta,
        }


# combined simulator

class CombinedSimulator:
    def __init__(self, cfg: CombinedConfig):
        self.cfg = cfg
        self.model = LogisticModel(cfg.input_dim)
        self.clients, self.X_test, self.y_test = generate_synthetic_data(
            cfg.num_clients,
            cfg.train_size_per_client,
            cfg.test_size,
            cfg.input_dim
        )
        self.ota = UpgradedOTAAggregator(cfg)

    def compute_local_gradient(self, model_vec: torch.Tensor, client_data):
        local_model = LogisticModel(self.cfg.input_dim)
        set_model_vector(local_model, model_vec.clone())

        X, y = client_data
        local_model.zero_grad()
        logits = local_model(X)
        loss = nn.BCEWithLogitsLoss()(logits, y)
        loss.backward()

        grad_vec = get_gradient_vector(local_model).detach().cpu().numpy()
        return grad_vec, loss.item()

    def get_payloads(self):
        model_vec = get_model_vector(self.model).detach().clone()

        local_grads = []
        compressed_grads = []
        local_losses = []

        for client_data in self.clients:
            grad_vec, loss_val = self.compute_local_gradient(model_vec, client_data)
            comp_grad = topk_compress(grad_vec, self.cfg.compression_ratio)

            local_grads.append(grad_vec)
            compressed_grads.append(comp_grad)
            local_losses.append(loss_val)

        return (
            np.array(local_grads),
            np.array(compressed_grads),
            float(np.mean(local_losses))
        )

    def apply_update(self, aggregate_grad: np.ndarray):
        current_model_vec = get_model_vector(self.model).detach()
        updated_model_vec = current_model_vec - self.cfg.learning_rate * torch.tensor(
            aggregate_grad, dtype=torch.float32
        )
        set_model_vector(self.model, updated_model_vec)

    def run(self, mode="ideal_fl"):
        history = []

        for rnd in range(self.cfg.num_rounds):
            local_grads, compressed_grads, avg_local_loss = self.get_payloads()

            avg_grad_norm = float(np.mean(np.linalg.norm(local_grads, axis=1)))
            avg_compressed_grad_norm = float(np.mean(np.linalg.norm(compressed_grads, axis=1)))

            if mode == "ideal_fl":
                agg_grad = compressed_grads.sum(axis=0)
                comm_metrics = {
                    "aggregation_mse": 0.0,
                    "bob_capacity": np.nan,
                    "eve_capacity": np.nan,
                    "secrecy_capacity": np.nan,
                    "secrecy_outage": np.nan,
                    "avg_dt_error_norm": 0.0,
                    "leakage_power": np.nan,
                }

            elif mode == "ota_no_dt":
                self.ota.cfg.use_dt = False
                comm_metrics = self.ota.aggregate(compressed_grads)
                agg_grad = comm_metrics["ota_sum_estimate"]

            elif mode == "ota_dt":
                self.ota.cfg.use_dt = True
                comm_metrics = self.ota.aggregate(compressed_grads)
                agg_grad = comm_metrics["ota_sum_estimate"]

            else:
                raise ValueError("mode must be ideal_fl, ota_no_dt, or ota_dt")

            self.apply_update(agg_grad)
            test_loss, test_acc = evaluate(self.model, self.X_test, self.y_test)

            row = {
                "round": rnd + 1,
                "avg_local_loss": avg_local_loss,
                "test_loss": test_loss,
                "test_accuracy": test_acc,
                "avg_grad_norm": avg_grad_norm,
                "avg_compressed_grad_norm": avg_compressed_grad_norm,
                "aggregation_mse": comm_metrics["aggregation_mse"],
                "bob_capacity": comm_metrics["bob_capacity"],
                "eve_capacity": comm_metrics["eve_capacity"],
                "secrecy_capacity": comm_metrics["secrecy_capacity"],
                "secrecy_outage": comm_metrics["secrecy_outage"],
                "avg_dt_error_norm": comm_metrics["avg_dt_error_norm"],
                "leakage_power": comm_metrics["leakage_power"],
            }
            history.append(row)

            if self.cfg.verbose_rounds:
                print(
                    f"[{mode}] Round {rnd+1:2d} | "
                    f"test_loss={test_loss:.4f} | "
                    f"test_acc={test_acc:.4f} | "
                    f"agg_mse={row['aggregation_mse']:.4f}"
                )

        return history


# summary and tables

def summarize(history, mode, scenario_name):
    final = history[-1]

    def safe_mean(key):
        vals = np.array([h[key] for h in history], dtype=float)
        valid = vals[~np.isnan(vals)]
        if len(valid) == 0:
            return np.nan
        return float(np.mean(valid))

    return {
        "scenario": scenario_name,
        "mode": mode,
        "final_test_loss": final["test_loss"],
        "final_test_accuracy": final["test_accuracy"],
        "avg_aggregation_mse": safe_mean("aggregation_mse"),
        "avg_secrecy_capacity": safe_mean("secrecy_capacity"),
        "avg_secrecy_outage": safe_mean("secrecy_outage"),
        "avg_dt_error_norm": safe_mean("avg_dt_error_norm"),
        "avg_leakage_power": safe_mean("leakage_power"),
    }


def print_scenario_table(results, title):
    print("\n" + "=" * 122)
    print(title)
    print("=" * 122)
    header = (
        f"{'mode':>12} | {'final_loss':>12} | {'final_acc':>12} | "
        f"{'avg_mse':>12} | {'avg_sec_cap':>12} | {'avg_outage':>12} | "
        f"{'avg_dt_err':>12} | {'avg_leak':>12}"
    )
    print(header)
    print("-" * len(header))

    for r in results:
        def fmt(x):
            return f"{x:12.6f}" if not np.isnan(x) else f"{'nan':>12}"

        print(
            f"{r['mode']:>12} | "
            f"{r['final_test_loss']:12.6f} | "
            f"{r['final_test_accuracy']:12.6f} | "
            f"{fmt(r['avg_aggregation_mse'])} | "
            f"{fmt(r['avg_secrecy_capacity'])} | "
            f"{fmt(r['avg_secrecy_outage'])} | "
            f"{fmt(r['avg_dt_error_norm'])} | "
            f"{fmt(r['avg_leakage_power'])}"
        )


def print_overall_table(all_results):
    print("\n" + "=" * 150)
    print("OVERALL MULTI-SCENARIO SUMMARY")
    print("=" * 150)
    header = (
        f"{'scenario':>18} | {'mode':>12} | {'final_loss':>12} | {'final_acc':>12} | "
        f"{'avg_mse':>12} | {'avg_sec_cap':>12} | {'avg_outage':>12}"
    )
    print(header)
    print("-" * len(header))

    for r in all_results:
        def fmt(x):
            return f"{x:12.6f}" if not np.isnan(x) else f"{'nan':>12}"

        print(
            f"{r['scenario']:>18} | "
            f"{r['mode']:>12} | "
            f"{r['final_test_loss']:12.6f} | "
            f"{r['final_test_accuracy']:12.6f} | "
            f"{fmt(r['avg_aggregation_mse'])} | "
            f"{fmt(r['avg_secrecy_capacity'])} | "
            f"{fmt(r['avg_secrecy_outage'])}"
        )


# Experiment runner

def run_three_modes_for_scenario(cfg: CombinedConfig, scenario_name: str):
    results = []

    # ideal_fl
    set_seed(cfg.seed)
    sim_ideal = CombinedSimulator(cfg)
    hist_ideal = sim_ideal.run(mode="ideal_fl")
    results.append(summarize(hist_ideal, "ideal_fl", scenario_name))

    # ota_no_dt
    set_seed(cfg.seed)
    cfg_no_dt = replace(cfg, use_dt=False)
    sim_no_dt = CombinedSimulator(cfg_no_dt)
    hist_no_dt = sim_no_dt.run(mode="ota_no_dt")
    results.append(summarize(hist_no_dt, "ota_no_dt", scenario_name))

    # ota_dt
    set_seed(cfg.seed)
    cfg_dt = replace(cfg, use_dt=True)
    sim_dt = CombinedSimulator(cfg_dt)
    hist_dt = sim_dt.run(mode="ota_dt")
    results.append(summarize(hist_dt, "ota_dt", scenario_name))

    print_scenario_table(results, f"SCENARIO: {scenario_name}")
    return results


# Main

if __name__ == "__main__":
    base_cfg = CombinedConfig(
        num_clients=5,
        train_size_per_client=200,
        test_size=300,
        input_dim=10,
        num_rounds=30,
        learning_rate=0.05,
        compression_ratio=0.5,
        irs_elements=16,
        alt_iters=6,
        p_max=5.0,
        noise_var_bob=1e-2,
        noise_var_eve=5e-2,
        tau=0.05,
        dt_base_error=0.05,
        gamma_sec=0.5,
        eve_mc_samples=80,
        trajectory_radius=10.0,
        verbose_rounds=False,
        seed=42,
    )

    scenario_list = [
        ("baseline", base_cfg),
        ("harder_dt", replace(base_cfg, tau=0.15, dt_base_error=0.10)),
        ("weaker_eve", replace(base_cfg, noise_var_eve=1e-1)),
    ]

    all_results = []

    for scenario_name, scenario_cfg in scenario_list:
        scenario_results = run_three_modes_for_scenario(scenario_cfg, scenario_name)
        all_results.extend(scenario_results)

    print_overall_table(all_results)