import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass


@dataclass
class FLConfig:
    num_clients: int = 5
    train_size_per_client: int = 200
    test_size: int = 300
    input_dim: int = 10
    num_rounds: int = 30
    learning_rate: float = 0.05
    compression_ratio: float = 0.5
    seed: int = 42


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)


class LogisticModel(nn.Module):
    def __init__(self, input_dim: int):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1)

    def forward(self, x):
        return self.linear(x)


def generate_synthetic_data(num_clients, train_size_per_client, test_size, input_dim):
    """
    Create one global hidden true model so the task is learnable.
    """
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
    """
    Keep only the largest entries in absolute value.
    """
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


class FederatedLearningSimulator:
    def __init__(self, cfg: FLConfig):
        self.cfg = cfg
        self.model = LogisticModel(cfg.input_dim)
        self.clients, self.X_test, self.y_test = generate_synthetic_data(
            cfg.num_clients,
            cfg.train_size_per_client,
            cfg.test_size,
            cfg.input_dim
        )

    def compute_local_gradient(self, model_vec: torch.Tensor, client_data):
        """
        Compute one client's gradient using the current global model.
        """
        local_model = LogisticModel(self.cfg.input_dim)
        set_model_vector(local_model, model_vec.clone())

        X, y = client_data
        local_model.zero_grad()
        logits = local_model(X)
        loss = nn.BCEWithLogitsLoss()(logits, y)
        loss.backward()

        grad_vec = get_gradient_vector(local_model).detach().cpu().numpy()
        return grad_vec, loss.item()

    def one_round(self):
        """
        One FL round:
        1. each client computes local gradient
        2. compress gradient
        3. server aggregates by ideal sum
        4. global model updated
        """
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

        local_grads = np.array(local_grads)
        compressed_grads = np.array(compressed_grads)

        ideal_agg_grad = compressed_grads.sum(axis=0)

        current_model_vec = get_model_vector(self.model).detach()
        updated_model_vec = current_model_vec - self.cfg.learning_rate * torch.tensor(
            ideal_agg_grad, dtype=torch.float32
        )
        set_model_vector(self.model, updated_model_vec)

        test_loss, test_acc = evaluate(self.model, self.X_test, self.y_test)

        avg_local_loss = float(np.mean(local_losses))
        avg_grad_norm = float(np.mean(np.linalg.norm(local_grads, axis=1)))
        avg_compressed_grad_norm = float(np.mean(np.linalg.norm(compressed_grads, axis=1)))

        return {
            "avg_local_loss": avg_local_loss,
            "test_loss": test_loss,
            "test_accuracy": test_acc,
            "avg_grad_norm": avg_grad_norm,
            "avg_compressed_grad_norm": avg_compressed_grad_norm,
        }

    def run(self):
        history = []

        print("\nStarting Part 2 FL simulation...\n")

        for rnd in range(self.cfg.num_rounds):
            metrics = self.one_round()
            metrics["round"] = rnd + 1
            history.append(metrics)

            print(
                f"Round {rnd+1:2d} | "
                f"avg_local_loss = {metrics['avg_local_loss']:.4f} | "
                f"test_loss = {metrics['test_loss']:.4f} | "
                f"test_accuracy = {metrics['test_accuracy']:.4f} | "
                f"avg_grad_norm = {metrics['avg_grad_norm']:.4f} | "
                f"avg_compressed_grad_norm = {metrics['avg_compressed_grad_norm']:.4f}"
            )

        return history


def summarize(history):
    final = history[-1]

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Final test loss            : {final['test_loss']:.6f}")
    print(f"Final test accuracy        : {final['test_accuracy']:.6f}")
    print(f"Final avg local loss       : {final['avg_local_loss']:.6f}")
    print(f"Final avg grad norm        : {final['avg_grad_norm']:.6f}")
    print(f"Final avg compressed norm  : {final['avg_compressed_grad_norm']:.6f}")


if __name__ == "__main__":
    cfg = FLConfig(
        num_clients=5,
        train_size_per_client=200,
        test_size=300,
        input_dim=10,
        num_rounds=30,
        learning_rate=0.05,
        compression_ratio=0.5,
        seed=42,
    )

    set_seed(cfg.seed)
    sim = FederatedLearningSimulator(cfg)
    history = sim.run()
    summarize(history)