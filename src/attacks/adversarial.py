import torch
import torch.nn as nn
import numpy as np


def _enable_grad(model: nn.Module) -> None:
    """Registry-loaded models can be frozen; attacks need parameter gradients."""
    for param in model.parameters():
        if not param.requires_grad:
            param.requires_grad_(True)


def _clamp(x: torch.Tensor, bounds) -> torch.Tensor:
    """Keep adversarial images inside the observed (normalised) pixel range."""
    if bounds is None:
        return x
    lo, hi = bounds
    return torch.clamp(x, min=lo, max=hi)


def fgsm_attack(model: nn.Module, images: torch.Tensor, labels: torch.Tensor,
                epsilon: float = 0.25, bounds=None) -> torch.Tensor:
    """
    Fast Gradient Sign Method (FGSM): x_adv = x + eps * sign(grad_x L(theta, x, y)).
    """
    _enable_grad(model)
    with torch.enable_grad():
        images_adv = images.clone().detach().requires_grad_(True)
        outputs = model(images_adv)
        loss = nn.functional.cross_entropy(outputs, labels)
        loss.backward()
        data_grad = images_adv.grad.data
        perturbed = images_adv + epsilon * data_grad.sign()
    return _clamp(perturbed.detach(), bounds)


def pgd_attack(model: nn.Module, images: torch.Tensor, labels: torch.Tensor,
               epsilon: float = 0.25, alpha: float = 0.02, num_iter: int = 10,
               bounds=None) -> torch.Tensor:
    """
    Projected Gradient Descent (PGD): iterative FGSM with projection into the
    epsilon-ball around the original input.
    """
    _enable_grad(model)
    original = images.clone().detach()
    perturbed = original + torch.empty_like(original).uniform_(-epsilon, epsilon)
    perturbed = _clamp(perturbed, bounds)

    for _ in range(num_iter):
        with torch.enable_grad():
            perturbed = perturbed.detach().requires_grad_(True)
            outputs = model(perturbed)
            loss = nn.functional.cross_entropy(outputs, labels)
            loss.backward()
            grad = perturbed.grad.data
            perturbed = perturbed.detach() + alpha * grad.sign()
        eta = torch.clamp(perturbed - original, min=-epsilon, max=epsilon)
        perturbed = _clamp((original + eta).detach(), bounds)

    return perturbed.detach()


def cw_l2_attack(model: nn.Module, images: torch.Tensor, labels: torch.Tensor,
                 epsilon: float = 0.25, steps: int = 30, lr: float = 0.05,
                 bounds=None) -> torch.Tensor:
    """
    Lightweight Carlini-Wagner style L2 attack (targeted at the least-likely
    class) used by the live attack simulator.  Kept dependency-free so it can
    run inside the serving container.
    """
    _enable_grad(model)
    model.eval()
    original = images.clone().detach()
    with torch.no_grad():
        logits = model(original)
        target = logits.argmin(dim=1)

    w = torch.zeros_like(original, requires_grad=True)
    optimizer = torch.optim.Adam([w], lr=lr)
    with torch.enable_grad():
        for _ in range(steps):
            optimizer.zero_grad()
            adv = original + epsilon * torch.tanh(w)
            adv = _clamp(adv, bounds)
            logits = model(adv)
            loss = nn.functional.cross_entropy(logits, target)
            loss.backward()
            optimizer.step()
    adv = _clamp(original + epsilon * torch.tanh(w).detach(), bounds)
    return adv


def generate_adversarial(model: nn.Module, images: torch.Tensor, labels: torch.Tensor,
                         name: str, bounds=None, **kwargs) -> torch.Tensor:
    """Attack factory used by training, the eval gate and the serving API."""
    name = name.upper()
    if name == "FGSM":
        return fgsm_attack(model, images, labels, kwargs.get("epsilon", 0.25), bounds)
    if name == "PGD":
        return pgd_attack(model, images, labels, kwargs.get("epsilon", 0.25),
                          kwargs.get("alpha", 0.02), kwargs.get("num_iter", 10), bounds)
    if name in ("CW", "CW_L2"):
        return cw_l2_attack(model, images, labels, kwargs.get("epsilon", 0.25),
                            kwargs.get("steps", 30), kwargs.get("lr", 0.05), bounds)
    raise ValueError(f"Unknown attack: {name}")


def _limit(dataloader, max_samples):
    total = 0
    for batch in dataloader:
        yield batch
        total += batch[0].size(0)
        if max_samples is not None and total >= max_samples:
            break


def evaluate_robustness(model: nn.Module, dataloader, device: torch.device,
                        attacks=None, max_samples=None, bounds=None) -> dict:
    """
    Evaluate clean accuracy and accuracy under each configured attack.

    attacks: list of dicts, e.g. [{"name": "FGSM", "epsilon": 0.25}, ...]
    """
    model.eval()
    attacks = attacks or [
        {"name": "FGSM", "epsilon": 0.25},
        {"name": "PGD", "epsilon": 0.25, "alpha": 0.02, "num_iter": 10},
    ]
    counters = {a["name"].upper(): 0 for a in attacks}
    total = 0
    clean_correct = 0

    for data, target in _limit(dataloader, max_samples):
        data, target = data.to(device), target.to(device)
        total += target.size(0)

        with torch.no_grad():
            clean_pred = model(data).argmax(dim=1)
        clean_correct += (clean_pred == target).sum().item()

        for cfg in attacks:
            name = cfg["name"].upper()
            kwargs = {k: v for k, v in cfg.items() if k != "name"}
            adv = generate_adversarial(model, data, target, name, bounds=bounds, **kwargs)
            with torch.no_grad():
                adv_pred = model(adv).argmax(dim=1)
            counters[name] += (adv_pred == target).sum().item()

    total = max(total, 1)
    result = {
        "clean_accuracy": round(clean_correct / total, 4),
        "total_evaluated": total,
        "bounds": list(bounds) if bounds is not None else None,
    }
    for name, correct in counters.items():
        acc = correct / total
        result[f"{name.lower()}_accuracy"] = round(acc, 4)
        result[f"{name.lower()}_robustness_ratio"] = round(
            acc / (clean_correct / total) if clean_correct else 0.0, 4)
    return result
