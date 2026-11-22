import torch
import torch.nn as nn
import numpy as np

def fgsm_attack(model: nn.Module, images: torch.Tensor, labels: torch.Tensor, epsilon: float = 0.25) -> torch.Tensor:
    """
    Fast Gradient Sign Method (FGSM) adversarial attack.
    Generates single-step perturbation: x_adv = x + epsilon * sign(grad_x(L(theta, x, y)))
    """
    images_adv = images.clone().detach().requires_grad_(True)
    outputs = model(images_adv)
    loss = nn.functional.cross_entropy(outputs, labels)
    loss.backward()

    # Create perturbation
    data_grad = images_adv.grad.data
    sign_data_grad = data_grad.sign()
    perturbed_image = images_adv + epsilon * sign_data_grad
    return perturbed_image.detach()

def pgd_attack(model: nn.Module, images: torch.Tensor, labels: torch.Tensor, 
               epsilon: float = 0.25, alpha: float = 0.02, num_iter: int = 10) -> torch.Tensor:
    """
    Projected Gradient Descent (PGD) multi-step adversarial attack.
    Iteratively applies small gradient steps and projects back into the epsilon-ball.
    """
    original_images = images.clone().detach()
    # Initialize with small random noise within epsilon ball
    perturbed_images = original_images + torch.empty_like(original_images).uniform_(-epsilon, epsilon)
    
    for _ in range(num_iter):
        perturbed_images.requires_grad = True
        outputs = model(perturbed_images)
        loss = nn.functional.cross_entropy(outputs, labels)
        loss.backward()

        data_grad = perturbed_images.grad.data
        perturbed_images = perturbed_images.detach() + alpha * data_grad.sign()
        
        # Project perturbation back to epsilon ball
        eta = torch.clamp(perturbed_images - original_images, min=-epsilon, max=epsilon)
        perturbed_images = (original_images + eta).detach()

    return perturbed_images.detach()

def evaluate_robustness(model: nn.Module, dataloader: torch.utils.data.DataLoader, 
                        device: torch.device, epsilon: float = 0.25) -> dict:
    """
    Evaluates clean accuracy vs. adversarial accuracy under FGSM and PGD attacks.
    """
    model.eval()
    total = 0
    clean_correct = 0
    fgsm_correct = 0
    pgd_correct = 0

    for data, target in dataloader:
        data, target = data.to(device), target.to(device)
        total += target.size(0)

        # 1. Clean evaluation
        with torch.no_grad():
            clean_out = model(data)
            clean_pred = clean_out.argmax(dim=1)
            clean_correct += (clean_pred == target).sum().item()

        # 2. FGSM adversarial evaluation
        fgsm_data = fgsm_attack(model, data, target, epsilon=epsilon)
        with torch.no_grad():
            fgsm_out = model(fgsm_data)
            fgsm_pred = fgsm_out.argmax(dim=1)
            fgsm_correct += (fgsm_pred == target).sum().item()

        # 3. PGD adversarial evaluation
        pgd_data = pgd_attack(model, data, target, epsilon=epsilon, alpha=0.02, num_iter=10)
        with torch.no_grad():
            pgd_out = model(pgd_data)
            pgd_pred = pgd_out.argmax(dim=1)
            pgd_correct += (pgd_pred == target).sum().item()

    clean_acc = clean_correct / total if total > 0 else 0.0
    fgsm_acc = fgsm_correct / total if total > 0 else 0.0
    pgd_acc = pgd_correct / total if total > 0 else 0.0

    fgsm_ratio = (fgsm_acc / clean_acc) if clean_acc > 0 else 0.0
    pgd_ratio = (pgd_acc / clean_acc) if clean_acc > 0 else 0.0

    return {
        "clean_accuracy": round(clean_acc, 4),
        "fgsm_accuracy": round(fgsm_acc, 4),
        "pgd_accuracy": round(pgd_acc, 4),
        "fgsm_robustness_ratio": round(fgsm_ratio, 4),
        "pgd_robustness_ratio": round(pgd_ratio, 4),
        "total_evaluated": total,
        "epsilon": epsilon
    }
