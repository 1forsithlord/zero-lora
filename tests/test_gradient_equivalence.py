import torch
from src.zerolora.losses import zscl_ce, gnsp_cd
import pytest

def test_gradient_equivalence():
    """Numerically proves that CE and KL have identical gradients for a frozen teacher."""
    torch.manual_seed(42)
    # Create fake student and teacher logit matrices (N images x M texts)
    S_t = 100.0 * torch.randn(32, 32) 
    S_s_ce = (S_t + 2.0 * torch.randn(32, 32)).requires_grad_(True)
    S_s_kl = S_s_ce.detach().clone().requires_grad_(True)
    
    # Forward pass
    loss_ce = zscl_ce(S_s_ce, S_t)
    loss_kl = gnsp_cd(S_s_kl, S_t)
    
    # Backward pass
    loss_ce.backward()
    loss_kl.backward()
    
    # Assert gradients are identical
    assert torch.allclose(S_s_ce.grad, S_s_kl.grad, atol=1e-5), "Gradients are not equivalent!"
    print("PASS: ZSCL-CE and GNSP-KL have identical gradients.")