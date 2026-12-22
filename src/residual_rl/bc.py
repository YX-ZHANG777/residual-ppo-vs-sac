import torch
import torch.nn as nn


class BCPolicy(nn.Module):
    def __init__(self, obs_dim: int = 28, act_dim: int = 4, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, act_dim), nn.Tanh(), 
        )
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net((obs - self.obs_mean) / self.obs_std)


def load_bc(path) -> tuple[BCPolicy, int]:
    sd = torch.load(path)
    out = sd["net.4.weight"].shape[0]
    bc = BCPolicy(act_dim=out)
    bc.load_state_dict(sd)
    bc.eval()
    for prm in bc.parameters():
        prm.requires_grad_(False)
    return bc, out // 4


class ChunkedBase:
    def __init__(self, bc: BCPolicy, chunk: int, n: int):
        self.bc, self.K = bc, chunk
        self.plan = torch.zeros(n, chunk, 4)
        self.k = torch.full((n,), chunk)  

    def reset(self, mask=slice(None)):
        self.k[mask] = self.K

    @torch.no_grad()
    def peek(self, obs):
        new = self.k == self.K
        if new.any():
            self.plan[new] = self.bc(obs).view(-1, self.K, 4)[new]
            self.k[new] = 0
        return self.plan[torch.arange(len(self.k)), self.k]

    def advance(self):
        self.k += 1
