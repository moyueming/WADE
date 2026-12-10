
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class RecurrentNetwork(nn.Module):
    def __init__(self, input_size, dense_sizes, recurrent_size, output_size):
        super().__init__()
        layers = []
        for size in dense_sizes:
            layers.extend([nn.Linear(input_size, size), nn.ReLU()])
            input_size = size
        self.dense = nn.Sequential(*layers)
        self.lstm = nn.LSTM(input_size, recurrent_size, batch_first=True)
        
        
        nn.init.zeros_(self.lstm.bias_hh_l0)
        self.lstm.bias_hh_l0.requires_grad_(False)
        self.output = nn.Linear(recurrent_size, output_size)

    def forward(self, x):
        sequence, _ = self.lstm(self.dense(x))
        return self.output(sequence[:, -1])


class DualActorCritic(nn.Module):
    def __init__(self, set_width, operation_width, operation_count, *, smoke=False):
        super().__init__()
        actor_dense = [16, 16] if smoke else [2048, 2048]
        critic_dense = [16, 12, 8] if smoke else [2048, 1024, 512]
        self.set_actor = RecurrentNetwork(set_width, actor_dense, 16 if smoke else 2048, 10)
        self.operation_actor = RecurrentNetwork(operation_width, actor_dense,
                                                12 if smoke else 1024, operation_count)
        self.critic = RecurrentNetwork(set_width, critic_dense, 8 if smoke else 512, 1)
        self.double()  

    def sample(self, name, history, mask, rng):
        with torch.no_grad():
            network = getattr(self, name)
            if getattr(self, "cached_inference", False):
                from kreda.baselines.dora_execution import ProjectedInference
                if not hasattr(self, "_inference_cache"):
                    self._inference_cache = {}
                network = self._inference_cache.setdefault(name, ProjectedInference(network))
            logits = network(torch.as_tensor(np.asarray(history)[None], dtype=torch.float64))[0]
            logits[~torch.as_tensor(mask)] = -torch.inf
            probabilities = torch.softmax(logits, dim=-1).numpy()
        if not np.isfinite(probabilities).all():
            raise ValueError("DORA produced nonfinite action probabilities")
        return int(rng.choice(len(mask), p=probabilities))


def keras_initialization(model):
    
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LSTM):
            nn.init.xavier_uniform_(module.weight_ih_l0)
            
            nn.init.orthogonal_(module.weight_hh_l0)
            nn.init.zeros_(module.bias_ih_l0)
            nn.init.zeros_(module.bias_hh_l0)
            with torch.no_grad():
                module.bias_ih_l0[module.hidden_size:2 * module.hidden_size].fill_(1.)
