import random
import math
import numpy as np
import torch


def weights_init_kaiming(module):
    """Initialize affine layers using fan-in Kaiming normal for ReLU.

    A bias has no fan-in dimension of its own. Use its layer's weight fan-in
    for the same normal variance, rather than passing a 1D bias to Kaiming.
    Normalization scales/offsets keep their identity initialization.
    """
    if isinstance(module, (torch.nn.Conv1d, torch.nn.Conv2d, torch.nn.Conv3d, torch.nn.Linear)):
        torch.nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
        if module.bias is not None:
            fan_in = module.weight[0].numel()
            std = torch.nn.init.calculate_gain("relu") / math.sqrt(fan_in)
            torch.nn.init.normal_(module.bias, mean=0.0, std=std)
    elif isinstance(module, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d, torch.nn.BatchNorm3d,
                             torch.nn.InstanceNorm1d, torch.nn.InstanceNorm2d, torch.nn.InstanceNorm3d,
                             torch.nn.GroupNorm, torch.nn.LayerNorm)):
        if module.weight is not None:
            torch.nn.init.ones_(module.weight)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)


def seed_pytorch(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def load_weights(model, path, device):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    state = checkpoint
    for key in ("net", "state_dict", "model"):
        if isinstance(state, dict) and key in state:
            state = state[key]
            break
    state = {key.removeprefix("module."): value for key, value in state.items()}

