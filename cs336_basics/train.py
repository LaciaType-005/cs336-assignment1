import torch
import numpy as np
import numpy.typing as npt
import random
import os
import typing


def get_batch(
    dataset: npt.NDArray, batch_size: int, context_length: int, device: str
) -> tuple[torch.Tensor, torch.Tensor]:
    # memsize = dataset.dtype.itemsize * batch_size * context_length * 2
    # if memsize > 1024**3:
    #    ...
    dtype = dataset.dtype
    length = len(dataset)
    nums = np.array(random.choices(range(0, length - context_length), k=batch_size))
    offset = np.arange(context_length)
    input_indicies = nums[:, None] + offset[None, :]
    label_indicies = nums[:, None] + (offset + 1)[None, :]
    input = dataset[input_indicies]
    label = dataset[label_indicies]
    res = (
        torch.Tensor(input, device=device),
        torch.Tensor(label, device=device),
    )
    return res


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    iteration: int,
    out: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
):
    model_state = model.state_dict()
    optim_state = optimizer.state_dict()
    obj = {"model": model_state, "optimizer": optim_state, "iteration": iteration}
    torch.save(obj, out)
    pass


def load_checkpoint(
    src: str | os.PathLike | typing.BinaryIO | typing.IO[bytes],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
) -> int:
    obj = torch.load(src, weights_only=True)
    model.load_state_dict(obj["model"])
    optimizer.load_state_dict(obj["optimizer"])
    return obj["iteration"]
