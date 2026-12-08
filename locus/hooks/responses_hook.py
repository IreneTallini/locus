import torch


class ResponsesHook(torch.nn.Module):
    """Base class of the capture hooks: `__call__` receives the hooked module's forward,
    `update` receives the current batch before it."""

    def __call__(self, module, input, output):
        raise NotImplementedError

    def update(self, *args, **kwargs):
        return None
