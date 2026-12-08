"""GB10 text inference. Importing the package does not initialize CUDA."""

__all__ = ["Engine", "SamplingParams", "StepOutput"]


def __getattr__(name):
    if name in __all__:
        from importlib import import_module
        module = ".engine" if name == "Engine" else ".protocol"
        return getattr(import_module(module, __name__), name)
    raise AttributeError(name)
