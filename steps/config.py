try:
    from zenml.steps import Parameters as _ZenParameters
except Exception:
    # Fallback when running against ZenML versions that don't expose
    # `Parameters` at this import path. Use a simple base so typing
    # and subclassing still work without changing surrounding code.
    class _ZenParameters:  # type: ignore
        pass

from dataclasses import dataclass


@dataclass
class modelnameconfig(_ZenParameters):
    model_name: str = "Linearregression"