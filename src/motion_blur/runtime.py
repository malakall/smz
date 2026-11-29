"""Выбор устройства PyTorch и ожидание операций на GPU."""

def _torch_device_name(device: str) -> str:
    value = str(device).strip()
    return f"cuda:{int(value)}" if value.isdigit() else value


def resolve_device(device: str = "auto") -> str:
    """Разрешает явное устройство или выбирает доступное автоматически."""
    import torch

    value = str(device).strip().lower()
    if value == "auto":
        if torch.cuda.is_available():
            return "cuda:0"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if value == "cpu":
        return value
    if value == "mps":
        if torch.backends.mps.is_available():
            return value
        raise ValueError("The requested graphics accelerator is unavailable")
    value = _torch_device_name(value)
    if value == "cuda":
        value = "cuda:0"
    if value.startswith("cuda:") and value[5:].isdigit():
        if torch.cuda.is_available() and int(value[5:]) < torch.cuda.device_count():
            return value
        raise ValueError("The requested graphics accelerator is unavailable")
    raise ValueError("Select one available device: auto, cpu, mps or a GPU index")


def experiment_device(config: dict) -> str:
    """Сверяет устройства обучения и оценки."""
    training = resolve_device(config["training"]["device"])
    evaluation = resolve_device(config["evaluation"]["device"])
    if training != evaluation:
        raise ValueError("Training and evaluation must use the same device for this experiment")
    return training


def synchronize(device: str) -> None:
    """Дожидается операций GPU перед замером времени."""
    import torch

    if str(device).startswith("cuda") or str(device).isdigit():
        torch.cuda.synchronize(_torch_device_name(device))
    elif str(device).startswith("mps"):
        torch.mps.synchronize()
