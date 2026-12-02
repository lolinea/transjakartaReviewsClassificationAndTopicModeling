import torch

def get_device() -> torch.device:
    """
    Get the available device (GPU if available, otherwise CPU).
    """
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def print_device_info() -> None:
    """
    Print the available device information.
    """
    device = get_device()
    print(f"Using device: {device}")

    if device.type == "mps":
        print("Apple Silicon GPU (MPS)")
    else:
        print("CPU")
