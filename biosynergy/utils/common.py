import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv
except ImportError:  # Optional convenience; environment variables still work.
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False

# Load env files if present (keeps behavior consistent with Multimodal_Method)
load_dotenv("path.env", override=True)
load_dotenv(override=True)

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


@dataclass
class PATHS:
    """
    Path configuration via environment variables.

    Expected env vars:
    - BIOSYNERGY_DATA_DIR
    - BIOSYNERGY_RESULTS_DIR
    - WANDB_DIR
    """

    # Prefer env vars, fall back to repo-local directories where reasonable.
    DATA_DIR: str | None = os.getenv("BIOSYNERGY_DATA_DIR")
    CHECKPOINTS_DIR: str = os.path.join(_PROJECT_ROOT, "checkpoints")
    RESULTS_DIR: str = os.getenv("BIOSYNERGY_RESULTS_DIR") or os.path.join(_PROJECT_ROOT, "results")
    WANDB_DIR: str = os.getenv("WANDB_DIR") or os.path.join(_PROJECT_ROOT, "logs", "wandb")
