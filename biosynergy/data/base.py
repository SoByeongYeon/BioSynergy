from dataclasses import dataclass
from typing import Any, Optional

@dataclass
class TimeseriesData:
    """
    Minimal dataset item container (no forecasting).

    - timeseries: Tensor/ndarray [C,T] OR dict[str, Tensor[C,T]] for multimodal
    - input_mask: optional mask (np.ndarray/torch.Tensor)
    - labels: optional label(s)
    - metadata: optional dict (subject_idx, time_idx, dataset_idx, missing modalities, ...)
    """

    timeseries: Any
    input_mask: Any = None
    labels: Any = None
    metadata: Optional[dict] = None
