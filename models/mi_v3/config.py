from dataclasses import dataclass, field
from typing import List


@dataclass
class V3Config:
    # Data
    data_root: str = "data/mi/koichi_v2/data"
    runs: List[int] = field(default_factory=lambda: [1, 2, 3])
    channels: List[int] = field(default_factory=lambda: [0, 1, 2, 3, 4, 5, 6])  # EXG indices
    use_cue_window: bool = False  # if True, include cue->exec segments; else exec only

    # Time alignment (seconds)
    slack_pre: float = 0.25   # expand window before start
    slack_post: float = 0.75  # expand window after end

    # Signal processing
    fs: int = 125
    notch_50: bool = True
    notch_60: bool = True
    bp_low: float = 8.0
    bp_high: float = 30.0
    bp_order: int = 4

    # Feature selection
    top_k: int = 24

    # Train/eval
    test_size: float = 0.3
    random_state: int = 42

    # Cache
    cache_dir: str = "models/mi_v3/cache"

