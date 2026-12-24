from stary_model import *
import torch
from datetime import datetime

checkpoint_name = datetime.now().strftime("%Y-%m-%dT%H-%M-%S-%f") + ".pth"

loop(
    torch.tensor(transform_from_dir("midi_samples")),
    f"checkpoints/{checkpoint_name}",
    resume=False,
)
