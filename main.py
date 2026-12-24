from stary_model import *
import torch
from datetime import datetime

loop(
    torch.tensor(transform_from_dir('midi_samples')),
    f'checkpoints/{datetime.now().isoformat()}.pth',
    resume=False
)
