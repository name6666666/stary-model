from stary_model import *
import torch
from datetime import datetime

checkpoint_name = datetime.now().strftime("%Y-%m-%dT%H-%M-%S-%f") + ".pth"

token_streams = transform_from_dir("midi_samples")

print(f'sample count: {len(token_streams)}')
print(f'vocabulary count: {vocab.size}')

loop(
    torch.tensor([[token.token_id for token in stream] for stream in token_streams]),
    f"checkpoints/{checkpoint_name}",
    resume=False,
)
