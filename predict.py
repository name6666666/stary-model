from stary_model import *
from datetime import datetime


model_date = '2026-12-25T14-20-20-771648'

tensor = predict(
    f'checkpoints/{model_date}.pth',
    [Empty().token_id],
    temperature=0.5
)

midi = datetime.now().strftime("%Y-%m-%dT%H-%M-%S-%f") + ".mid"

tokens_id_to_midi([vocab[i] for i in tensor.tolist()]).write(f'outputs/{midi}')
