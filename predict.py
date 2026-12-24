from stary_model import *
from datetime import datetime


model_date = '2026-12-24T23-07-19-092072'

tensor = predict(
    f'checkpoints/{model_date}.pth',
    [Empty().token_id]
)

midi = datetime.now().strftime("%Y-%m-%dT%H-%M-%S-%f") + ".mid"

tokens_id_to_midi(tensor.tolist()).write(f'outputs/{midi}')
