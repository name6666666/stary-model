from stary_model import *
from datetime import datetime

tensor = predict(
    '',
    []
)

midi = datetime.now().strftime("%Y-%m-%dT%H-%M-%S-%f") + ".mid"

tokens_id_to_midi(tensor.tolist()).write(f'outputs/{midi}')
