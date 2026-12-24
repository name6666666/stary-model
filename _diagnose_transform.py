from stary_model import *
import os

os.mkdir('reconstruction')
token_streams = transform_from_dir('midi_samples', reproduce=False)
for i, stream in enumerate(token_streams):
    tokens_id_to_midi(stream).write(f'reconstruction/{i}.mid')