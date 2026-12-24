"""临时诊断文件"""

from stary_model import *
import os
'''
try:
    os.mkdir('reconstruction')
except FileExistsError:
    pass
token_streams = transform_from_dir('midi_samples', reproduce=False)
for i, stream in enumerate(token_streams):
    print(''.join(str(i) for i in stream))
    tokens_id_to_midi(stream).write(f'reconstruction/{i}.mid')
'''