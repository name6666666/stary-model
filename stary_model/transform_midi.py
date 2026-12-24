from pretty_midi import PrettyMIDI, Instrument, Note as PMNote
from typing import cast
from pychord import find_chords_from_notes, Chord as PCChord
from math import isclose
from itertools import zip_longest
from pathlib import Path
from ._vocab_table import *


NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
def from_pitches_to_chords(pitches: list[int]) -> list[PCChord]:
    return find_chords_from_notes([NOTE_NAMES[i % 12] for i in pitches])

KIND_TABLE = {
    'C': ChordKind.C,
    'Dm': ChordKind.D,
    'Em': ChordKind.E,
    'F': ChordKind.F,
    'G': ChordKind.DS_MAJ,
    'Am': ChordKind.A,
    'Bdim': ChordKind.DS_MAJ,
    'CM7': ChordKind.C,
    'Dm7': ChordKind.D,
    'Em7': ChordKind.E,
    'FM7': ChordKind.F,
    'G7': ChordKind.DS_MAJ,
    'Am7': ChordKind.A,
    'B7': ChordKind.DD,
    'D': ChordKind.DD,
    'D7': ChordKind.DD,
    'E': ChordKind.DS_MIN,
    'E7': ChordKind.DS_MIN,
    'A': ChordKind.DT_MIN,
    'A7': ChordKind.DT_MIN,
    'C7': ChordKind.DT_MAJ,
    'Gm7': ChordKind.DT_MAJ,
    'Gm': ChordKind.DT_MAJ,
    'F#dim': ChordKind.DD,
    'F#dim7': ChordKind.DD,
    'Fm7b5': ChordKind.DD,
}
def infer_kind(pitches: list[int]) -> ChordKind:
    chords = [i.chord for i in from_pitches_to_chords(pitches)]
    for k in KIND_TABLE:
        if k in chords:
            return KIND_TABLE[k]
    raise ValueError(f'非法音调列表{pitches}')

def quantize(notes: list[PMNote], unit: float):
    notes.sort(key=lambda n: n.start)
    ret: list[list[PMNote]] = []
    current: list[PMNote] = []
    for i in notes:
        if isclose(len(ret) * unit, i.start, abs_tol=0.02):
            current.append(i)
        elif len(ret) * unit <= i.start <= (len(ret) + 1) * unit:
            current.append(i)
        else:
            ret.append(current)
            current = []
    return ret

BEAT_PEICES = 2
LENGTH = 1024   # 二的n次方吉利

def transform_midi(midi: PrettyMIDI):
    [melody_instr, chords_instr] = cast(list[Instrument], midi.instruments[0:2])
    melody, chords = cast(tuple[list[PMNote], list[PMNote]], (melody_instr.notes, chords_instr.notes))
    unit = 60 / midi.estimate_tempo() / BEAT_PEICES
    quantized_melody = quantize(melody, unit)
    quantized_chords = quantize(chords, unit)
    token_id_lst: list[int] = []
    for m, c in zip_longest(quantized_melody, quantized_chords, fillvalue=[]):
        if c:
            pitches = [cast(int, i.pitch) for i in c]
            kind = infer_kind(pitches)
            token_id_lst.append(Chord(kind=kind).token_id) # type: ignore
        m.sort(key=lambda n: n.pitch, reverse=True)
        if m:
            note = m[0]
            token_id_lst.append(Note(tone=note.pitch % 12, oct=note.pitch // 12 - 6).token_id) # type: ignore
        else:
            token_id_lst.append(Empty().token_id)
    if len(token_id_lst) > LENGTH - 1:
        raise ValueError('midi太长了')
    ret = token_id_lst + [End().token_id] + [Padding().token_id] * (LENGTH - 1 - len(token_id_lst))
    assert len(ret) == LENGTH
    return ret

def transform_from_dir(dir: str):
    ret: list[list[int]] = []
    for i in Path(dir).iterdir():
        ret.append(transform_midi(PrettyMIDI(i)))
    return ret
