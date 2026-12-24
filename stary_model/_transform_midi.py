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

KIND_TABLE: dict[ChordKind, list[str]] = {
    ChordKind.C: ['C', 'CM7'],
    ChordKind.D: ['Dm', 'Dm7'],
    ChordKind.E: ['Em', 'Em7'],
    ChordKind.F: ['F', 'FM7'],
    ChordKind.DS_MAJ: ['G', 'Bdim', 'G7'],
    ChordKind.A: ['Am', 'Am7'],
    ChordKind.DD: ['B7', 'D', 'D7', 'F#dim', 'F#dim7', 'Fm7b5'],
    ChordKind.DS_MIN: ['E', 'E7'],
    ChordKind.DT_MIN: ['A', 'A7'],
    ChordKind.DT_MAJ: ['C7', 'Gm7', 'Gm'],
}
def infer_kind(pitches: list[int]) -> ChordKind:
    chords = [i.chord for i in from_pitches_to_chords(pitches)]
    table: dict[str, ChordKind] = {}
    for k, v in KIND_TABLE.items():
        for i in v:
            table[i] = k
    for k in table:
        if k in chords:
            return table[k]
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

def transform_midi(midi: PrettyMIDI, offset = 0):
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
            token_id_lst.append(Note(tone=note.pitch % 12, oct=note.pitch // 12 - 6 + offset).token_id) # type: ignore
        else:
            token_id_lst.append(Empty().token_id)
    if len(token_id_lst) > LENGTH - 1:
        raise ValueError('midi太长了')
    ret = token_id_lst + [End().token_id] + [Padding().token_id] * (LENGTH - 1 - len(token_id_lst))
    assert len(ret) == LENGTH
    return ret

def transform_from_dir(dir: str, reproduce = True):
    ret: list[list[int]] = []
    for i in Path(dir).iterdir():
        midi = PrettyMIDI(i)
        all_offset: list[list[int]] = []
        if reproduce:
            for offset in range(-2, 3):
                try:
                    tokens_id = transform_midi(midi, offset)
                except ValueError:
                    continue
                all_offset.append(tokens_id)
        else:
            all_offset.append(transform_midi(midi))
        ret.extend(all_offset)
    return ret

def tokens_id_to_midi(tokens_id: list[int], bpm=140):
    tokens = [vocab[i] for i in tokens_id]
    unit = 60 / bpm / BEAT_PEICES
    melodys: list[PMNote] = []
    chords: list[PMNote] = []

    current_units = 0
    for i in tokens:
        if isinstance(i, End):
            break
        elif isinstance(i, Empty):
            current_units += 1
        elif isinstance(i, Chord):
            notation = KIND_TABLE[i.kind][0] # type: ignore
            pitches = PCChord(notation).components(False)
            for pitch in pitches:
                chords.append(
                    PMNote(
                        pitch=pitch + 36,
                        velocity=127,
                        start=current_units * unit,
                        end=current_units * unit + unit * 2
                    )
                )
        elif isinstance(i, Note):
            melodys.append(
                PMNote(
                    pitch=i.tone + (i.oct + 7) * 12, # type: ignore
                    velocity=127,
                    start=current_units * unit,
                    end=current_units * unit + unit * 2
                )
            )
            current_units += 1
        else:
            raise ValueError(f'不期望的token：{i}')

    ret = PrettyMIDI()
    ret.instruments.extend([Instrument(0) for _ in range(2)])
    ret.instruments[0].notes = melodys
    ret.instruments[1].notes = chords
    return ret

__all__ = ['tokens_id_to_midi', 'transform_from_dir', 'transform_midi']
