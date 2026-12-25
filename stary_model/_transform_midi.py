from pretty_midi import PrettyMIDI, Instrument, Note as PMNote
from typing import cast
from pychord import find_chords_from_notes, Chord as PCChord
from itertools import zip_longest, permutations
from pathlib import Path
from ._vocab_table import *


NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B']
def from_pitches_to_chords(pitches: list[int]) -> set[str]:
    ret: set[str] = set()
    notes = set([NOTE_NAMES[i % 12] for i in pitches])
    for one_of_notes in permutations(notes, len(notes)):
        for i in find_chords_from_notes(list(one_of_notes)):
            ret.add(i.chord.split('/')[0].strip())
    return ret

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
    chords = from_pitches_to_chords(pitches)
    table: dict[str, ChordKind] = {}
    for k, v in KIND_TABLE.items():
        for i in v:
            table[i] = k
    for k in table:
        if k in chords:
            return table[k]
    raise ValueError(f'非法音调列表{pitches} ({','.join(NOTE_NAMES[i % 12] for i in pitches)})，和弦集合为{chords}')

def quantize(notes: list[PMNote], unit: float):
    """这个函数由AI编写"""
    if unit <= 0:
        raise ValueError('unit必须大于0')

    notes.sort(key=lambda n: n.start)
    ret: list[list[PMNote]] = []
    for i in notes:
        step = max(0, int(i.start / unit + 0.5))
        while len(ret) <= step:
            ret.append([])
        ret[step].append(i)
    return ret

BEAT_PEICES = 2
LENGTH = 1024   # 二的n次方吉利

def transform_midi(midi: PrettyMIDI, offset = 0):
    [melody_instr, chords_instr] = cast(list[Instrument], midi.instruments[0:2])
    melody, chords = cast(tuple[list[PMNote], list[PMNote]], (melody_instr.notes, chords_instr.notes))
    unit = 60 / midi.estimate_tempo() / BEAT_PEICES
    quantized_melody = quantize(melody, unit)
    quantized_chords = quantize(chords, unit)
    token_lst: list[Token] = []
    for m, c in zip_longest(quantized_melody, quantized_chords, fillvalue=[]):
        if c:
            pitches = [cast(int, i.pitch) for i in c]
            kind = infer_kind(pitches)
            token_lst.append(Chord(kind=kind)) # type: ignore
        m.sort(key=lambda n: n.pitch, reverse=True)
        if m:
            note = m[0]
            token_lst.append(Note(tone=note.pitch % 12, oct=note.pitch // 12 - 6 + offset)) # type: ignore
        else:
            token_lst.append(Empty())
    if len(token_lst) > LENGTH - 1:
        raise ValueError('midi太长了')
    ret = token_lst + [End()] + [Padding()] * (LENGTH - 1 - len(token_lst))
    assert len(ret) == LENGTH
    return ret

def transform_from_dir(dir: str, reproduce = True, print_progress = True):
    ret: list[list[Token]] = []
    for i in Path(dir).iterdir():
        if print_progress:
            print(f'Transforming {str(i)}')
        midi = PrettyMIDI(i)
        all_offset: list[list[Token]] = []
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

def tokens_id_to_midi(token_lst: list[Token], bpm=140):
    unit = 60 / bpm / BEAT_PEICES
    melodys: list[PMNote] = []
    chords: list[PMNote] = []

    current_units = 0
    for i in token_lst:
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
