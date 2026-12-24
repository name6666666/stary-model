from .vocab_table import *
from enum import auto, IntEnum
from typing import Any, Self


vocab = VocabTable()

@vocab.register
class Padding(Token): pass

@vocab.register
class End(Token): pass

class ChordKind(IntEnum):
    C = auto()
    D = auto()
    E = auto()
    F = auto()
    A = auto()
    DD = auto()
    DS_MAJ = auto()
    DS_MIN = auto()
    DT_MAJ = auto()
    DT_MIN = auto()

@vocab.register
class Chord(Token):
    max = len(ChordKind) - 1
    kind: ChordKind

    def raw_to_int(self) -> int:
        return self.kind.value - 1

    @classmethod
    def raw_from_int(cls, integer: int) -> Self:
        return cls(kind=ChordKind(integer + 1))

@vocab.register
class Note(Token):
    max = 59
    tone: int
    oct: int

    def model_post_init(self, context: Any) -> None:
        super().model_post_init(context)
        if not (0 <= self.tone <= 11):
            raise ValueError('音调错误')
        if not (-2 <= self.oct <= 2):
            raise ValueError('八度偏移错误')

    def raw_to_int(self) -> int:
        return self.tone + (self.oct + 2) * 12

    @classmethod
    def raw_from_int(cls, integer: int) -> Self:
        tone = integer % 12
        oct = integer // 12 - 2
        return cls(tone=tone, oct=oct)

@vocab.register
class Empty(Token): pass

vocab.terminate_register()

__all__ = ['Empty', 'Note', 'Padding', 'End', 'Chord', 'vocab', 'ChordKind', 'Token']
