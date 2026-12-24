from pydantic import BaseModel, ConfigDict
from typing import ClassVar, Self, cast

class VocabError(Exception): pass

class Token(BaseModel):
    """是pydantic.BaseModel子类，通过实现和整数的相互转换和max类变量，配合VocabTable类就能得到词表。
    注意，max不要重复赋值，不要赋给实例，以防出现未定义行为"""
    model_config = ConfigDict(strict=True, frozen=True)
    _tokenizer: ClassVar['VocabTable']
    max: ClassVar[int] = 0

    def __str__(self) -> str:
        origin = super().__str__()
        if origin:
            return f'[{self.__class__.__name__}({origin})]'
        else:
            return f'[{self.__class__.__name__}]'

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        def __init_subclass__(*a, **k):
            raise VocabError('禁止继承Token的子类')
        cls.__init_subclass__ = __init_subclass__
    
    def to_int(self) -> int:
        ret = self.raw_to_int()
        if not (0 <= ret <= self.max):
            raise VocabError(f'整数{ret}超出范围{0}~{self.max}')
        return ret

    @classmethod
    def from_int(cls, integer: int) -> Self:
        if not (0 <= integer <= cls.max):
            raise VocabError(f'整数{integer}超出范围{0}~{cls.max}')
        return cls.raw_from_int(integer)

    @property
    def token_id(self) -> int:
        try:
            return self.__class__._tokenizer._get_id(self)
        except AttributeError as e:
            raise VocabError('Token没有被注册却被访问id') from e

    def raw_to_int(self) -> int:
        """把对象转换为整数，to_int会在调用它的同时，用0和max检查转换结果。
        一定要和raw_from_int成对重写"""
        return 0

    @classmethod
    def raw_from_int(cls, integer: int) -> Self:
        """把整数转换为对象，from_int会在调用它的同时，用0和max检查整数。
        一定要和raw_to_int成对重写"""
        return cls()

class VocabTable:
    """注册Token，获取一个永远以0开始id，以size属性为词量的id连续词表"""
    def __init__(self) -> None:
        self._token_kinds: list[type[Token]] = []
        self._register_terminated = False
        self._size: int | None = None

    def register(self, token_kind: type[Token]):
        if self._register_terminated:
            raise VocabError('注册已经终止')
        self._token_kinds.append(token_kind)
        token_kind._tokenizer = self
        return token_kind

    @property
    def size(self) -> int:
        if not self._register_terminated:
            raise VocabError('注册还未终止')
        return cast(int, self._size)

    def terminate_register(self, validate = True):
        size = 0
        for i in self._token_kinds:
            size += i.max + 1
        self._size = size
        if validate:
            tokens = []
            for i in range(size):
                kind = self._get_token(i)
                if self._get_id(kind) != i:
                    raise VocabError('token映射检查未通过：token无法正确转回id')
                tokens.append(kind)
            tokens_set = set(tokens)
            if len(tokens) != len(tokens_set):
                raise VocabError('token映射检查未通过：id存在一对多')
        self._register_terminated = True

    def __getitem__(self, key: int) -> Token:
        if not self._register_terminated:
            raise VocabError('注册还未终止')
        return self._get_token(key)

    def _get_token(self, token_id: int) -> Token:
        integer = token_id
        if 0 <= integer < cast(int, self._size):
            for i in self._token_kinds:
                if 0 <= integer <= i.max:
                    return i.from_int(integer)
                integer -= i.max + 1
        raise VocabError(f'token id {token_id}不合法')

    def _get_id(self, token_kind: Token) -> int:
        offset = 0
        for i in self._token_kinds:
            if type(token_kind) is i:
                return token_kind.to_int() + offset
            offset += i.max + 1
        raise VocabError(f'token kind {token_kind}不合法')

__all__ = ['VocabError', 'Token', 'VocabTable']
