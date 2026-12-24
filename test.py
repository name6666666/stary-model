from vocab_table import *


vocab = VocabTable()

@vocab.register
class Test(TokenKind):
    max = 67
    foo: int = 91

@vocab.register
class Foo(TokenKind):
    max = 78
    fuck: int = 91

vocab.terminate_register()
