from vocab_table import *


vocab = VocabTable()

@vocab.register
class Test(TokenKind):
    a: int = 67

@vocab.register
class Foo(TokenKind):
    pass

vocab.terminate_register()
