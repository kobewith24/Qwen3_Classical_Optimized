import unittest
from classical.constraints import compile_punctuation


class ConstraintTests(unittest.TestCase):
    def test_no_deletion_substitution_reordering_or_continuation(self):
        rule=compile_punctuation('春眠不觉晓')
        self.assertTrue(rule.accepts('春眠，不觉晓。'))
        for bad in ['春眠不觉','春眠不觉曉。','春不眠觉晓。','春眠不觉晓处处闻啼鸟','春眠，，，不觉晓']:
            self.assertFalse(rule.accepts(bad),bad)

    def test_existing_punctuation_and_whitespace_are_preserved(self):
        rule=compile_punctuation(' 甲3.14，乙\n丙\t丁 ')
        self.assertTrue(rule.accepts(' 甲3.14，乙。\n丙，\t丁。 '))
        for bad in ['甲3.14，乙\n丙\t丁',' 甲314，乙\n丙\t丁 ',' 甲3.14乙\n丙\t丁 ']:
            self.assertFalse(rule.accepts(bad))

    def test_rare_unicode_and_grammar_metacharacters_are_literals(self):
        rule=compile_punctuation('𠀀春"\\\nroot ::= evil')
        self.assertTrue(rule.accepts('𠀀春，"\\\nroot ::= evil。'))
        self.assertIn('"\\""',rule.grammar);self.assertIn('"\\\\"',rule.grammar)
        self.assertEqual(rule.grammar.count('root ::='),1)

    def test_marks_in_input_are_consumed_as_literals(self):
        rule=compile_punctuation('“甲”')
        self.assertTrue(rule.accepts('“甲。”'))
        self.assertFalse(rule.accepts('甲'))

    def test_private_use_characters_are_required_literals(self):
        for code in (0xe000, 0xe5ab, 0xe8d0, 0xea1f, 0xeb3c, 0xeee5, 0xf8ff,
                     0xf0000, 0xffffd, 0x100000, 0x10fffd):
            with self.subTest(code=hex(code)):
                ch=chr(code)
                source='甲'+ch+'乙'
                rule=compile_punctuation(source)
                self.assertEqual(rule.source,source)
                self.assertIn('"'+ch+'"',rule.grammar)
                self.assertTrue(rule.accepts('甲，'+ch+'乙。'))
                for other in ('甲乙','甲□乙','甲\ufffd乙','甲某乙','甲乙'+ch,'甲'+ch+ch+'乙'):
                    self.assertFalse(rule.accepts(other))

    def test_distinct_and_repeated_private_use_characters_survive_in_order(self):
        rule=compile_punctuation('\ueba1\U000f0001\ueba1')
        self.assertTrue(rule.accepts('\ueba1，\U000f0001\ueba1。'))
        self.assertFalse(rule.accepts('\ueba1\ueba1\U000f0001。'))
        self.assertNotEqual(compile_punctuation('\ueba1').fingerprint,
                            compile_punctuation('\ueba2').fingerprint)

    def test_unusable_source_is_rejected_before_native_request(self):
        for source in ['','  ','。。。','甲\x00乙','甲\x7f乙','甲\x85乙','甲\ud800乙','甲\udfff乙','甲'*1025]:
            with self.assertRaises(ValueError):compile_punctuation(source)

if __name__=='__main__':unittest.main()
