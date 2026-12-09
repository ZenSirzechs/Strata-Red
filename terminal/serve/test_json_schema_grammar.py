"""json_schema_grammar: every supported feature, checked with a small GBNF matcher that lives only in this test."""
import json
import re
import unittest

from serve.json_schema_grammar import JSON_OBJECT_GBNF, SchemaGrammarError, schema_to_gbnf


class Gbnf:
    """A set-of-positions matcher for the GBNF subset the converter writes (literals, classes, groups, | * + ? {m,n}).
    Written from the GBNF description; it is not the engine's parser, so it checks the grammar text independently."""

    def __init__(self, text):
        self.rules = {}
        self.memo = {}
        for line in text.strip().split("\n"):
            name, _, body = line.partition(" ::= ")
            self.src, self.i = body, 0
            self.rules[name.strip()] = self.alternation()
            assert self.i == len(body), f"parse stopped at {body[self.i:self.i + 30]!r} in {line[:60]!r}"

    # ---- parsing
    def peek(self):
        while self.i < len(self.src) and self.src[self.i] == " ":
            self.i += 1
        return self.src[self.i] if self.i < len(self.src) else ""

    def alternation(self):
        alts = [self.sequence()]
        while self.peek() == "|":
            self.i += 1
            alts.append(self.sequence())
        return ("alt", alts)

    def sequence(self):
        items = []
        while self.peek() not in ("", "|", ")"):
            items.append(self.repeated())
        return ("seq", items)

    def repeated(self):
        node = self.atom()
        while self.peek() in ("*", "+", "?", "{"):
            ch = self.src[self.i]
            if ch == "{":
                end = self.src.index("}", self.i)
                low, _, high = self.src[self.i + 1:end].partition(",")
                comma = "," in self.src[self.i + 1:end]
                lo, hi = int(low), (int(high) if high else None) if comma else int(low)
                self.i = end + 1
            else:
                lo, hi = {"*": (0, None), "+": (1, None), "?": (0, 1)}[ch]
                self.i += 1
            node = ("rep", node, lo, hi)
        return node

    def char(self):
        ch = self.src[self.i]
        if ch != "\\":
            self.i += 1
            return ch
        nxt = self.src[self.i + 1]
        if nxt == "x":
            value, self.i = chr(int(self.src[self.i + 2:self.i + 4], 16)), self.i + 4
            return value
        self.i += 2
        return {"n": "\n", "r": "\r", "t": "\t"}.get(nxt, nxt)

    def atom(self):
        ch = self.peek()
        if ch == '"':
            self.i += 1
            out = []
            while self.src[self.i] != '"':
                out.append(self.char())
            self.i += 1
            return ("lit", "".join(out))
        if ch == "[":
            self.i += 1
            negate = self.src[self.i] == "^"
            self.i += negate
            spans = []
            while self.src[self.i] != "]":
                low = self.char()
                if self.src[self.i] == "-" and self.src[self.i + 1] != "]":
                    self.i += 1
                    spans.append((low, self.char()))
                else:
                    spans.append((low, low))
            self.i += 1
            return ("cls", negate, spans)
        if ch == "(":
            self.i += 1
            node = self.alternation()
            assert self.peek() == ")"
            self.i += 1
            return node
        start = self.i
        while self.i < len(self.src) and (self.src[self.i].isalnum() or self.src[self.i] == "-"):
            self.i += 1
        assert self.i > start, f"unexpected {self.src[self.i:self.i + 10]!r}"
        return ("ref", self.src[start:self.i])

    # ---- matching: the set of end positions
    def ends(self, node, text, starts):
        kind = node[0]
        out = set()
        if kind == "lit":
            for p in starts:
                if text.startswith(node[1], p):
                    out.add(p + len(node[1]))
        elif kind == "cls":
            for p in starts:
                if p < len(text):
                    hit = any(a <= text[p] <= b for a, b in node[2])
                    if hit != node[1]:
                        out.add(p + 1)
        elif kind == "ref":
            for p in starts:
                key = (node[1], p)
                if key not in self.memo:
                    self.memo[key] = ()                     # a left-recursive loop matches nothing, never hangs
                    self.memo[key] = tuple(self.ends(self.rules[node[1]], text, {p}))
                out.update(self.memo[key])
        elif kind == "alt":
            for alt in node[1]:
                out |= self.ends(alt, text, starts)
        elif kind == "seq":
            out = set(starts)
            for item in node[1]:
                out = self.ends(item, text, out)
                if not out:
                    break
        elif kind == "rep":
            _, inner, low, high = node
            current, seen = set(starts), set()
            if low == 0:
                out |= current
            count = 0
            while current and (high is None or count < high):
                current = self.ends(inner, text, current)
                count += 1
                if high is None:
                    current -= seen                         # no new position: stop looping
                    seen |= current
                if count >= low:
                    out |= current
        return out

    def matches(self, text):
        self.memo = {}
        return len(text) in self.ends(("ref", "root"), text, {0})


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class Converter(unittest.TestCase):
    def accepts(self, schema, *good):
        grammar = Gbnf(schema_to_gbnf(schema))
        for sample in good:
            text = sample if isinstance(sample, str) else compact(sample)
            self.assertTrue(grammar.matches(text), f"should accept {text!r}")

    def rejects(self, schema, *bad):
        grammar = Gbnf(schema_to_gbnf(schema))
        for sample in bad:
            text = sample if isinstance(sample, str) else compact(sample)
            self.assertFalse(grammar.matches(text), f"should reject {text!r}")

    def test_json_object_grammar(self):
        grammar = Gbnf(JSON_OBJECT_GBNF)
        for text in ('{}', '{"a":1}', '{"a": [1, 2.5e3, "x", null, true, {"b": {}}]}', '{ "a" : "\\u00e9\\n" }',
                     '{\n"a":1}'):
            self.assertTrue(grammar.matches(text), text)
        for text in ('[]', '1', '{"a":}', '{"a":1,}', '{"a":01}', '"x"', '{"a":1} ', '{"a":"\n"}', "{'a':1}"):
            self.assertFalse(grammar.matches(text), text)

    def test_whitespace_is_at_most_one_space_or_newline(self):
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
        self.accepts(schema, '{"a":1}', '{ "a" : 1 }', '{\n"a"\n:\n1\n}')
        self.rejects(schema, '{  "a":1}', '{"a":  1}', '{"a":1  }', '{"a":1}\n', ' {"a":1}', '{"a"\t:1}')

    def test_object_required_and_schema_order(self):
        schema = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "boolean"},
                                                   "c": {"type": "string"}}, "required": ["a", "c"]}
        self.accepts(schema, {"a": 1, "c": "x"}, {"a": 1, "b": True, "c": "x"})
        self.rejects(schema, {"a": 1}, {"c": "x"}, {"c": "x", "a": 1}, {"a": 1, "c": "x", "b": False},
                     {"a": 1, "b": True}, {"a": 1, "c": "x", "d": 1}, {}, '{"a":1,,"c":"x"}', '{"a":1,"c":"x",}')

    def test_optional_keys_keep_commas_right(self):
        schema = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"},
                                                   "c": {"type": "integer"}}}
        self.accepts(schema, {}, {"a": 1}, {"b": 2}, {"c": 3}, {"a": 1, "b": 2}, {"a": 1, "c": 3},
                     {"b": 2, "c": 3}, {"a": 1, "b": 2, "c": 3})
        self.rejects(schema, '{,"a":1}', '{"a":1,}', '{"b":2,"a":1}', '{"a":1 "b":2}', '{"d":1}', '{"a":1,"a":1}')
        middle = {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"},
                                                   "c": {"type": "integer"}}, "required": ["b"]}
        self.accepts(middle, {"b": 1}, {"a": 1, "b": 1}, {"b": 1, "c": 1}, {"a": 1, "b": 1, "c": 1})
        self.rejects(middle, {}, {"a": 1}, {"c": 1}, {"a": 1, "c": 1})

    def test_additional_properties_false_and_absent_mean_no_extra_keys(self):
        for extra in ({"additionalProperties": False}, {}):
            schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], **extra}
            self.accepts(schema, {"a": 1})
            self.rejects(schema, {"a": 1, "z": 2}, {"z": 2})
        self.rejects({"type": "object", "properties": {}, "additionalProperties": False}, {"z": 1})
        self.accepts({"type": "object", "properties": {}, "additionalProperties": False}, {})

    def test_free_form_objects(self):
        self.accepts({"type": "object"}, {}, {"a": [1, {"b": None}]})
        self.rejects({"type": "object"}, [1], "1")
        typed = {"type": "object", "additionalProperties": {"type": "integer"}}
        self.accepts(typed, {}, {"x": 1, "y": 2})
        self.rejects(typed, {"x": "s"})

    def test_required_key_without_a_property_takes_any_value(self):
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a", "z"]}
        self.accepts(schema, {"a": 1, "z": [1]}, {"a": 1, "z": "s"})
        self.rejects(schema, {"a": 1})

    def test_string_with_escapes_and_bounds(self):
        wrap = lambda s: {"type": "object", "properties": {"s": s}, "required": ["s"]}      # noqa: E731
        plain = wrap({"type": "string"})
        self.accepts(plain, {"s": ""}, {"s": "abc"}, {"s": 'a"b\\c\n'}, '{"s":"\\u00e9\\n\\\\\\/"}', {"s": "é€😀"})
        self.rejects(plain, '{"s":"a"b"}', '{"s":"\\x"}', '{"s":"\\u00g0"}', '{"s":"line\nbreak"}', '{"s":"a\\"}', '{"s":1}')
        bounded = wrap({"type": "string", "minLength": 2, "maxLength": 4})
        self.accepts(bounded, {"s": "ab"}, {"s": "abcd"}, {"s": "a\nb"}, '{"s":"\\n\\u0041"}')
        self.rejects(bounded, {"s": ""}, {"s": "a"}, {"s": "abcde"})
        self.accepts(wrap({"type": "string", "maxLength": 0}), {"s": ""})
        self.rejects(wrap({"type": "string", "maxLength": 0}), {"s": "a"})
        self.accepts(wrap({"type": "string", "minLength": 3}), {"s": "abc"}, {"s": "abcdefgh"})
        self.rejects(wrap({"type": "string", "minLength": 3}), {"s": "ab"})

    def test_enum_const_and_special_characters(self):
        schema = {"enum": ["a", 1, None, True, 2.5, "q\"uote\\", "é"]}
        wrap = {"type": "object", "properties": {"v": schema}, "required": ["v"]}
        self.accepts(wrap, {"v": "a"}, {"v": 1}, {"v": None}, {"v": True}, {"v": 2.5}, {"v": 'q"uote\\'}, {"v": "é"})
        self.rejects(wrap, {"v": "b"}, {"v": 2}, {"v": False}, {"v": "A"}, {"v": "a "})
        const = {"type": "object", "properties": {"k": {"const": "qx7"}, "n": {"const": 5}}, "required": ["k", "n"]}
        self.accepts(const, {"k": "qx7", "n": 5})
        self.rejects(const, {"k": "qx", "n": 5}, {"k": "qx7", "n": 6})
        self.accepts({"type": "object", "properties": {"v": {"enum": [{"a": 1}, [1, 2]]}}, "required": ["v"]},
                     {"v": {"a": 1}}, {"v": [1, 2]})

    def test_scalars(self):
        wrap = lambda s: {"type": "object", "properties": {"v": s}, "required": ["v"]}      # noqa: E731
        self.accepts(wrap({"type": "boolean"}), {"v": True}, {"v": False})
        self.rejects(wrap({"type": "boolean"}), {"v": "true"}, {"v": None}, '{"v":True}')
        self.accepts(wrap({"type": "null"}), {"v": None})
        self.rejects(wrap({"type": "null"}), {"v": 0}, '{"v":nul}')
        self.accepts(wrap({"type": "integer"}), {"v": 0}, {"v": -12}, {"v": 905})
        self.rejects(wrap({"type": "integer"}), '{"v":1.5}', '{"v":01}', '{"v":-}', '{"v":"1"}', '{"v":+1}', '{"v":1e3}')
        self.accepts(wrap({"type": "number"}), {"v": 0}, {"v": -1.5}, {"v": 2.5e10}, '{"v":1E-3}', '{"v":0.001}')
        self.rejects(wrap({"type": "number"}), '{"v":.5}', '{"v":1.}', '{"v":1e}', '{"v":00.1}', '{"v":NaN}')
        self.rejects(wrap({"type": "integer"}), '{"v":' + "9" * 40 + "}")        # digits are bounded

    def test_arrays(self):
        wrap = lambda s: {"type": "object", "properties": {"v": s}, "required": ["v"]}      # noqa: E731
        plain = wrap({"type": "array", "items": {"type": "integer"}})
        self.accepts(plain, {"v": []}, {"v": [1]}, {"v": [1, 2, 3]}, '{"v":[ 1 , 2 ]}')
        self.rejects(plain, {"v": ["a"]}, '{"v":[1,]}', '{"v":[,1]}', '{"v":[1 2]}', {"v": {}})
        bounded = wrap({"type": "array", "items": {"type": "string"}, "minItems": 2, "maxItems": 3})
        self.accepts(bounded, {"v": ["a", "b"]}, {"v": ["a", "b", "c"]})
        self.rejects(bounded, {"v": []}, {"v": ["a"]}, {"v": ["a", "b", "c", "d"]})
        self.accepts(wrap({"type": "array", "items": {"type": "integer"}, "minItems": 1}), {"v": [1]}, {"v": [1] * 9})
        self.rejects(wrap({"type": "array", "items": {"type": "integer"}, "minItems": 1}), {"v": []})
        exact = wrap({"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2})
        self.accepts(exact, {"v": [1, 2]})
        self.rejects(exact, {"v": [1]}, {"v": [1, 2, 3]})
        self.accepts(wrap({"type": "array", "items": {"type": "integer"}, "maxItems": 0}), {"v": []})
        self.rejects(wrap({"type": "array", "items": {"type": "integer"}, "maxItems": 0}), {"v": [1]})
        self.accepts(wrap({"type": "array"}), {"v": [1, "a", None, {"a": []}]})
        self.accepts(wrap({"type": "array", "items": {"type": "integer"}, "maxItems": 1}), {"v": []}, {"v": [4]})
        self.rejects(wrap({"type": "array", "items": {"type": "integer"}, "maxItems": 1}), {"v": [4, 5]})

    def test_a_minimum_beyond_the_engine_limit_is_lowered_not_refused(self):
        grammar = schema_to_gbnf({"type": "object", "properties": {"v": {"type": "array", "minItems": 5000,
                                                                          "items": {"type": "integer"}}},
                                  "required": ["v"]})
        self.assertNotIn("4999", grammar)
        self.assertNotIn("5000", grammar)
        grammar = schema_to_gbnf({"type": "object", "properties": {"v": {"type": "string", "maxLength": 99999}},
                                  "required": ["v"]})
        self.assertNotIn("99999", grammar)

    def test_nested_objects_and_arrays(self):
        schema = {"type": "object", "properties": {
            "user": {"type": "object", "properties": {"name": {"type": "string"}, "tags": {"type": "array",
                     "items": {"type": "string"}}}, "required": ["name", "tags"]},
            "rows": {"type": "array", "items": {"type": "object", "properties": {"n": {"type": "integer"}},
                                                "required": ["n"]}}}, "required": ["user", "rows"]}
        self.accepts(schema, {"user": {"name": "a", "tags": ["x", "y"]}, "rows": [{"n": 1}, {"n": 2}]},
                     {"user": {"name": "a", "tags": []}, "rows": []})
        self.rejects(schema, {"user": {"name": "a"}, "rows": []}, {"user": {"name": "a", "tags": []}, "rows": [{}]},
                     {"user": {"name": "a", "tags": [1]}, "rows": []})

    def test_any_of_one_of_and_type_lists(self):
        wrap = lambda s: {"type": "object", "properties": {"v": s}, "required": ["v"]}      # noqa: E731
        for key in ("anyOf", "oneOf"):
            schema = wrap({key: [{"type": "integer"}, {"type": "string", "maxLength": 2}, {"type": "null"}]})
            self.accepts(schema, {"v": 3}, {"v": "ab"}, {"v": None})
            self.rejects(schema, {"v": "abc"}, {"v": True}, {"v": [1]})
        multi = wrap({"type": ["string", "null"]})
        self.accepts(multi, {"v": "x"}, {"v": None})
        self.rejects(multi, {"v": 1})
        root = {"anyOf": [{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
                          {"type": "object", "properties": {"b": {"type": "boolean"}}, "required": ["b"]}]}
        self.accepts(root, {"a": 1}, {"b": True})
        self.rejects(root, {"a": True}, {"c": 1}, {})

    def test_local_refs_defs_definitions_and_recursion(self):
        schema = {"type": "object", "properties": {"p": {"$ref": "#/$defs/point"}, "q": {"$ref": "#/definitions/n"}},
                  "required": ["p", "q"],
                  "$defs": {"point": {"type": "object", "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                                      "required": ["x", "y"]}},
                  "definitions": {"n": {"type": "string", "maxLength": 2}}}
        self.accepts(schema, {"p": {"x": 1, "y": 2}, "q": "ab"})
        self.rejects(schema, {"p": {"x": 1}, "q": "ab"}, {"p": {"x": 1, "y": 2}, "q": "abc"})
        tree = {"$ref": "#/$defs/node", "$defs": {"node": {"type": "object", "properties": {
            "v": {"type": "integer"}, "kids": {"type": "array", "items": {"$ref": "#/$defs/node"}}},
            "required": ["v"]}}}
        self.accepts(tree, {"v": 1}, {"v": 1, "kids": [{"v": 2}, {"v": 3, "kids": [{"v": 4}]}]})
        self.rejects(tree, {"v": 1, "kids": [{"kids": []}]})
        with self.assertRaises(SchemaGrammarError):
            schema_to_gbnf({"type": "object", "properties": {"a": {"$ref": "#/$defs/missing"}}})
        with self.assertRaises(ValueError):
            schema_to_gbnf({"type": "object", "properties": {"a": {"$ref": "https://example.com/x"}}})

    def test_all_of_merges_object_members(self):
        schema = {"allOf": [{"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
                            {"type": "object", "properties": {"b": {"type": "integer"}}, "required": ["b"]}]}
        self.accepts(schema, {"a": 1, "b": 2})
        self.rejects(schema, {"a": 1}, {"b": 2})

    def test_unenforced_keywords_are_ignored_not_fatal(self):
        schema = {"type": "object", "properties": {
            "s": {"type": "string", "pattern": "^a", "format": "email"}, "n": {"type": "integer", "minimum": 5,
                                                                                "maximum": 9}},
            "required": ["s", "n"]}
        self.accepts(schema, {"s": "zzz", "n": 1})         # the post-validation checks these

    def test_the_grammar_is_plain_gbnf_the_engine_parses(self):
        text = schema_to_gbnf({"type": "object", "properties": {"a": {"type": "string", "maxLength": 5}},
                               "required": ["a"]})
        self.assertTrue(text.startswith("root ::= "))
        self.assertNotIn("\x00", text)
        for line in text.strip().split("\n"):
            self.assertRegex(line, r"^[a-zA-Z0-9-]+ ::= \S")
        self.assertLess(len(text.encode()), 65536)
        self.assertIsNone(re.search(r"<\[", text))          # no token references


if __name__ == "__main__":
    unittest.main()
