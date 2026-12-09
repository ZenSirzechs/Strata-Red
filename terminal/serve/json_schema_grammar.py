"""A JSON Schema as a GBNF grammar, so the engine's grammar decoder keeps a reply inside the schema token by token.

Written for the subset of GBNF that engine/src/core/grammar.cpp parses: rules, `|`, groups, literals, character
classes, `*` `+` `?` and `{m,n}` (the engine caps a count at 2000; a bigger minimum is lowered to 2000 and a bigger
maximum becomes "no maximum"; the post-validation in structured.py still checks the schema as written).

What it enforces: object properties (in the schema's order; only the listed keys), required, string (with minLength
and maxLength), enum, const, boolean, null, integer, number, array (items, minItems, maxItems), nested values,
anyOf/oneOf (alternatives), a `type` that is a list, and local `$ref` to `#/$defs/...` or `#/definitions/...`.
Between tokens there is at most one space or newline, so the model cannot loop on whitespace. Numbers are written with
a bounded number of digits for the same reason.

What it leaves to the post-validation: pattern, format, numeric bounds, multipleOf, uniqueItems, prefixItems,
allOf (object members are merged), additionalProperties other than false (extra keys are never produced) and the like.
"""
import json

JSON_VALUE_RULES = r'''sp ::= [ \n]?
char ::= [^"\\\x00-\x1F] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4})
string ::= "\"" char* "\""
integer ::= "-"? ("0" | [1-9] [0-9]{0,17})
number ::= "-"? ("0" | [1-9] [0-9]{0,17}) ("." [0-9]{1,15})? ([eE] [-+]? [0-9]{1,3})?
boolean ::= "true" | "false"
null ::= "null"
value ::= object | array | string | number | boolean | null
object ::= "{" sp (pair (sp "," sp pair)* sp)? "}"
pair ::= string sp ":" sp value
array ::= "[" sp (value (sp "," sp value)* sp)? "]"
'''

# any JSON object (response_format json_object)
JSON_OBJECT_GBNF = "root ::= object\n" + JSON_VALUE_RULES

_MAX_COUNT = 2000                       # the engine's limit on a {m,n} repetition


class SchemaGrammarError(ValueError):
    pass


def _literal(text: str) -> str:
    """`text` as a GBNF string literal."""
    out = ['"']
    for ch in text:
        if ch == "\\":
            out.append("\\\\")
        elif ch == '"':
            out.append('\\"')
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif ord(ch) < 0x20 or ord(ch) == 0x7F:
            out.append("\\x%02X" % ord(ch))
        else:
            out.append(ch)
    out.append('"')
    return "".join(out)


def _count(low: int, high) -> str:
    """The repetition suffix for `low` to `high` copies (high None: no maximum)."""
    low = min(low, _MAX_COUNT)
    if high is not None and high > _MAX_COUNT:
        high = None
    if high is None:
        return {0: "*", 1: "+"}.get(low, "{%d,}" % low)
    if low == high:
        return "{%d}" % low
    if (low, high) == (0, 1):
        return "?"
    return "{%d,%d}" % (low, high)


def _int(value, default=None):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
        return default
    return int(value)


class _Converter:
    def __init__(self, root):
        self.root = root
        self.rules = {}                 # name -> body, in creation order
        self.counter = 0
        self.refs = {}                  # "$ref" string -> rule name

    def fresh(self, hint):
        self.counter += 1
        return f"{hint}-{self.counter}"

    def add(self, hint, body):
        name = self.fresh(hint)
        self.rules[name] = body
        return name

    # ---- references
    def resolve(self, ref):
        if not ref.startswith("#"):
            raise SchemaGrammarError("only local $ref values (#...) are supported")
        target = self.root
        for part in ref[1:].split("/")[1:]:
            part = part.replace("~1", "/").replace("~0", "~")
            if isinstance(target, list) and part.isdigit() and int(part) < len(target):
                target = target[int(part)]
            elif isinstance(target, dict) and part in target:
                target = target[part]
            else:
                raise SchemaGrammarError(f"cannot resolve $ref {ref}")
        return target

    def ref_rule(self, ref):
        if ref in self.refs:
            return self.refs[ref]
        name = self.fresh("ref")
        self.refs[ref] = name           # set first: a recursive schema refers to its own rule
        self.rules[name] = self.expr(self.resolve(ref))
        return name

    # ---- schema -> expression
    def expr(self, schema):
        """A GBNF expression (a rule name, a literal or a parenthesised alternation) for `schema`."""
        if schema is True or schema == {}:
            return "value"
        if not isinstance(schema, dict):
            return "value"
        if isinstance(schema.get("$ref"), str):
            return self.ref_rule(schema["$ref"])
        if "const" in schema:
            return _literal(json.dumps(schema["const"], ensure_ascii=False, separators=(",", ":")))
        if isinstance(schema.get("enum"), list) and schema["enum"]:
            return "(" + " | ".join(_literal(json.dumps(v, ensure_ascii=False, separators=(",", ":")))
                                    for v in schema["enum"]) + ")"
        for key in ("anyOf", "oneOf"):
            branches = schema.get(key)
            if isinstance(branches, list) and branches:
                return "(" + " | ".join(self.expr(b) for b in branches) + ")"
        if isinstance(schema.get("allOf"), list):
            merged = self.merge_all_of(schema)
            if merged is not None:
                return self.expr(merged)
        kind = schema.get("type")
        if isinstance(kind, list):
            kinds = [k for k in kind if isinstance(k, str)]
            if not kinds:
                return "value"
            return "(" + " | ".join(self.typed(k, schema) for k in kinds) + ")"
        if isinstance(kind, str):
            return self.typed(kind, schema)
        if "properties" in schema or "required" in schema:
            return self.typed("object", schema)
        if "items" in schema:
            return self.typed("array", schema)
        return "value"

    def merge_all_of(self, schema):
        """The schema with its allOf object members folded in; None when it is not just objects."""
        merged = {k: v for k, v in schema.items() if k != "allOf"}
        props, required = dict(merged.get("properties") or {}), list(merged.get("required") or [])
        for part in schema["allOf"]:
            if isinstance(part, dict) and isinstance(part.get("$ref"), str):
                try:
                    part = self.resolve(part["$ref"])
                except SchemaGrammarError:
                    return None
            if not isinstance(part, dict) or part.get("type") not in (None, "object"):
                return None
            props.update(part.get("properties") or {})
            required += [r for r in part.get("required") or [] if r not in required]
        if not props:
            return None
        merged.update({"type": "object", "properties": props, "required": required})
        return merged

    def typed(self, kind, schema):
        if kind == "string":
            low, high = _int(schema.get("minLength"), 0), _int(schema.get("maxLength"))
            if low == 0 and high is None:
                return "string"
            if high == 0:
                return '"\\"\\""'
            return self.add("str", '"\\"" char%s "\\""' % _count(low, high))
        if kind in ("integer", "number", "boolean", "null"):
            return kind
        if kind == "array":
            return self.array(schema)
        if kind == "object":
            return self.object(schema)
        return "value"

    def array(self, schema):
        items = schema.get("items")
        item = self.expr(items) if isinstance(items, (dict, bool)) else "value"
        low, high = _int(schema.get("minItems"), 0), _int(schema.get("maxItems"))
        if high is not None and high < low:
            high = low
        if high == 0:
            return '"[" sp "]"'
        more = _count(max(low - 1, 0), None if high is None else high - 1)
        rest = "" if more == "{0}" else f' (sp "," sp {item}){more}'
        if low == 0:
            return self.add("arr", f'"[" sp ({item}{rest} sp)? "]"')
        return self.add("arr", f'"[" sp {item}{rest} sp "]"')

    def object(self, schema):
        props = schema.get("properties")
        props = dict(props) if isinstance(props, dict) else {}
        required = [r for r in schema.get("required") or [] if isinstance(r, str)]
        extra = schema.get("additionalProperties")
        if not props and not required:
            if extra is False:
                return self.add("obj", '"{" sp "}"')
            value = self.expr(extra) if isinstance(extra, dict) else "value"
            pair = self.add("pair", f'string sp ":" sp {value}')
            return self.add("obj", f'"{{" sp ({pair} (sp "," sp {pair})* sp)? "}}"')
        for name in required:           # a required key the schema does not describe: any value
            props.setdefault(name, True)
        names = list(props)
        need = [n in required for n in names]
        kvs = [self.add("kv", f'{_literal(json.dumps(n, ensure_ascii=False))} sp ":" sp {self.expr(props[n])}')
               for n in names]
        count = len(names)
        # needs_from[i]: some key at i or later is required
        needs_from = [any(need[i:]) for i in range(count + 1)]
        tails = {}                      # (comma, i) -> rule name: one or more keys from i on, never empty

        def tail(comma, i):
            if i >= count:
                return None
            if (comma, i) in tails:
                return tails[(comma, i)]
            name = self.fresh("fromN" if comma else "fromF")
            tails[(comma, i)] = name
            lead = 'sp "," sp ' if comma else ""
            after = tail(True, i + 1)
            if after is None:
                follow = ""
            else:
                follow = f" {after}" if needs_from[i + 1] else f" {after}?"
            alts = [f"{lead}{kvs[i]}{follow}"]
            if not need[i]:
                skip = tail(comma, i + 1)
                if skip is not None:
                    alts.append(skip)
            self.rules[name] = " | ".join(alts)
            return name

        first = tail(False, 0)
        if needs_from[0]:
            return self.add("obj", f'"{{" sp {first} sp "}}"')
        return self.add("obj", f'"{{" sp ({first} sp)? "}}"')


def schema_to_gbnf(schema: dict) -> str:
    """The GBNF grammar (root rule `root`) for the JSON Schema `schema`. Raises SchemaGrammarError (a ValueError)
    for a $ref it cannot resolve."""
    if not isinstance(schema, dict):
        raise SchemaGrammarError("the schema must be an object")
    conv = _Converter(schema)
    root = conv.expr(schema)
    lines = [f"root ::= {root}"]
    lines += [f"{name} ::= {body}" for name, body in conv.rules.items()]
    return "\n".join(lines) + "\n" + JSON_VALUE_RULES
