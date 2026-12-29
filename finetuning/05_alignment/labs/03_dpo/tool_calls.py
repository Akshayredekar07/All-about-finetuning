"""CPU-only schema, rendering and scoring contract for DPO data version 2.

This validates the JSON Schema subset emitted here, not arbitrary JSON Schema.
Exact comparison preserves string case and whitespace. Defaults are an explicit,
separate comparison policy and never make a required property optional.
"""

import ast
import html
import json
import math
import re

SCORING_VERSION = "tool-calls-v2"
POLICIES = ("exact", "defaults")
EOS_TOKENS = ("<|im_end|>", "<|endoftext|>")
CALL_RE = re.compile(r"<tool_call>\s*<function=([^<>\r\n]+)>(.*?)</function>\s*</tool_call>", re.S)
PARAM_RE = re.compile(r"<parameter=([^<>\r\n]+)>(.*?)</parameter>", re.S)
CONTROL_RE = re.compile(r"<\|[^>]*\|>|</?(?:think|tool_response)>|^\s*(?:user|assistant|system|tool)\s*$", re.M)
TYPE_MAP = {"str": "string", "string": "string", "int": "integer", "integer": "integer",
            "float": "number", "number": "number", "bool": "boolean", "boolean": "boolean",
            "list": "array", "tuple": "array", "dict": "object", "set": "array"}


class SchemaError(ValueError):
    pass


class CompletionError(ValueError):
    pass


def canonical(value):
    """Normalize JSON numbers without making identifiers case-insensitive."""
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return int(value) if value.is_integer() else value
    if isinstance(value, list):
        return [canonical(item) for item in value]
    if isinstance(value, dict):
        return {key: canonical(item) for key, item in value.items()}
    return value


def json_key(value):
    return json.dumps(canonical(value), sort_keys=True, ensure_ascii=False, allow_nan=False)


def _reject_constant(value):
    raise ValueError(f"non-JSON number: {value}")


def _json(text):
    return json.loads(text, parse_constant=_reject_constant)


def _annotation_head(raw):
    depth = 0
    for index, char in enumerate(raw):
        depth += char in "[({"
        depth -= char in "])}"
        if char == "," and depth == 0:
            return raw[:index]
    return raw


def _annotation(node):
    if isinstance(node, ast.Name):
        name = node.id.lower()
        if name in TYPE_MAP:
            result = {"type": TYPE_MAP[name]}
            if name == "set":
                result["uniqueItems"] = True
            return result
        if name in {"none", "nonetype", "null"}:
            return {"type": "null"}
    if isinstance(node, ast.Constant) and node.value is None:
        return {"type": "null"}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return {"anyOf": [_annotation(node.left), _annotation(node.right)]}
    if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
        name = node.value.id.lower()
        values = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        if name in {"optional", "union"}:
            if name == "optional" and len(values) != 1:
                raise SchemaError("Optional requires exactly one type")
            branches = [_annotation(v) for v in values]
            if name == "optional":
                branches.append({"type": "null"})
            return {"anyOf": branches}
        if name in {"list", "set"} and len(values) == 1:
            result = {"type": "array", "items": _annotation(values[0])}
            if name == "set":
                result["uniqueItems"] = True
            return result
        if name == "tuple":
            if len(values) == 2 and isinstance(values[1], ast.Constant) and values[1].value is Ellipsis:
                return {"type": "array", "items": _annotation(values[0])}
            return {"type": "array", "prefixItems": [_annotation(v) for v in values],
                    "minItems": len(values), "maxItems": len(values)}
        if name == "dict" and len(values) == 2 and isinstance(values[0], ast.Name) and values[0].id.lower() == "str":
            return {"type": "object", "additionalProperties": _annotation(values[1])}
    raise SchemaError("unsupported parameter type; manual review required")


def _is_json(value):
    if value is None or type(value) in (str, bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if isinstance(value, list):
        return all(_is_json(item) for item in value)
    if isinstance(value, dict):
        return all(isinstance(key, str) and _is_json(item) for key, item in value.items())
    return False


def value_matches(value, schema):
    if not _is_json(value):
        return False
    if "enum" in schema and json_key(value) not in {json_key(v) for v in schema["enum"]}:
        return False
    if "anyOf" in schema:
        return any(value_matches(value, branch) for branch in schema["anyOf"])
    kind = schema.get("type")
    valid = {
        "string": lambda: isinstance(value, str),
        "integer": lambda: type(value) is int or type(value) is float and math.isfinite(value) and value.is_integer(),
        "number": lambda: type(value) in (int, float) and (type(value) is int or math.isfinite(value)),
        "boolean": lambda: type(value) is bool,
        "null": lambda: value is None,
        "array": lambda: isinstance(value, list),
        "object": lambda: isinstance(value, dict) and all(isinstance(k, str) for k in value),
    }.get(kind)
    if valid is None or not valid():
        return False
    if "enum" in schema and json_key(value) not in {json_key(v) for v in schema["enum"]}:
        return False
    if kind == "array":
        if not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", math.inf):
            return False
        if schema.get("uniqueItems") and len({json_key(v) for v in value}) != len(value):
            return False
        prefix = schema.get("prefixItems", [])
        for index, item in enumerate(value):
            child = prefix[index] if index < len(prefix) else schema.get("items")
            if child is not None and not value_matches(item, child):
                return False
    if kind == "object":
        properties = schema.get("properties", {})
        if not set(schema.get("required", [])).issubset(value):
            return False
        for key, item in value.items():
            child = properties.get(key, schema.get("additionalProperties", True))
            if child is False or isinstance(child, dict) and not value_matches(item, child):
                return False
    return True


def _metadata_default(value, schema):
    if value_matches(value, schema):
        return value
    # Source metadata sometimes writes a numeric default as a JSON string.
    if isinstance(value, str) and schema.get("type") != "string":
        try:
            decoded = _json(value)
            if value_matches(decoded, schema):
                return decoded
        except ValueError:
            pass
    raise SchemaError("default contradicts declared type; manual review required")


def to_json_schema(tool):
    properties, required = {}, []
    for name, spec in tool["parameters"].items():
        raw = str(spec.get("type", "str")).strip()
        try:
            schema = _annotation(ast.parse(_annotation_head(raw), mode="eval").body)
        except (SyntaxError, SchemaError) as exc:
            raise SchemaError(f"{tool['name']}.{name}: {exc}") from exc
        if spec.get("nullable") is True or "default" in spec and spec["default"] is None:
            schema = {"anyOf": [schema, {"type": "null"}]}
        schema["description"] = str(spec.get("description", ""))
        if "default" in spec:
            schema["default"] = _metadata_default(spec["default"], schema)
        if "enum" in spec:
            if not all(value_matches(v, schema) for v in spec["enum"]):
                raise SchemaError("enum contradicts declared type")
            schema["enum"] = spec["enum"]
            if "default" in schema and not value_matches(schema["default"], schema):
                raise SchemaError("default contradicts enum")
        if "required" in spec and type(spec["required"]) is not bool:
            raise SchemaError("required must be a boolean")
        is_required = spec.get("required", not re.search(r",\s*optional\b", raw, re.I) and "default" not in spec)
        if is_required:
            required.append(name)
        properties[name] = schema
    return {"type": "function", "function": {"name": tool["name"],
            "description": tool.get("description", ""), "parameters": {
                "type": "object", "properties": properties, "required": required,
                "additionalProperties": False}}}


def strip_eos(text):
    if not isinstance(text, str):
        raise CompletionError("completion must be text")
    text = text.strip()
    for token in EOS_TOKENS:
        if text.endswith(token):
            return text[:-len(token)].rstrip()
    return text


def convert(raw, json_type):
    """Compatibility helper; typed values are validated separately."""
    return decode_value(raw, {"type": json_type})


def decode_value(raw, schema):
    raw = html.unescape(raw)
    if raw.startswith("\n"):
        raw = raw[1:]
    if raw.endswith("\n"):
        raw = raw[:-1]
    if schema.get("type") == "string":
        return raw
    if "anyOf" in schema:
        try:
            value = _json(raw)
            if value_matches(value, schema):
                return value
        except ValueError:
            pass
        return raw
    try:
        return _json(raw)
    except ValueError:
        return raw


def parse_calls(text, tools, *, calls_only=False):
    text = strip_eos(text)
    definitions = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    matches = list(CALL_RE.finditer(text))
    outside = CALL_RE.sub("", text)
    if CONTROL_RE.search(outside) or any(tag in outside for tag in ("<tool_call", "</tool_call", "<function=", "</function", "<parameter=", "</parameter")):
        raise CompletionError("unfinished markup or conversation/control text")
    if matches:
        if text[matches[-1].end():].strip():
            raise CompletionError("text after tool calls")
        if any(text[a.end():b.start()].strip() for a, b in zip(matches, matches[1:])):
            raise CompletionError("text between tool calls")
        if calls_only and text[:matches[0].start()].strip():
            raise CompletionError("legacy preamble cannot certify a single turn")
    elif calls_only and text:
        raise CompletionError("legacy completion has no verifiable tool-call boundary")
    calls = []
    for match in matches:
        name, body = match.group(1).strip(), match.group(2)
        if PARAM_RE.sub("", body).strip():
            raise CompletionError("unparsed function body")
        arguments = {}
        for key, value in PARAM_RE.findall(body):
            key = key.strip()
            if key in arguments:
                raise CompletionError("duplicate parameter")
            if any(tag in value for tag in ("<tool_call", "<function=", "<parameter=", "<|")):
                raise CompletionError("nested markup in argument")
            schema = definitions.get(name, {}).get("properties", {}).get(key, {"type": "string"})
            arguments[key] = decode_value(value, schema)
        calls.append({"name": name, "arguments": arguments})
    return calls


def validate_calls(calls, tools):
    if not isinstance(calls, list) or not all(isinstance(call, dict) for call in calls):
        raise SchemaError("calls must be a list of objects")
    definitions = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    for call in calls:
        name, arguments = call.get("name"), call.get("arguments")
        if name not in definitions or not value_matches(arguments, definitions[name]):
            raise SchemaError(f"call contradicts schema: {name}")


def keys_of(calls, tools=None, *, policy="exact"):
    if policy not in POLICIES:
        raise ValueError(f"unknown comparison policy: {policy}")
    definitions = {t["function"]["name"]: t["function"]["parameters"] for t in tools or []}
    result = []
    for call in calls:
        arguments = dict(call["arguments"])
        if policy == "defaults":
            schema = definitions.get(call["name"], {})
            for key, spec in schema.get("properties", {}).items():
                if key in arguments and key not in schema.get("required", []) and "default" in spec and json_key(arguments[key]) == json_key(spec["default"]):
                    del arguments[key]
        result.append(json_key([call["name"], arguments]))
    return sorted(result)


def classify(text, gold, tools, *, policy="exact"):
    if policy not in POLICIES:
        raise ValueError(f"unknown comparison policy: {policy}")
    validate_calls(gold, tools)
    try:
        calls = parse_calls(text, tools)
    except CompletionError:
        return "unparsable"
    if not calls:
        return "correct" if not gold else "no_call"
    if sorted(c["name"] for c in calls) != sorted(c["name"] for c in gold):
        return "wrong_function_or_count"
    try:
        validate_calls(calls, tools)
    except SchemaError:
        return "wrong_arguments"
    return "correct" if keys_of(calls, tools, policy=policy) == keys_of(gold, tools, policy=policy) else "wrong_arguments"


def render_call(call):
    lines = ["<tool_call>", f"<function={call['name']}>"]
    for name, value in call["arguments"].items():
        # JSON serialization preserves null/boolean/container types.
        text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, allow_nan=False)
        lines.extend([f"<parameter={name}>", html.escape(text, quote=False), "</parameter>"])
    lines.extend(["</function>", "</tool_call>"])
    return "\n".join(lines)


def render_calls(calls):
    return "\n".join(render_call(call) for call in calls)
