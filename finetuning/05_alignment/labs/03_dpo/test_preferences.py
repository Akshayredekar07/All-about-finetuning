"""Fast offline tests for the data/scoring contract and artifact cleanup."""

import json
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest

from common import split_of
from preference_data import PairReview, build_pair, decode_generation, load_training_pairs, pairs_for, validate_pair_record
from rebuild_pairs import rebuild
from tool_calls import (
    CompletionError, SCORING_VERSION, SchemaError, classify, parse_calls,
    render_calls, to_json_schema, validate_calls, value_matches,
)

EOS = "<|im_end|>"


def tool(parameters=None, name="lookup"):
    return to_json_schema({"name": name, "description": "Test lookup", "parameters": parameters or {
        "id": {"type": "str"}, "locale": {"type": "str, optional", "default": "en-US"}}})


def call(arguments, name="lookup"):
    return {"name": name, "arguments": arguments}


class SchemaTests(unittest.TestCase):
    def test_tuple_and_nested_union_round_trip(self):
        tools = [tool({"point": {"type": "Tuple[float, float]"},
                       "values": {"type": "List[Union[int, float]]"}})]
        gold = [call({"point": [3, 4.5], "values": [1, 2.5]})]
        text = render_calls(gold) + EOS
        self.assertEqual(classify(text, gold, tools), "correct")
        self.assertEqual(parse_calls(text, tools), gold)
        self.assertEqual(classify(render_calls([call({"point": [3], "values": []})]), gold, tools), "wrong_arguments")

    def test_nullable_does_not_imply_optional_presence(self):
        tools = [tool({"id": {"type": "Optional[int]", "required": True}})]
        gold = [call({"id": None})]
        self.assertIn("null", render_calls(gold))
        self.assertNotIn("None", render_calls(gold))
        self.assertEqual(classify(render_calls(gold), gold, tools), "correct")
        self.assertEqual(classify(render_calls([call({})]), gold, tools, policy="defaults"), "wrong_arguments")

    def test_default_none_is_nullable(self):
        tools = [tool({"id": {"type": "str, optional", "default": None}})]
        self.assertEqual(classify(render_calls([call({"id": None})]), [call({"id": None})], tools), "correct")

    def test_typed_metadata_default(self):
        schema = tool({"n": {"type": "int, optional", "default": "10"}})
        self.assertEqual(schema["function"]["parameters"]["properties"]["n"]["default"], 10)
        self.assertEqual(schema["function"]["parameters"]["required"], [])

    def test_invalid_default_and_unknown_type_fail_closed(self):
        for spec in ({"type": "int", "default": ""}, {"type": "Callable[[float], float]"},
                     {"type": "str", "enum": ["a"], "default": "b"},
                     {"type": "Optional[str]", "enum": ["a"], "default": "b"}):
            with self.subTest(spec=spec), self.assertRaises(SchemaError):
                tool({"id": spec})

    def test_boolean_is_not_a_number_and_nonfinite_is_invalid(self):
        self.assertFalse(value_matches(True, {"type": "integer"}))
        self.assertFalse(value_matches(float("inf"), {"type": "number"}))
        self.assertTrue(value_matches(1.0, {"type": "integer"}))
        self.assertFalse(value_matches([float("nan")], {"type": "array"}))

    def test_dict_and_set_validation(self):
        tools = [tool({"mapping": {"type": "Dict[str, List[int]]"}, "items": {"type": "set"}})]
        validate_calls([call({"mapping": {"a": [1, 2]}, "items": [1, 2]})], tools)
        with self.assertRaises(SchemaError):
            validate_calls([call({"mapping": {"a": ["bad"]}, "items": [1, 1]})], tools)


class CompletionTests(unittest.TestCase):
    def setUp(self):
        self.tools, self.gold = [tool()], [call({"id": "AbC"})]
        self.good = render_calls(self.gold)

    def test_case_and_identifier_whitespace_are_significant(self):
        for value in ("abc", " AbC "):
            self.assertEqual(classify(render_calls([call({"id": value})]), self.gold, self.tools), "wrong_arguments")

    def test_escaped_argument_markup_round_trip(self):
        gold = [call({"id": "<tool_call> & special\nassistant\n"})]
        self.assertEqual(parse_calls(render_calls(gold), self.tools), gold)

    def test_incomplete_suffix_and_duplicate_parameter_are_rejected(self):
        duplicate = self.good.replace("</function>", "<parameter=id>AbC</parameter></function>")
        for text in (self.good + "<tool_call>", self.good[:-8], duplicate):
            self.assertEqual(classify(text, self.gold, self.tools), "unparsable")

    def test_preamble_allowed_but_suffix_and_role_turns_rejected(self):
        self.assertEqual(classify("I will look that up.\n" + self.good, self.gold, self.tools), "correct")
        for text in (self.good + " invented result", self.good + "\nuser\n" + self.good,
                     self.good + EOS + "<|im_start|>user\nnext", "<think>reasoning</think>" + self.good):
            self.assertEqual(classify(text, self.gold, self.tools), "unparsable")

    def test_defaults_policy_is_explicit(self):
        extra = render_calls([call({"id": "AbC", "locale": "en-US"})])
        self.assertEqual(classify(extra, self.gold, self.tools), "wrong_arguments")
        self.assertEqual(classify(extra, self.gold, self.tools, policy="defaults"), "correct")
        nondefault_gold = [call({"id": "AbC", "locale": "es"})]
        self.assertEqual(classify(self.good, nondefault_gold, self.tools, policy="defaults"), "wrong_arguments")

    def test_required_default_cannot_be_omitted(self):
        tools = [tool({"id": {"type": "str", "default": "AbC", "required": True}})]
        self.assertEqual(classify(render_calls([call({})]), self.gold, tools, policy="defaults"), "wrong_arguments")

    def test_call_multiplicity_matters(self):
        self.assertEqual(classify(self.good, self.gold * 2, self.tools), "wrong_function_or_count")

    def test_invalid_reference_is_not_a_training_label(self):
        with self.assertRaises(SchemaError):
            classify(self.good, [call({})], self.tools)
        with self.assertRaises(ValueError):
            classify(self.good, self.gold, self.tools, policy="unknown")


class PairTests(unittest.TestCase):
    def setUp(self):
        self.row = {"id": 1, "query": "Look up AbC", "tools": [tool()], "gold": [call({"id": "AbC"})]}
        self.bad = render_calls([call({"id": "wrong"})])

    def test_chosen_is_canonical_and_verified(self):
        pair = build_pair(self.row, "prompt", self.bad + EOS, EOS, legacy=True)
        self.assertEqual(pair["chosen"], render_calls(self.row["gold"]) + EOS)
        self.assertEqual(pair["scoring_version"], SCORING_VERSION)
        self.assertFalse(pair["provenance"]["termination_verified"])
        validate_pair_record(pair)

    def test_training_guard_rejects_stale_and_corrupt_pairs(self):
        with self.assertRaisesRegex(ValueError, "unversioned/stale"):
            validate_pair_record({"chosen": "legacy"})
        pair = build_pair(self.row, "prompt", self.bad, EOS, legacy=True)
        pair["chosen"] = self.bad + EOS
        with self.assertRaisesRegex(ValueError, "chosen answer"):
            validate_pair_record(pair)

    def test_equivalent_default_negative_is_quarantined(self):
        extra = render_calls([call({"id": "AbC", "locale": "en-US"})])
        with self.assertRaisesRegex(PairReview, "default_equivalent"):
            build_pair(self.row, "prompt", extra, EOS, legacy=True)

    def test_contaminated_and_unknown_legacy_boundaries_quarantined(self):
        for text in (self.bad + "\nuser\nnext", "I cannot help.", "preamble\n" + self.bad,
                     self.bad + "<tool_call>"):
            with self.assertRaises(PairReview):
                build_pair(self.row, "prompt", text, EOS, legacy=True)

    def test_raw_termination_required_and_duplicates_removed(self):
        samples = [{"text": self.bad, "finished": False},
                   {"text": self.bad, "finished": True},
                   {"text": self.bad, "finished": True, "stop_token_id": 2},
                   {"text": self.bad, "finished": True, "stop_token_id": 2}]
        pairs, review = pairs_for(self.row, "prompt", samples, EOS, 2)
        self.assertEqual(len(pairs), 1)
        self.assertEqual(len(review), 2)
        self.assertTrue(pairs[0]["provenance"]["termination_verified"])

    def test_raw_decode_cuts_at_first_eos_without_erasing_control_tokens(self):
        class Decoder:
            def decode(self, ids, skip_special_tokens):
                self.assert_flag = skip_special_tokens
                return "".join({1: "answer", 2: EOS, 3: "<|im_start|>user"}[i] for i in ids)
        decoder = Decoder()
        sample = decode_generation(decoder, [1, 2, 3, 2], [2])
        self.assertEqual(sample["text"], "answer")
        self.assertEqual(sample["generated_token_ids"], [1, 2])
        self.assertEqual(sample["raw_completion"], "answer" + EOS)
        self.assertFalse(decoder.assert_flag)
        self.assertFalse(decode_generation(decoder, [1], [2])["finished"])


class FakeTokenizer:
    eos_token = EOS

    def apply_chat_template(self, messages, **kwargs):
        return json.dumps({"messages": messages, "tools": kwargs["tools"]}, sort_keys=True)

    def __call__(self, text, **kwargs):
        return SimpleNamespace(input_ids=list(range(len(text))))


class RebuildTests(unittest.TestCase):
    def test_offline_cleanup_manifest_and_input_preservation(self):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            rows, inputs = [], {}
            for identity, split in enumerate(("train", "validation")):
                for n in range(1000):
                    name = f"lookup_{n}"
                    raw = {"id": identity, "query": "look up AbC",
                           "tools": json.dumps([{"name": name, "description": "test", "parameters": {"id": {"type": "str"}}}]),
                           "answers": json.dumps([call({"id": "AbC"}, name)])}
                    if split_of(raw) == split:
                        break
                rows.append(raw)
                pair = {"id": identity, "chosen": "OLD BROKEN CHOSEN", "prompt": "OLD PROMPT",
                        "rejected": render_calls([call({"id": "wrong"}, name)]) + EOS, "type": "wrong_arguments"}
                path = folder / f"pairs_{split}.jsonl"
                path.write_text(json.dumps(pair) + "\n" + json.dumps(pair) + "\n", encoding="utf-8")
                inputs[path] = path.read_bytes()
            source = folder / "source.json"
            source.write_text(json.dumps(rows), encoding="utf-8")
            output = folder / "clean"
            manifest = rebuild(source, folder, output, FakeTokenizer(), max_length=10000)
            self.assertEqual(manifest["split_id_overlap"], 0)
            self.assertEqual(manifest["splits"]["train"]["accepted_pairs"], 1)
            self.assertEqual(manifest["splits"]["validation"]["quarantine_reasons"], {"duplicate_pair": 1})
            self.assertIn("pairs_train.jsonl", manifest["artifact_sha256"])
            cleaned = json.loads((output / "pairs_train.jsonl").read_text(encoding="utf-8"))
            self.assertNotIn("OLD", cleaned["chosen"] + cleaned["prompt"])
            loaded = load_training_pairs(output / "pairs_train.jsonl", output / "pairs_validation.jsonl")
            self.assertEqual(len(loaded["train"]), 1)
            for path, original in inputs.items():
                self.assertEqual(path.read_bytes(), original)
            with self.assertRaises(FileExistsError):
                rebuild(source, folder, output, FakeTokenizer(), max_length=10000)
            path = output / "pairs_train.jsonl"
            path.write_text(path.read_text(encoding="utf-8") + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "manifest hash"):
                load_training_pairs(path, output / "pairs_validation.jsonl")


class EvaluationContractTests(unittest.TestCase):
    def compare(self, old, new):
        from evaluate import compare
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary)
            paths = [folder / "old.jsonl", folder / "new.jsonl"]
            for path, rows in zip(paths, (old, new)):
                path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                compare(SimpleNamespace(old=paths[0], new=paths[1]))
            return out.getvalue()

    def test_prevents_old_and_new_scorer_comparison(self):
        old = [{"id": 1, "label": "correct"}]
        new = [{"id": 1, "label": "correct", "scoring_version": SCORING_VERSION}]
        with self.assertRaisesRegex(SystemExit, "different scoring versions"):
            self.compare(old, new)

    def test_rejects_duplicate_ids(self):
        row = {"id": 1, "label": "correct"}
        with self.assertRaisesRegex(SystemExit, "unique IDs"):
            self.compare([row, row], [row])

    def test_identical_answers_do_not_claim_zero_uncertainty(self):
        row = {"id": 1, "label": "correct", "scoring_version": SCORING_VERSION,
               "comparison_policy": "exact", "source_revision": "a" * 40}
        output = self.compare([row], [row])
        self.assertIn("does not establish equivalence", output)


if __name__ == "__main__":
    unittest.main()
