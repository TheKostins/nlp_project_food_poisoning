"""Offline regression tests. No project data, model server or model downloads."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import pipeline
import rerank
import retrieval


def cli(*args):
    with patch.object(sys, "argv", ["pipeline.py", *args]):
        pipeline.main()


def job(i):
    return {"id": i, "product": ["a", "b"], "hazard": ["x"]}


class Tests(unittest.TestCase):
    def test_truncated_chat_retries_without_content(self):
        cfg = dict(model="mock", api="chat", extra={})
        batch = [job(1), job(2)]
        replies = [{"choices": [{"message": {"role": "assistant"}, "finish_reason": "length"}]}]
        for i in (1, 2):
            text = json.dumps([{"id": i, "product": 0, "hazard": 0}])
            replies.append({"choices": [{"message": {"content": text}}]})
        with tempfile.TemporaryDirectory() as tmp, patch.object(rerank, "send", side_effect=replies) as send:
            run = Path(tmp)
            (run / "answers").mkdir()
            (run / "requests").mkdir()
            rerank.process(run, cfg, batch, 10)
            self.assertEqual(send.call_count, 3)
            self.assertEqual(set(rerank.load_predictions(run, batch)), {1, 2})

    def test_bm25(self):
        scores = retrieval.bm25_scores(["pear pear", "apple"], ["pear pear", "pear", "unknown"])
        expected = math.log(2) * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 2 / 1.5))
        self.assertAlmostEqual(scores[0, 0], expected)
        self.assertEqual(scores[0].tolist(), scores[1].tolist())
        self.assertEqual(scores[2].tolist(), [0, 0])

    def test_nearest_examples(self):
        train = pd.DataFrame(dict(title=["fruit", "fruit", "fruit", "pie"],
                                  text=["milk", "milk", "pear", "pear"],
                                  product=["a", "a", "b", "c"], hazard=["x", "x", "y", "z"]))
        jobs = [dict(job(0), title="fruit", excerpt="pear")]
        self.assertEqual(retrieval.add_examples(jobs, train, 3, 1400)[0][0], 2)
        self.assertEqual(jobs[0]["examples"][0], {"title": "fruit", "product": "b", "hazard": "y"})
        self.assertEqual(len(jobs[0]["examples"]), 3)
        with self.assertRaises(ValueError):
            retrieval.add_examples(jobs, train, 4, 1400)

    def test_strict_ids(self):
        items = [{"id": i, "product": p, "hazard": 0}
                 for i, p in [(0, 1), (0, 0), (1, -1), (2, True), (3, 0), (4, 2)]]
        good = rerank.parse("```json\n" + json.dumps(items) + "\n```", [job(i) for i in range(5)])
        self.assertEqual(list(good), [3])

    def test_pack(self):
        cfg = dict(model="mock", api="completions", template="start{prompt}", extra={},
                   batch_size=2, context=65536)
        batches = list(rerank.pack(cfg, [job(i) for i in range(5)]))
        self.assertEqual([len(batch) for batch in batches], [2, 2, 1])
        self.assertTrue(rerank.payload(cfg, batches[0])["prompt"].startswith("startClassify"))
        with self.assertRaises(ValueError):
            list(rerank.pack(dict(cfg, context=500), [job(0)]))

    def test_swift_low(self):
        cfg = dict(model="mock", api="chat", context=65536, batch_size=12,
                   extra={"reasoning_effort": "low"}, max_tokens=4096)
        body = rerank.payload(cfg, [job(4)])
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertEqual(body["max_tokens"], 4096)
        with self.assertRaises(ValueError):
            list(rerank.pack(dict(cfg, context=4096), [job(4)]))

    def test_conditional_metric(self):
        truth = pd.DataFrame(dict(hazard=["x", "y"], product=["a", "b"]))
        predicted = pd.DataFrame(dict(hazard=["x", "x"], product=["a", "a"]))
        result = pipeline.score(truth, predicted)
        self.assertEqual(result["product_f1_conditional"], 1)
        self.assertAlmostEqual(result["st2"], 2 / 3)
        self.assertAlmostEqual(result["product_f1_all"], 1 / 3)

    def test_offline_flow(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cols = ["title", "text", "product", "hazard"]
            train = [["apple", "glass", "apple", "glass"], ["pear", "milk", "pear", "milk"]] * 2
            val = [train[0], ["apple recall", "broken glass", "apple", "glass"],
                   ["pear recall", "contains milk", "unseen", "milk"]]
            for split, data in [("train", train), ("valid", val)]:
                pd.DataFrame(data, columns=cols).to_csv(root / f"incidents_{split}.csv")
            with (patch.object(pipeline, "ROOT", root), patch.object(pipeline, "DATA", root),
                  patch.object(retrieval, "DATA", root), patch.object(rerank, "send") as send):
                cli("prepare")
                cli("plan", "--run", "tiny")
                run = root / "runs" / "tiny"
                jobs = rerank.load_jobs(run)
                self.assertEqual([x["id"] for x in jobs], [1, 2])
                self.assertNotIn("unseen", (run / "jobs.jsonl").read_text())
                self.assertEqual(jobs[0]["product"][0], "apple")
                args = ["infer", "--run", "tiny", "--base-url", "http://localhost:8000/v1",
                        "--model", "mock", "--parallel", "4"]
                cli(*args, "--dry-run")
                send.assert_not_called()
                self.assertFalse((run / "inference.json").exists())
                with self.assertRaises(ValueError):
                    cli("evaluate", "--run", "tiny")
                # Simulate one missing answer and verify only that row is retried.
                send.side_effect = [
                    {"choices": [{"message": {"content": json.dumps(
                        [{"id": i, "product": 0, "hazard": 0}])}}]} for i in [1, 2]]
                cli(*args)
                self.assertEqual(send.call_count, 2)
                second = send.call_args.args[1]["messages"][0]["content"].splitlines()[-1]
                self.assertEqual([row["id"] for row in json.loads(second)], [2])
                cli(*args)
                self.assertEqual(send.call_count, 2)
                with self.assertRaises(ValueError):
                    cli(*args, "--model", "other")
                cli("evaluate", "--run", "tiny")
                metrics = json.loads((run / "metrics.json").read_text())
                self.assertEqual(metrics["retrieval"]["product"]["known"], 1)
                self.assertEqual(metrics["n"], 2)
                cli("plan", "--run", "few", "--bm25-shots", "2")
                few = rerank.load_jobs(root / "runs" / "few")
                self.assertNotIn("unseen", json.dumps(few))
                for original, augmented in zip(jobs, few, strict=True):
                    self.assertEqual(len(augmented.pop("examples")), 2)
                    self.assertEqual(augmented, original)
                send.side_effect = None
                send.return_value = {"choices": [{"message": {"content": json.dumps(
                    [{"id": i, "product": 0, "hazard": 0} for i in [1, 2]])}}]}
                cli("infer", "--run", "few", *args[3:])
                prompt = send.call_args.args[1]["messages"][0]["content"]
                self.assertTrue(prompt.startswith(rerank.EXAMPLE_INSTRUCTION + rerank.INSTRUCTION))
                self.assertIn('"examples"', prompt)
