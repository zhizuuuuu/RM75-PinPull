"""Software-only transaction fixture. Uses neither device code nor real thresholds."""
from copy import deepcopy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pinexp.mbrl import replay, rounds
from pinexp.design import digest
from pinexp.rl_bridge import runtime, training
from tests.test_bridge_belief import synthetic_calibration
from tests.test_bridge_closure import synthetic_proof
from tests.test_mbrl_rounds import config, records


class ToyPort:
    synthetic = True
    version = "s1"

    def __init__(self, episode, score=.5, evidence=1):
        self.now = .35
        self.episode = episode
        self.evidence = evidence
        self.commands = []
        self.allowed = list(rounds.SKILLS)
        self.block = False
        self.fail = None
        self.opening = dict(
            cutoff_s=.34, proof=dict(synthetic_proof(), origin=dict(episode_id=episode, synthetic=True)), guard=self.guard() | dict(at_s=.33),
            signals={c: dict(first_s=0., last_s=.32, first_index=1, last_index=17,
                             ref=episode+"/"+c, valid=True) for c in replay.CHANNELS},
            observation=dict(episode_id=episode, synthetic=True, perception="p1",
                             constraint=dict(at_s=.32, confirmed=True, independent=True,
                                             ref=episode+"/socket"),
                             grip=dict(at_s=.33, score=score, ref=episode+"/grip"), four_state=None))

    def capture(self):
        return self.opening

    def guard(self):
        self.now += .005
        return dict(at_s=self.now, ready=True, pending=False, protected=self.block, assisted=False,
                    allowed=self.allowed[:], ref=self.episode+"/guard-"+str(self.now))

    def submit(self, request):
        self.commands.append(request)
        if self.fail == "timeout":
            raise TimeoutError("no receipt")
        at = self.now
        self.now += .01
        return dict(request_id=request["request_id"], accepted=self.fail != "rejected",
                    actual="regrasp" if self.fail == "mismatch" else request["action"],
                    dispatch_s=at, ack_s=self.now, dispatch_ref=request["request_id"]+"/ack")

    def observe(self, receipt):
        prefix = receipt["request_id"]
        check = receipt["actual"] == "check"
        start = self.now + .125 if self.now > 1 else .5
        self.now = start + (1 if check else 2)
        if self.fail == "check-stop":
            self.block = True
        if self.fail == "late":
            self.now += 10
        return dict(request_id=prefix, actual=receipt["actual"], start_s=start, end_s=self.now,
                    start_ref=prefix+"/start", end_ref=prefix+"/end", terminal=not check,
                    evidence=self.evidence if check else None,
                    protected=self.fail == "stop", assisted=self.fail == "takeover")


def inputs(port, *, snapshot=None, split="train", draw=0):
    cfg = config()
    cal = synthetic_calibration("p1")
    release = dict(versions=cfg["versions"], synthetic=True, calibrated_by=cal["version"],
                   accepted={a: "toy/"+a for a in rounds.SKILLS}, max_age_s=.2,
                   closure=port.opening["proof"]["config"])
    return dict(port=port, clock=lambda: port.now, draw=lambda n: draw, snapshot=snapshot,
                episode_id=port.episode, source_ref="toy/"+port.episode, split=split,
                batch="locked" if split == "eval" else "train-"+str(int(snapshot is not None)),
                config=cfg, release=release, calibration=cal, deadline_s=6.25)


def review(row, state):
    r = deepcopy(row)
    a = r["execution"]["actual"]
    r["review"].update(complete=True, assisted=False, independent=True,
                       witness_ref="toy/witness/"+row["episode_id"], before=state,
                       done=a != "check")
    if a == "check":
        r["review"].update(after=state, evidence=state)
    else:
        r["review"]["success"] = state == int(a == "advance")
    return r


def rehearsal(folder):
    """Synthetic source only. Independent episodes with deterministic test draws."""
    from tests.test_bridge_capture import capture
    from tests.test_bridge_port import bind

    def attempt(port, **kwargs):
        _, port.opening["signals"] = capture(port, folder)
        opts = inputs(port, **kwargs)
        bind(port, opts)
        return runtime.run(folder/(port.episode+".jsonl"), **opts)

    initial = []
    for state in (0, 1):
        for j, skill in enumerate(rounds.SKILLS):
            port = ToyPort(f"toy-{state}-{skill}", .8 if state else .2, state)
            r = attempt(port, draw=j)
            initial.append(review(r, state))
    parent = training.update(config(), initial)
    assert parent["accepted"] == 6, parent["audit"]
    extra = []
    for state in (0, 1):
        port = ToyPort(f"toy-update-{state}", .5, state)
        r = attempt(port, snapshot=parent["snapshot"])
        extra.append(review(r, state))
    child = training.update(config(), extra, previous=parent)
    assert child["accepted"] == 2, child["audit"]
    test = []
    for state in (0, 1):
        port = ToyPort(f"toy-eval-{state}", .5, state)
        test.append(attempt(port, snapshot=child["snapshot"], split="eval"))
    return initial, parent, extra, child, test


class TransactionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root/"trial.jsonl"
        self.port = ToyPort("trial")

    def test_fit_update_check_branches_eval_and_reused_batch(self):
        initial, parent, extra, child, test = rehearsal(self.root)
        self.assertEqual(child["snapshot"]["n"], 8)
        self.assertEqual(child["snapshot"]["parent"], parent["snapshot"]["version"])
        for i, r in enumerate(test):
            runtime.validate_trace(r)
            self.assertEqual(r["collector"], child["snapshot"]["version"])
            self.assertEqual([l["receipt"]["actual"] for l in r["trace"]["legs"]],
                             ["check", ("regrasp", "advance")[i]])
            self.assertIsNone(r["review"]["success"])
        self.assertEqual(training.update(config(), test, previous=child)["accepted"], 0)
        self.assertEqual(training.update(config(), extra, previous=child)["accepted"], 0)
        self.assertEqual(training.update(config(), initial + [dict(test[0], batch="train-0")])
                         ["accepted"], 0)

    def test_unreviewed_and_tampered_data_cannot_fit(self):
        r = runtime.run(self.path, **inputs(self.port))
        self.assertEqual(training.update(config(), [r])["accepted"], 0)
        x = review(r, 1)
        self.assertEqual(training.update(config(), [x])["accepted"], 1)
        x["trace"]["legs"][0]["result"]["end_s"] += .01
        self.assertEqual(training.update(config(), [x])["accepted"], 0)
        with self.assertRaises(FileExistsError):
            runtime.run(self.path, **inputs(self.port))
        self.assertEqual(len(self.port.commands), 1)

    def test_release_bound_to_policy_and_training_protocol(self):
        initial, parent, _, _, _ = rehearsal(self.root)
        port = ToyPort("revision")
        opts = inputs(port, snapshot=parent["snapshot"])
        opts["release"]["accepted"]["advance"] = "changed"
        with self.assertRaisesRegex(ValueError, "candidate differ"):
            runtime.run(self.path, **opts)
        self.assertEqual(port.commands, [])
        report = training.update(config(horizon_s=7), initial)
        self.assertEqual(report["accepted"], 0)
        self.assertTrue(all("experiment_config_changed" in a["reasons"] for a in report["audit"]))

    def test_candidate_never_inherits_sft_permissions(self):
        opts = inputs(self.port)
        opts["config"]["synthetic"] = self.port.synthetic = False
        with self.assertRaisesRegex(ValueError, "no accepted field release"):
            runtime.run(self.path, **opts)
        self.assertEqual(self.port.commands, [])

    def test_learned_direct_actions_when_check_unavailable(self):
        _, parent, _, _, _ = rehearsal(self.root)
        for score, expected in [(.2, "regrasp"), (.8, "advance")]:
            port = ToyPort(expected, score)
            port.allowed.remove("check")
            port.opening["guard"]["allowed"] = port.allowed[:]
            row = runtime.run(self.root/expected,
                              **inputs(port, snapshot=parent["snapshot"], split="eval"))
            self.assertEqual(row["advice"]["first"], expected)
            self.assertEqual([r["action"] for r in port.commands], [expected])
            self.assertEqual(row["execution"]["actual"], expected)
            self.assertEqual(row["execution"]["source"], "planner")

    def test_no_dispatch(self):
        for issue in ("future", "stale", "expired", "protected", "unknown", "not-ready",
                      "unaccepted", "no-feedback", "heldout", "source", "leak", "wrong-version",
                      "no-closure", "outside", "calibration-batch", "no-model"):
            with self.subTest(issue=issue):
                port = ToyPort(issue)
                opening = port.opening
                opts = inputs(port)
                if issue == "future":
                    opening["signals"]["left"]["last_s"] = .4
                if issue == "stale":
                    opening["signals"]["hand"]["last_s"] = .1
                if issue == "expired":
                    port.now = .71
                if issue == "protected":
                    port.block = True
                if issue == "unknown":
                    opening["observation"]["constraint"]["confirmed"] = None
                if issue == "not-ready":
                    opening["guard"]["pending"] = True
                if issue == "unaccepted":
                    del opts["release"]["accepted"]["advance"]
                if issue == "no-feedback":
                    opening["signals"]["wrench"]["valid"] = False
                if issue == "heldout":
                    opts["batch"] = "locked"
                if issue == "source":
                    port.synthetic = False
                if issue == "leak":
                    opening["observation"]["success"] = True
                if issue == "wrong-version":
                    port.version = "new"
                if issue == "no-closure":
                    opening["proof"]["gate"]["at_target"] = None
                if issue == "outside":
                    opening["observation"]["four_state"] = [.2,.7,.1,0.]
                if issue == "calibration-batch":
                    opts["config"]["held_out_batches"].append("toy-validation")
                if issue == "no-model":
                    opts["split"] = "eval"
                with self.assertRaises(ValueError):
                    runtime.run(self.root/issue, **opts)
                self.assertEqual(port.commands, [])
                self.assertEqual(json.loads((self.root/issue).read_text().splitlines()[-1])
                                 ["event"], "interrupted")

    def test_no_automatic_retry_and_receipt_does_not_prove_success(self):
        for issue in ("timeout", "mismatch", "rejected", "late", "stop", "takeover", "check-stop"):
            with self.subTest(issue=issue):
                port = ToyPort(issue)
                port.fail = issue
                model = rounds.fit_round(config(), records()) if issue == "check-stop" else None
                if model:
                    model.pop("version")
                    model["bridge_release"] = digest(inputs(port)["release"])
                    model["version"] = digest(model)
                with self.assertRaises((ValueError, TimeoutError)):
                    runtime.run(self.root/issue, **inputs(port, snapshot=model))
                self.assertEqual(len(port.commands), 1)
                r = json.loads((self.root/issue).read_text().splitlines()[-1])["payload"]
                self.assertIsNone(r["review"]["success"])
                self.assertEqual(training.update(config(), [r])["accepted"], 0)
                if issue == "timeout":
                    self.assertIsNone(r["execution"]["dispatched"])
                if issue == "mismatch":
                    self.assertEqual(r["execution"]["actual"], "regrasp")
