from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock, Event
import unittest

from pinexp.rl_bridge.port import SkillPort
from pinexp.rl_bridge.runtime import run
from tests.test_bridge_runtime import ToyPort, inputs


def bind(toy, opts, *, race=None):
    lock, stopped, aborts = Lock(), Event(), []

    def status():
        if lock.locked():
            if race == "stop":
                stopped.set()
            if race == "elapsed":
                toy.now += .5
            if race == "takeover":
                return dict(toy.guard(), assisted=True)
        return toy.guard()

    def enqueue(request):
        assert lock.locked()
        return toy.submit(request)

    opts["port"] = SkillPort(
        episode_id=toy.episode, release=opts["release"], stopped=stopped, dispatch_lock=lock,
        capture=toy.capture, status=status, abort=lambda: aborts.append(True),
        enqueue={a: enqueue for a in opts["release"]["accepted"]}, observe=toy.observe,
        clock=opts["clock"])
    return aborts


class PortTests(unittest.TestCase):
    def test_stop_or_expiry_during_lock(self):
        for why in ("stop", "elapsed", "takeover"):
            with self.subTest(why=why), TemporaryDirectory() as d:
                toy = ToyPort("case")
                opts = inputs(toy)
                aborts = bind(toy, opts, race=why)
                with self.assertRaises(ValueError):
                    run(Path(d)/"run", **opts)
                self.assertEqual(toy.commands, [])
                self.assertEqual(aborts, [True])

    def test_ambiguous_submit_latches_stop_and_never_retries(self):
        with TemporaryDirectory() as d:
            toy = ToyPort("case")
            toy.fail = "timeout"
            opts = inputs(toy)
            aborts = bind(toy, opts)
            with self.assertRaises(TimeoutError):
                run(Path(d)/"run", **opts)
            with self.assertRaisesRegex(ValueError, "latched"):
                opts["port"].submit(toy.commands[0])
            self.assertEqual(len(toy.commands), 1)
            self.assertEqual(aborts, [True])

    def test_each_accepted_skill_and_one_shot(self):
        with TemporaryDirectory() as d:
            for i in range(3):
                toy = ToyPort(str(i))
                opts = inputs(toy, draw=i)
                aborts = bind(toy, opts)
                result = run(Path(d)/str(i), **opts)
                self.assertEqual(result["execution"]["actual"], toy.allowed[i])
                self.assertEqual(aborts, [])
                with self.assertRaisesRegex(ValueError, "consumed"):
                    opts["port"].capture()
