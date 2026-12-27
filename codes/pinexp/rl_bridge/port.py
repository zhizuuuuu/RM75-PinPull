"""One owner per episode. No driver, movement parameters or implicit skill.

The caller provides the executor's dispatch lock, stop latch and abort hook.
Both submit and the independent stop path must use the same controller. enqueue
must be bounded, check the latch and expiry at the actual write, and return the
actual acceptance receipt. Monitoring and stopping cannot depend on this thread.
"""
from __future__ import annotations

from copy import deepcopy
import time

from ..design import name, require
from ..mbrl.rounds import SKILLS
from .runtime import _guard


class SkillPort:
    def __init__(self, *, episode_id, release, capture, status, dispatch_lock, stopped,
                 abort, enqueue, observe, clock=time.perf_counter):
        self.episode = name(episode_id, "episode")
        self.release = deepcopy(release)
        self.synthetic = self.release["synthetic"]
        self.version = self.release["versions"]["skills"]
        self._capture, self._status, self._clock = capture, status, clock
        self._lock, self._stopped, self._abort = dispatch_lock, stopped, abort
        self._enqueue, self._observe = dict(enqueue), observe
        require(set(self._enqueue) == set(self.release["accepted"]) <= set(SKILLS)
                and all(callable(v) for v in self._enqueue.values()), "unmatched skill bindings")
        self._phase = "new"
        self._receipt = self.last_guard = None

    def check_latch(self):
        require(not self._stopped.is_set() and self._phase != "aborted", "latched stop")

    def capture(self):
        with self._lock:
            self.check_latch()
            require(self._phase == "new", "handoff already consumed")
            self._phase = "capturing"
        opening = self._capture()
        require(opening["proof"]["origin"]["episode_id"] == self.episode, "wrong owner")
        with self._lock:
            self.check_latch()
            self._phase = "initial"
        return opening

    def guard(self):
        self.check_latch()
        return self._status()

    def submit(self, request):
        with self._lock:
            self.check_latch()
            initial = self._phase == "initial"
            action = request["action"]
            require(initial or (self._phase == "checked" and action in SKILLS[:2]),
                    "no dispatch permitted in current phase")
            require(request["request_id"] == self.episode + ("/0" if initial else "/1")
                    and request["skill_version"] == self.version and action in self._enqueue,
                    "wrong request or skill")
            state = self.guard()
            self.last_guard = deepcopy(state)
            now = self._clock()
            _guard(state, now, self.release["max_age_s"], action)
            require(now <= request["expires_s"], "expired at dispatch lock")
            self._phase = "submitted"
            self.check_latch()
            receipt = self._enqueue[action](dict(request))
            self._receipt = deepcopy(receipt)
            return receipt

    def observe(self, receipt):
        self.check_latch()
        require(self._phase == "submitted" and self._receipt == receipt, "wrong pending receipt")
        result = self._observe(receipt)
        with self._lock:
            self._phase = ("checked" if receipt["actual"] == "check"
                           and result["terminal"] is False and result["protected"] is False
                           and result["assisted"] is False and not self._stopped.is_set()
                           else "finished")
        return result

    def finish(self):
        """Consume even a nonterminal initial collection check."""
        with self._lock:
            self.check_latch()
            require(self._phase in ("checked", "finished"), "unfinished command")
            self._phase = "closed"

    def abort(self):
        # No dispatch lock here. An SDK call may be stuck inside it.
        self._stopped.set()
        self._phase = "aborted"
        self._abort()
