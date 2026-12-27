"""Synthetic plumbing check. Outcomes deliberately generated independently of arm."""
from pathlib import Path

from . import ledger, policy, trials
from .design import CONDITIONS, VERSION
from .report import summarize


def template(pilot, synthetic=False):
    label = "tutorial" if synthetic else "TODO"
    return dict(schema=VERSION, synthetic=synthetic, study_id=label+("-pilot" if pilot else "-test"),
                experiments=["E1", "E2"] if pilot else ["E3", "E4", "E5", "E6", "E7"],
                validated_skills=["pi05","advance","regrasp","check","wait"] if synthetic else [],
                min_quality=.7, success_probability=.95,
                seed=1215, targets=["左上", "左下", "右上", "右下"], sites=["S1"],
                contact_target="左上", contact_site="S1", fixed_arm="A", include_align=False,
                batches=[label+("-pilot-b1" if pilot else "-test-b1")],
                replication_batches=[] if pilot else [label+"-replicate-b1"],
                repeats=2 if pilot else 1, deadline_s=20, hold_s=1,
                short_s=4, long_s=10, retry_limit=2, max_age_s=0.2, gain_threshold=0,
                test_conditions=list(CONDITIONS),
                versions={k: label+"-"+k for k in ("controller", "skills", "perception",
                                                   "check", "witness")},
                review_plan=label+"-analysis-version",
                development_batches=["tutorial"] if synthetic else [],
                development_episodes=["tutorial"] if synthetic else [])


def request(block, episode, index):
    data = {k: block[k] for k in ("experiment", "target", "site", "batch", "family", "condition")}
    data["episode_id"] = episode
    if block["state"]:
        data.update(state=block["state"], setup_ref="fixture:"+episode)
    elif block["family"] != "full":
        sure = block["stratum"] == "negative" or (not block["stratum"] and index % 3 == 0)
        data.update(belief=[0.05, 0.95, 0, 0] if sure else [0.5, 0.5, 0, 0], age_s=0.05)
    return data


def operator(i, action, branch):
    return dict(duration=3.5, trace_complete=True, assisted=i%13 == 0, stopped=False,
                observed_action=action, branch=branch, checked=action == "check", retries=0,
                trace_ref=f"synthetic-{i}", first_failure="none" if i%4 else "grasp")


def observation(i, target):
    verdict = "unknown" if i%7 == 0 else ("failed" if i%4 == 0 else "held")
    return dict(reviewer="synthetic", witness_ref=f"example-{i}", verdict=verdict,
                actual_target=target if verdict == "held" else None,
                wrong_target=False, dropped=False, note="synthetic only",
                detached_held_since_s=2.0 if verdict == "held" else None,
                held_until_s=3.0 if verdict == "held" else None)


def demo(root):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=False)
    result = {"synthetic": True, "robot_commands_sent": 0}
    for phase in ("pilot", "test"):
        path = root/phase
        ledger.register(path, template(phase == "pilot", synthetic=True), policy.example_model())
        with ledger.study(path, write=True) as book:
            i = 0
            for block in list(book.progress()):
                for _ in range(block["planned"]):
                    i += 1
                    req = request(block, phase+str(i), i)
                    assignment = trials.start(book, req)
                    tid = assignment["trial_id"]
                    choice = assignment.get("decision")
                    if block["family"] == "full" and assignment["arm"] in ("v2", "threshold"):
                        choice = trials.contact(book, tid, dict(at_s=1, belief=[.5,.5,0,0], age_s=.05))
                    action = choice["action"] if choice else assignment.get("assigned_action", "other")
                    branch = "none"
                    if action in trials.PROBES:
                        probe = dict(elapsed_s=1.0, stopped=False)
                        if choice["arm"] != "B":
                            probe["evidence"] = 4 if action == "wait" else i%2
                        branch = trials.feedback(book, tid, probe)["branch"]
                    trials.finish(book, tid, operator(i, action, branch))
                    trials.witness(book, assignment["blind_id"], observation(i, block["target"]))
        with ledger.study(path) as book:
            report = summarize(book, out=root/(phase+"-output"))
            result[phase] = {k: report[k] for k in ("started", "planned", "deviations", "incomplete")}
    return result
