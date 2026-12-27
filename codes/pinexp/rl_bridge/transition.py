"""One-shot collection after a coordinated approach, before session cleanup.

No skill calls. The last confirmed low-level request is deliberately separate
from visual evidence of target contact, controller transfer and RL execution.
"""
from __future__ import annotations

import json
from pathlib import Path
from .capture import freeze, CAMERAS
from .boundary import Boundary
from ..design import require, keys

PROFILE = 'rm75-post-close-collection-v1'


class Transition:
    def __init__(self, episode_id, config, *, synthetic):
        keys(config, ('profile','min_open_counts','min_close_counts','max_gap_s','source_ref'))
        require(config['profile'] == PROFILE and isinstance(config['source_ref'], str)
                and config['source_ref'].strip(), 'missing collection protocol')
        self.config = dict(config)
        self.boundary = Boundary(episode_id=episode_id, synthetic=synthetic,
                                 **{k:config[k] for k in ('min_open_counts','min_close_counts','max_gap_s')})
        self.record = dict(schema=PROFILE, **self.boundary.origin, protocol=self.config,
                           decision=None, dispatched=[], eligible_for_rl=False,
                           at_target=None, constrained=None, held=None, stage='approach')
        self.consumed = False

    def capture(self, controller, cameras, session, *, result, index, limits, attendant, clock):
        """Called once on the original submitting thread with the queue already retired."""
        boundary = self.boundary
        cut = boundary.cut
        require(cut is not None and not self.consumed, 'missing or reused cutoff')
        self.consumed = True
        self.record.update(block_index=index, stage='cut', cut=dict(cut))
        require(controller.boundary is boundary and boundary.finished
                and result.get('approach_cut') == cut and result['executed_steps'] == cut['retained']
                and cut['retained'] + cut['discarded'] == 50, 'cutoff identity mismatch')
        require(result.get('idle_report'), 'missing verified endpoint')
        attendant.check()
        controller.check_health()
        frames = cameras.read_frames(timeout_s=0)
        with controller._condition:
            controller.check_health()
            playback = controller._playback
            require(playback and playback.completed and playback.idle_report
                    and playback.endpoint_sample is None and controller._observation is None
                    and controller._verified_idle and controller.between_chunks_ready
                    and not controller._arm_stop_attempted and not controller._gripper_inflight
                    and controller._pending_gripper is None and not controller._submit_lock.locked()
                    and not controller._dispatch_lock.locked(), 'approach not retired or owner busy')
            controller._read_state()
            history = controller.robot.state_buffer.history()
            cutoff = clock()
        require(history and history[-1].received_at_s <= cutoff, 'no current feedback')
        self.record.update(stage='idle', idle_report=result['idle_report'], cutoff_s=cutoff,
                           feedback_seq=history[-1].sequence,
                           joint_returns=controller._command_trace.count)
        last = boundary.results[-1] if boundary.results else None
        # Retain actual last block feedback, including pre-closure values, without
        # reconstructing a command for a merged or interrupted waypoint.
        start = playback.started_at_s
        samples = [s for s in history if start <= s.received_at_s <= cutoff]
        require(samples and cutoff - samples[-1].received_at_s <= boundary.config['max_gap_s'],
                'missing recent feedback')
        views = {k:[frames[k]] for k in ('observation.images.'+v+'_camera' for v in CAMERAS)}
        for frame, in views.values():
            require(0 <= cutoff - frame.captured_at_s <= limits['max_frame_age_s'], 'stale camera')
            if cut['confirmed_request']:
                require(last and frame.captured_at_s >= last['settled_s'], 'view predates settling')
        attendant.check()
        controller.check_health()
        arrays, signals = freeze(Path(session.path)/'transition_input.npz', views, samples,
                                 **boundary.origin, cutoff_s=cutoff,
                                 max_gap_s=boundary.config['max_gap_s'],
                                 max_image_skew_s=limits['max_image_skew_s'],
                                 max_state_image_skew_s=limits['max_state_image_skew_s'])
        self.record.update(stage='captured', signals=signals, captured_s=clock())
        attendant.check()
        controller.check_health()
        session.emit(dict(event='transition_captured', index=index, cutoff_s=cutoff,
                          sequence=history[-1].sequence, confirmed_request=cut['confirmed_request'],
                          input_file='transition_input.npz', high_level_calls=0))
        return arrays, signals

    def finalize(self, path, *, failure, errors, stopped):
        """After controller stop and export, retain even a partial or faulted approach."""
        from client.session_log import json_default
        b = self.boundary
        data = dict(self.record, cut=b.cut, endpoint_complete=b.finished,
                    first_sequence=getattr(b,'first_seq',None), completed_gripper=b.results,
                    failure=failure, cleanup_errors=list(errors), workers_stopped=stopped,
                    feedback='feedback.npz', joint_commands='joint_commands.npz',
                    sdk_calls='control_timing.json', events='events.jsonl')
        with (Path(path)/'transition.json').open('x',encoding='utf-8') as f:
            json.dump(data,f,ensure_ascii=False,allow_nan=False,indent=2,default=json_default)
            f.write('\n')
