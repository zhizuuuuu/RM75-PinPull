"""One speculative prediction per completed last waypoint. No commands or SDK imports."""
from dataclasses import dataclass
import math
import numpy as np

from client.execution import ExecutionFault, validate_action_chunk
from client.observation import build_observation
from shared import clock
from shared.contract import IMAGE_KEYS


@dataclass(frozen=True)
class Candidate:
    source: object
    observation: dict
    timing: dict
    response: dict


def predict(source, returned, cameras, task, limits, client, attendant, emit, index):
    """Runs in the submitting thread. The controller independently finishes the endpoint."""
    from client.coordinated import check_plus
    attendant.check()
    check_plus(source, stationary=True)
    frames = cameras.read_frames(timeout_s=0.)
    try:
        obs, timing = build_observation(source, frames, task, **limits)
    except ValueError as exc:
        if not str(exc).startswith(tuple(name+'=' for name in
                                         ('frame_age_s','image_skew_s','state_image_skew_s'))):
            raise
        emit(dict(event='early_frames_skipped', index=index, reason=str(exc)))
        return None
    timing.update(source='last_waypoint', previous_return_s=returned,
                  frame_received_s={k:float(frames[k].captured_at_s) for k in IMAGE_KEYS})
    emit(dict(event='early_observation', index=index, sequence=source.sequence,
              returned_s=returned, monotonic_s=clock.monotonic(), speed=source.raw_state[19:26].tolist(),
              frame_received_s=timing['frame_received_s']))
    attendant.check()
    response = client.infer(obs)
    attendant.check()
    return Candidate(source, obs, timing, response)


def check_transition(source, state, actions, cfg, now, *, reserve=False):
    """Validate the actual observation against a subsequent idle measurement.

    A rejection does not allow a second attempt with this response. No input
    fields are edited. Check both here and at the first physical dispatch.
    """
    from client.coordinated import check_plus
    grip = check_plus(source, stationary=True)
    actual = check_plus(state, stationary=True)
    if source.arm_mode not in (0, 5) or state.arm_mode != 0 or actual != grip:
        raise ExecutionFault('Unexpected arm or tool state at the handoff')
    if (state.sequence <= source.sequence or not source.received_at_s < state.received_at_s <= now
            or not math.isfinite(now) or now-state.received_at_s > cfg.max_state_age_s):
        raise ExecutionFault('Invalid handoff feedback chronology')
    original = source.raw_state[:7].astype(float)
    measured = state.raw_state[:7].astype(float)
    prefix = validate_action_chunk(actions, measured, cfg)
    first = prefix[0,:7]
    room = 1/cfg.command_hz + cfg.max_command_lag_s if reserve else 0.
    if now-source.received_at_s+room >= cfg.max_observation_age_s:
        return 'observation_stale'
    if np.any(state.raw_state[19:26]):
        return 'current_moving'
    if np.max(np.abs(measured-original)) > cfg.max_first_step_delta_deg:
        return 'observation_drift'
    if np.max(np.abs(first-original)) > cfg.max_first_step_delta_deg:
        return 'observed_first_gap'
    if np.max(np.abs(first-measured)) > cfg.max_first_step_delta_deg:
        return 'current_first_gap'
    # A first target behind a joint which coasted by more than one control
    # tick must not pull it back by more than that tick. Reobserve instead.
    tick = min(cfg.max_joint_step_deg, cfg.max_joint_speed_deg_s/cfg.command_hz)
    coast = measured - original
    if np.any((np.abs(coast)>tick) & ((first-measured)*np.sign(coast) < -tick)):
        return 'reverse_after_coast'
    return None
