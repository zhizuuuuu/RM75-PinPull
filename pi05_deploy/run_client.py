#!/usr/bin/env python3
"""Windows hardware client and cross-platform, hardware-free replay commands."""
from __future__ import annotations

import argparse
import importlib.metadata
from pathlib import Path
import platform
import sys
import numpy as np

from shared import clock

from client.observation import build_observation, preprocess_observation
from client.policy_client import PolicyClient
from client.session_log import SessionLog, write_json
from client.settings import full_horizon_execution, load_settings, log_root, pending_items, validate_hardware_config
from shared.contract import ROOT, TASK_PROMPTS, load_observation, save_observation


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, default=ROOT / 'configs/deployment.json')
    commands = p.add_subparsers(dest='command', required=True)
    commands.add_parser('check', help='Offline config/dependency check; never opens hardware or network')
    replay = commands.add_parser('replay', help='Send a recorded observation to AutoDL; no hardware')
    replay.add_argument('--observation', type=Path, required=True)
    replay.add_argument('--requests', type=int, required=True)
    replay.add_argument('--out', type=Path, help='Parent directory for the hardware-free replay session')
    for name in ('inspect', 'predict', 'run'):
        sub = commands.add_parser(name, help={'inspect':'Read real cameras and state without motion',
              'predict':'Observe and predict without motion', 'run':'Execute the configured action prefix in a closed loop'}[name])
        sub.add_argument('--task', choices=TASK_PROMPTS, required=True)
        sub.add_argument('--capture-dir', type=Path,
                         help='Opt in to full feedback capture under this experiment raw/ folder')
        sub.add_argument('--episode-id', help='Fresh trial ID for --capture-dir')
        if name == 'inspect':
            sub.add_argument('--inspect-seconds', type=float, default=0,
                             help='Additional stationary recording time, 0 to 60 seconds')
        if name != 'inspect':
            sub.add_argument('--chunks' if name == 'run' else '--requests', type=int, required=True)
    return p


def client_for(config):
    policy = config['policy']
    return PolicyClient(policy['uri'], timeout_s=policy['transport_timeout_s'],
                        checkpoint_step=policy['checkpoint_step'])


def save_prediction(session, index, observation, response, timing=None):
    stem = f'{index:05d}'
    save_observation(session.path / f'{stem}_observation.npz', observation)
    np.savez_compressed(session.path / f'{stem}_actions.npz', actions=response['actions'])
    summary = {key:value for key,value in response.items() if key != 'actions'}
    summary.update(observation_timing=timing, joint_target_min=response['actions'][:, :7].min(axis=0),
                   joint_target_max=response['actions'][:, :7].max(axis=0),
                   gripper_target_range=[response['actions'][:, 7].min(), response['actions'][:, 7].max()])
    write_json(session.path / f'{stem}_prediction.json', summary)
    print(f"预测 {index}: {response['actions'].shape}，往返 {response['client_timing']['roundtrip_ms']:.1f} ms")


def replay(config, args):
    if getattr(args, 'out', None) is not None:
        config = {**config, 'logging': {**config['logging'], 'root': str(args.out.resolve())}}
    observation = preprocess_observation(load_observation(args.observation))
    session = SessionLog(log_root(config), 'replay', config)
    client = client_for(config)
    try:
        write_json(session.path / 'server_metadata.json', client.connect())
        for index in range(args.requests):
            save_prediction(session, index, observation, client.infer(observation))
    finally:
        session.emit({'event':'network_close', 'report':client.close()})
        session.close()
        print(f'记录：{session.path}')


def cached_observation(controller, cameras, settings):
    """December 4 order. Latch the latest state after the ACK, then read each camera cache."""
    snapshot = controller.freeze_for_observation() if controller is not None else None
    frames = cameras.read_frames(timeout_s=settings['startup_timeout_s'])
    return snapshot, frames


def discard_candidate(session, index, reason):
    dest = session.path / 'discarded' / f'{index:05d}-early'
    dest.mkdir(parents=True, exist_ok=False)
    for suffix in ('observation.npz','actions.npz','prediction.json'):
        src = session.path / f'{index:05d}_{suffix}'
        src.rename(dest / src.name)
    session.emit(dict(event='early_discard', index=index, reason=reason,
                      path=dest.relative_to(session.path).as_posix()))
    print(f'第 {index+1} 块提前预测不适用，原地重新取样 ({reason})', flush=True)


def discard_late_prediction(controller, snapshot, response, session, index, retries):
    """Retire only an unsubmitted response, before any playback can start."""
    from client.coordinated import check_plus
    from client.execution import ExecutionFault, validate_action_chunk
    cfg = controller.config
    now = clock.monotonic()
    age = now - snapshot.received_at_s
    # Leave a control period and its configured scheduling allowance for
    # dispatch. The planner and first write still check the original deadline.
    reserve = 1 / cfg.command_hz + cfg.max_command_lag_s
    if age + reserve < cfg.max_observation_age_s:
        return False
    received = response['client_timing']['response_received_at_s']
    if not snapshot.received_at_s <= received <= now:
        raise ExecutionFault('Invalid response receive timestamp')
    controller.check_health()
    if not controller.between_chunks_ready or controller.gripper_inflight:
        raise ExecutionFault('Unexpected playback while awaiting a prediction')
    state = controller.robot.get_state(timeout_s=0, max_age_s=cfg.max_state_age_s)
    validate_action_chunk(response['actions'], state.raw_state[:7], cfg)
    if (state.arm_mode != 0 or snapshot.arm_mode != 0
            or np.any(state.raw_state[19:26]) or np.any(snapshot.raw_state[19:26])
            or state.sequence <= snapshot.sequence or state.received_at_s <= snapshot.received_at_s
            or check_plus(state, stationary=True) != check_plus(snapshot, stationary=True)
            or np.max(np.abs(state.raw_state[:7]-snapshot.raw_state[:7])) > cfg.max_first_step_delta_deg):
        raise ExecutionFault('Cannot refresh a delayed prediction without stationary feedback')
    # No submitted block, no command, no reuse. Keep every rejected input and
    # output distinct from the usual numbered files for actual playback.
    dest = session.path / 'discarded' / f'{index:05d}-{retries+1}'
    dest.mkdir(parents=True, exist_ok=False)
    for suffix in ('observation.npz', 'actions.npz', 'prediction.json'):
        src = session.path / f'{index:05d}_{suffix}'
        src.rename(dest / src.name)
    session.emit(dict(event='discarded_late_prediction', index=index, attempt=retries+1,
                      observation_sequence=int(snapshot.sequence), age_s=age, reserve_s=reserve,
                      limit_s=cfg.max_observation_age_s, monotonic_s=now,
                      path=dest.relative_to(session.path).as_posix()))
    if retries >= 2:
        raise ExecutionFault('Three late predictions for the same block, none submitted')
    return True


def hardware(config, args, *, before_playback=None, attendant=None):
    motion = args.command == 'run'
    linked = full = anchored = record_angles_only = fifty = probe = cached = False
    coordinated = feedback_full = early = False
    # A saved manual capture cannot be launched with the ordinary run CLI.
    if motion and 'manual_trial' in config:
        trial = config['manual_trial']
        probe = trial.get('mode') == 'attended_cached_probe'
        cached = probe or trial.get('mode') == 'attended_cached_full'
        feedback_full = trial.get('mode') == 'attended_sft_feedback'
        if 'endpoint_inference' in trial:
            if not feedback_full or trial['endpoint_inference'] is not True:
                raise ValueError('Endpoint inference requires the supervised full SFT profile')
            early = True
        coordinated = trial.get('mode') == 'attended_sync_probe' or feedback_full
        full = trial.get('mode') == 'attended_full' or cached or coordinated
        if feedback_full and (trial.get('contact_supervised') is not True
                              or trial.get('stop_on_force') is not True
                              or 'free_space_confirmed' in trial):
            raise ValueError('Full SFT requires supervised contact and stop on force status')
        if coordinated and (trial.get('angle_check') != 'after_stop_ack'
                or (not feedback_full and trial.get('free_space_confirmed') is not True)
                or config['robot'].get('gripper_setting_ack') is not True
                or config['robot'].get('record_plus_status') is not True
                or 'cached_motion_confirmed' in trial):
            raise ValueError('Coordinated free-space probe requires its own observation and RM+ profile')
        if not probe and 'preview_only_after_first' in trial:
            raise ValueError('A preview-only profile cannot be used for continuous playback')
        if cached and not probe and (trial.get('angle_check') != 'cached_after_ack' or
                                    trial.get('cached_motion_confirmed') is not True):
            raise ValueError('Continuous cached playback needs its own on-site confirmation')
        if probe and (trial.get('angle_check') != 'cached_after_ack' or
                      trial.get('preview_only_after_first') is not True or
                      args.chunks != 1 or trial.get('max_chunks') != 1):
            raise ValueError('Cached observation probe permits exactly one playback and one preview')
        if cached or trial.get('angle_check') == 'after_stop_ack':
            if (not full or 'observation_deadline' in trial
                    or 'window_spread_deg' in trial or 'interblock_window_s' in trial):
                raise ValueError('Unexpected observation setup for 50-point playback')
            if config['execution'] != full_horizon_execution():
                raise ValueError('50-point trial cannot override deployment settings')
            fifty = True
        elif 'angle_check' in trial:
            if not full or trial['angle_check'] not in ('rolling_and_snapshot', 'record_only'):
                raise ValueError('Unexpected observation check for this trial')
            anchored = True
            record_angles_only = trial['angle_check'] == 'record_only'
        if 'observation_deadline' in trial and not fifty:
            raise ValueError('Unexpected timing policy for this trial')
        if full:
            expected_chunks = 2 if coordinated and not feedback_full else (1 if probe else (40 if fifty else 100))
            if (trial.get('max_chunks') != expected_chunks or trial.get('wait_for_feedback') is not True or
                    trial.get('confirmation') != 'operator_click_on_site' or
                    (not fifty and trial.get('interblock_window_s') != 1.25) or attendant is None):
                raise ValueError('Full trial requires the on-site operator panel and registered block count')
            attendant.check()
        linked = full or (trial.get('max_chunks') == 2 and trial.get('wait_for_feedback') is True)
        single = trial.get('max_chunks') == 1 and 'wait_for_feedback' not in trial
        if (not callable(before_playback) or not (single or linked) or
                args.chunks != trial['max_chunks'] or
                args.episode_id != trial['episode_id'] or args.task != trial['task'] or
                args.capture_dir is None):
            raise ValueError('This trial requires its original manual launcher')
        if linked:
            from client.feedback_window import (INTERBLOCK_S, WINDOW_S, ATTENDED_SPREAD_DEG,
                                                MAX_SPREAD_DEG, frames_after_ack, wait_for_frames, verify_window)
            spread_deg = trial.get('window_spread_deg', MAX_SPREAD_DEG)
            if record_angles_only and spread_deg != ATTENDED_SPREAD_DEG:
                raise ValueError('Missing historical spread reference for angle logging')
            if spread_deg != MAX_SPREAD_DEG and (not anchored or spread_deg != ATTENDED_SPREAD_DEG):
                raise ValueError('Unexpected window spread for this trial')
            if 'interblock_window_s' in trial and trial['interblock_window_s'] != INTERBLOCK_S:
                raise ValueError('Unexpected settling interval for the repeat trial')
            execution = config['execution']
            expected_steps, expected_preview = (50, 50) if fifty else (20, 40)
            if (args.task != 'pull_out_lu' or config['policy']['checkpoint_step'] != 135000 or
                    execution['stop_between_chunks'] is not True or
                    (not fifty and execution['motion_thresholds_enabled'] is not True) or
                    execution['execute_steps'] != expected_steps or trial.get('playback_steps') != expected_steps or
                    trial.get('preview_steps') != expected_preview or config['logging']['video']['enabled'] is not True):
                raise ValueError('Attended trial settings have changed')
    if attendant is not None and not full:
        raise ValueError('Operator panel is only available for the attended full trial')
    if motion and not coordinated and config['robot'].get('gripper_setting_ack', False) is not False:
        raise ValueError('The gripper setting reply is only enabled in a synchronized probe')
    # Validate every unsettled motion parameter before opening anything.
    validate_hardware_config(config, motion=motion, inference=args.command != 'inspect')
    if platform.system() != 'Windows':
        raise RuntimeError('Hardware modes must run in Windows Python, as confirmed; WSL supports check/replay only')
    from client.robot_io import RM75Robot
    from client.gripper_process import GripperProcess
    from client.cameras import CameraRig
    from client.execution import ExecutionController
    from client.feedback_capture import capture_config, save_feedback, CommandTrace
    config = capture_config(config, args)
    if coordinated:
        config["robot"]["verify_arm_status"] = True
    if early:
        config['robot']['verify_plus_packets'] = True
    if probe:
        config['capture'].update(requested_observations=2, requested_playbacks=1)
    session = SessionLog(log_root(config), args.command, config)
    client = None
    robot = RM75Robot(config['robot'], motion_enabled=motion)
    gripper = None
    cameras = CameraRig(config['cameras'], recording_config=config['logging']['video'],
                        recording_dir=session.path / 'video', session_start_s=clock.monotonic())
    controller = None
    trace = CommandTrace() if motion and getattr(args, 'capture_dir', None) is not None else None
    shutdown_ok = True
    failure = None
    playback_attempted = False
    try:
        if args.command in ('predict', 'run'):
            client = client_for(config)
            write_json(session.path / 'server_metadata.json', client.connect())
        if full:
            attendant.check()
        robot.connect()
        initial = robot.get_state(timeout_s=config['observation']['startup_timeout_s'],
                                  max_age_s=config['observation']['inspect_max_state_age_s'])
        if coordinated:
            from client.coordinated import check_plus, verify_probe_tool
            tool = robot.read_gripper_identity()
            session.emit(dict(event='rm_plus_check', tool=tool,
                              feedback=vars(initial.plus_status)))
            verify_probe_tool(tool)
            check_plus(initial)
        cameras.open()
        if full:
            attendant.check()
        if args.command == 'inspect' and getattr(args, 'inspect_seconds', 0):
            import time
            print('静态录制中，等待相机与反馈采集。', flush=True)
            time.sleep(args.inspect_seconds)
        if motion:
            gripper = GripperProcess(config['robot'],
                                     timeout_s=config['execution']['thread_join_timeout_s'])
            gripper.connect()
            session.emit({'event': 'gripper_process_started', **gripper.status()})
            options = {'retire_stopped_observation': True} if linked else {}
            if full:
                options['long_trace'] = True
            if coordinated:
                options['synchronized_probe'] = True
            if feedback_full:
                options['merge_one_count'] = True
            if fifty and config['execution']['motion_thresholds_enabled']:
                options['fresh_until_first_command'] = True
            controller = ExecutionController(robot, gripper, config['execution'], session.emit,
                                             command_trace=trace, **options)
            if full:
                attendant.attach(controller.request_stop)
                attendant.check()
            controller.start()
        count = args.chunks if motion else (args.requests if args.command == 'predict' else 1)
        index = retries = 0
        candidate = None
        def preview(source, returned_s):
            nonlocal candidate
            from client.handoff import predict
            controller.check_health()
            candidate = predict(source, returned_s, cameras, args.task, limits, client,
                                attendant, session.emit, index+1)
        while index < count:
            if full:
                attendant.check()
                attendant.progress(index+1, '按旧顺序取状态和三路画面' if cached else '等待反馈和新画面，检查通过会自动继续')
            pending, candidate = candidate, None
            if pending is not None:
                snapshot = pending.source
            elif cached:
                snapshot, frames = cached_observation(controller, cameras, config['observation'])
            elif fifty:
                frames = frames_after_ack(controller, cameras, config['observation'], session.emit, index=index)
                snapshot = controller.freeze_for_observation()
            elif linked:
                print(f'第 {index + 1} 块准备中，等待连续反馈和三路新画面。请继续看现场。', flush=True)
                frames, window = wait_for_frames(
                    controller, robot.state_buffer, cameras, config['observation'], session.emit,
                    index=index, interblock_window_s=trial.get('interblock_window_s', WINDOW_S),
                    window_spread_deg=spread_deg, record_angles_only=record_angles_only)
                snapshot = controller.freeze_for_observation()
                verify_window(controller, robot.state_buffer, window, snapshot,
                              emit=session.emit, phase='frozen', anchored=anchored,
                              window_spread_deg=spread_deg, record_angles_only=record_angles_only)
            else:
                snapshot, frames = cached_observation(controller, cameras, config['observation'])
            if snapshot is None:
                snapshot = robot.get_state(timeout_s=0, max_age_s=config['observation']['inspect_max_state_age_s'])
            limits = {name:config['observation'][name] for name in
                      ('max_frame_age_s', 'max_image_skew_s', 'max_state_image_skew_s')} if motion else {}
            if pending is not None:
                observation, timing = pending.observation, pending.timing
            else:
                observation, timing = build_observation(snapshot, frames, args.task, **limits)
            if args.command == 'inspect':
                save_observation(session.path / 'observation.npz', observation)
                write_json(session.path / 'inspection.json', {'timing':timing, 'state':snapshot.raw_state,
                           'feedback':robot.state_buffer.stats()})
                print('观测已保存；没有下发动作。')
                break
            if full:
                attendant.check()
                attendant.progress(index+1, '正在预测，检查通过会自动运动')
            response = pending.response if pending is not None else client.infer(observation)
            save_prediction(session, index, observation, response, timing)
            if motion:
                controller.check_health()
                if pending is not None:
                    attendant.check()
                    reason = controller.bind_candidate(pending)
                    if reason:
                        discard_candidate(session,index,reason)
                        continue
                    session.emit(dict(event='early_accepted', index=index, source_sequence=snapshot.sequence))
                if before_playback is not None:
                    before_playback(response['actions'], snapshot, session.emit)
                if feedback_full and pending is None and discard_late_prediction(
                        controller, snapshot, response, session, index, retries):
                    attendant.check()
                    retries += 1
                    attendant.progress(index+1, '预测延迟，未下发。重新拍摄后会自动继续')
                    print(f'第 {index+1} 块预测延迟，未下发，重新采集 {retries}/2', flush=True)
                    continue
                if linked:
                    if not fifty:
                        verify_window(controller, robot.state_buffer, window, snapshot,
                                      emit=session.emit, phase='before_playback', anchored=anchored,
                                      window_spread_deg=spread_deg, record_angles_only=record_angles_only)
                    if full:
                        attendant.check()
                        attendant.progress(index+1, '即将或正在运动')
                    playback_attempted = True
                options = {'on_endpoint':preview} if early and index+1<count else {}
                result = controller.execute_chunk(response['actions'], snapshot,
                                      response['client_timing']['response_received_at_s'], **options)
                if pending is not None and result.get('reobserve') and result['executed_steps']==0:
                    attendant.check()
                    controller.check_health()
                    discard_candidate(session,index,result['reobserve'])
                    continue
                session.emit({'event':'chunk_complete', 'index':index, **result})
                idle = coordinated and bool(result.get('idle_report'))
                if config['execution'].get('stop_between_chunks', False):
                    end = '末点到位，已收到连续空闲反馈' if idle else '块末缓停已返回'
                    print(f"动作块 {index + 1}: 已发送 {result['executed_steps']} 步，{end}")
                if linked and ((not idle and result.get('stop_acknowledged') is not True)
                               or result['executed_steps'] != expected_steps):
                    raise RuntimeError('本块未完整执行或缓停未成功，结束本轮')
            index += 1
            retries = 0
        if probe:
            # Outside the one-item playback loop. This response is only recorded.
            attendant.check()
            snapshot, frames = cached_observation(controller, cameras, config['observation'])
            attendant.progress(1, '首块已发完，第二块只预测，不再下发')
            observation, timing = build_observation(snapshot, frames, args.task, **limits)
            attendant.check()
            response = client.infer(observation)
            current = robot.get_state(timeout_s=0, max_age_s=config['execution']['max_state_age_s'])
            save_prediction(session, 1, observation, response, timing)
            session.emit(dict(event='cached_preview_only', index=1, executed_steps=0,
                              observation_sequence=int(snapshot.sequence),
                              state_sequence=int(current.sequence), received_s=float(current.received_at_s),
                              max_joint_speed_reading=float(np.abs(snapshot.raw_state[19:26]).max()),
                              drift_deg=float(np.abs(current.raw_state[:7]-snapshot.raw_state[:7]).max()),
                              first_step_gap_deg=float(np.abs(response['actions'][0,:7]-current.raw_state[:7]).max())))
            attendant.check()
        if linked:
            print(f'已发送 {count} 块，正在记录尾段。请继续观察现场。', flush=True)
            if full:
                attendant.progress(count, '已到上限，正在记录末段')
            if fifty:
                frames_after_ack(controller, cameras, config['observation'], session.emit, index=count, final=True)
            else:
                wait_for_frames(controller, robot.state_buffer, cameras, config['observation'],
                                session.emit, index=count, final=True,
                                window_spread_deg=spread_deg, record_angles_only=record_angles_only)
    except BaseException as exc:
        failure = repr(exc)
        raise
    finally:
        errors = []
        if controller is not None:
            try:
                session.emit({'event':'stop', **controller.stop()})
            except BaseException as exc:
                errors.append('controller.stop: ' + repr(exc))
                shutdown_ok = controller.shutdown_complete
        if full and attendant.stop_requested:
            session.emit({'event':'operator_stop', 'monotonic_s':clock.monotonic()})
        if playback_attempted and failure and not errors:
            # Request stop first. Then allow the existing recorders to capture
            # the tail of an interrupted trial, with no further observations.
            try:
                import time
                print('试动中止，已请求停止。请核对现场。三路录像继续采集 2 秒。', flush=True)
                time.sleep(2.0)
            except KeyboardInterrupt:
                pass
        # Do not close a handle while a blocked SDK worker may still use it.
        for name, resource in [('client',client), ('cameras',cameras)]:
            if resource is not None:
                try:
                    result = resource.close()
                    if name == 'client': session.emit({'event':'network_close', 'report':result})
                except BaseException as exc: errors.append(name + '.close: ' + repr(exc))
        # The proxy requests child shutdown; only that child closes its native
        # handle, after its current call returns. This is safe even when the
        # controller's gripper RPC thread missed its join deadline.
        if gripper is not None:
            try: gripper.close()
            except BaseException as exc: errors.append('gripper.close: ' + repr(exc))
        if shutdown_ok:
            try: robot.close()
            except BaseException as exc: errors.append('robot.close: ' + repr(exc))
        if gripper is not None:
            try: write_json(session.path / 'gripper_process.json', gripper.status())
            except Exception as exc: errors.append('gripper_process report: ' + repr(exc))
        if controller is not None:
            try:
                # Keep disk serialization outside the command loop. The
                # controller retains only a bounded in-memory timing trace.
                write_json(session.path / 'control_timing.json', controller.timing_report())
            except Exception as exc:
                errors.append('control_timing: ' + repr(exc))
        if gripper is not None and gripper.status()['alive']:
            shutdown_ok = False
        if getattr(args, 'capture_dir', None) is not None:
            try:
                # No new callback or disk I/O in the motion loop. Only copy the
                # bounded feedback history after the existing SDK shutdown.
                if not shutdown_ok:
                    raise RuntimeError('SDK shutdown incomplete, feedback not exported')
                save_feedback(session.path, robot.state_buffer, config)
                if trace is not None:
                    trace.save(session.path)
            except Exception as exc:
                errors.append('feedback export: ' + repr(exc))
        write_json(session.path / 'completion.json', {'failure':failure, 'cleanup_errors':errors,
                   'sdk_workers_stopped':shutdown_ok, 'hardware_acceptance':False})
        session.close()
        print(f'记录：{session.path}')
        if errors:
            for error in errors: print(error, file=sys.stderr)
            if failure is None: raise RuntimeError('Session shutdown incomplete; see completion.json')


def main(argv=None):
    args = parser().parse_args(argv)
    config = load_settings(args.config)
    if args.command == 'check':
        print('模式：离线检查；不连接服务器、机械臂或相机。')
        print('Python:', sys.version.split()[0], 'OS:', platform.system())
        print('SFT checkpoint_step:', config['policy']['checkpoint_step'])
        for package in ('numpy','Pillow','msgpack','websockets','PyYAML','opencv-python','pyrealsense2','robotic-arm'):
            try: print(package, importlib.metadata.version(package))
            except importlib.metadata.PackageNotFoundError: print(package, '未安装')
        print('尚待确认：', ', '.join(pending_items(config)) or '无')
        return 0
    for name in ('requests', 'chunks'):
        if hasattr(args, name) and getattr(args, name) < 1:
            raise ValueError(f'--{name} must be positive')
    if args.command == 'replay': replay(config, args)
    else: hardware(config, args)
    return 0


if __name__ == '__main__':
    try: raise SystemExit(main())
    except KeyboardInterrupt:
        print('已请求退出。', file=sys.stderr)
        raise SystemExit(130)
    except Exception as exc:
        print(f'错误：{exc}', file=sys.stderr)
        raise SystemExit(1)
