#!/usr/bin/env python3
"""Per-process RM75 training compilation without modifying the OpenPI checkout.

The pinned OpenPI joint prefix/suffix forward unconditionally re-enables layer
checkpointing in training mode. Remove only that override on this model instance
so its public gradient_checkpointing_disable() method is actually respected.
"""
from __future__ import annotations

import hashlib
import inspect
import linecache
import os
from pathlib import Path
import textwrap
import types


FORCED_CHECKPOINT_BLOCK = '''        # Force enable gradient checkpointing if we're in training mode and the model supports it
        if self.training and hasattr(self.gemma_expert.model, "gradient_checkpointing"):
            if not self.gemma_expert.model.gradient_checkpointing:
                print("Forcing gradient checkpointing to be enabled for Gemma expert model")
                self.gemma_expert.model.gradient_checkpointing = True
            use_gradient_checkpointing = True

'''


def _digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def checkpointing_flags(model):
    """Report the public switch and all boolean module checkpointing switches."""
    flags = {'model.gradient_checkpointing_enabled': bool(model.is_gradient_checkpointing_enabled())}
    for name, module in model.named_modules():
        value = getattr(module, 'gradient_checkpointing', None)
        if isinstance(value, bool):
            flags[(name or 'model') + '.gradient_checkpointing'] = value
    return flags


def prepare_compiled_training(model, *, compile_threads=2):
    """Return (original_model, compiled_training_forward, JSON-serializable report).

    Call after loading weights, before the first training forward. Validation,
    optimizer construction, and checkpoint saving must keep using original_model.
    This call does not execute a model forward or allocate an example batch.
    """
    if type(compile_threads) is not int or compile_threads < 1:
        raise ValueError('compile_threads must be a positive integer')
    os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = str(compile_threads)
    import torch
    import torch._dynamo.config
    import torch._inductor.config

    torch._inductor.config.compile_threads = compile_threads
    torch._dynamo.config.suppress_errors = False

    wrapper = model.paligemma_with_expert
    if '_rm75_fast_checkpoint_patch' in wrapper.__dict__ or 'forward' in wrapper.__dict__:
        raise RuntimeError('Gemma forward already has an instance override; refusing to stack patches')
    original = type(wrapper).forward
    source = textwrap.dedent(inspect.getsource(original))
    if source.count(FORCED_CHECKPOINT_BLOCK) != 1:
        raise RuntimeError('Pinned OpenPI forced-checkpointing block does not match exactly once')
    replacement = ('        # RM75 runtime patch: respect the explicit checkpointing switch.\n\n')
    patched_source = source.replace(FORCED_CHECKPOINT_BLOCK, replacement)
    # Keep diagnostics and Dynamo source extraction usable for the in-memory code.
    virtual_filename = f'<rm75_fast_gemma_forward_{_digest(patched_source)[:16]}>'
    linecache.cache[virtual_filename] = (
        len(patched_source), None, patched_source.splitlines(keepends=True), virtual_filename)
    namespace = dict(original.__globals__)
    exec(compile(patched_source, virtual_filename, 'exec'), namespace)
    patched = namespace['forward']
    patched.__module__ = original.__module__
    wrapper.forward = types.MethodType(patched, wrapper)
    wrapper._rm75_fast_checkpoint_patch = True

    model.gradient_checkpointing_disable()
    # The wrapper's optional switch is separate from the public PI0 switches.
    wrapper.gradient_checkpointing = False
    flags = checkpointing_flags(model)
    if any(flags.values()):
        raise RuntimeError(f'Checkpointing is still active after disabling: {flags}')
    source_file = inspect.getsourcefile(original)
    report = {
        'training_forward_compiled': True,
        'compile_is_lazy_until_first_forward': True,
        'backend': 'inductor', 'mode': 'default', 'fullgraph': False, 'dynamic': False,
        'compile_threads': compile_threads, 'suppress_errors': False,
        'checkpointing_flags': flags,
        'gemma_source_file': source_file,
        'gemma_source_file_sha256': hashlib.sha256(Path(source_file).read_bytes()).hexdigest(),
        'original_forward_sha256': _digest(source),
        'patched_forward_sha256': _digest(patched_source),
        'removed_block_sha256': _digest(FORCED_CHECKPOINT_BLOCK),
        'patch_scope': 'one model instance in this process; no checkout files changed',
        'validation': 'original model.sample_actions; inference compilation remains disabled',
        'checkpoint': 'original model.state_dict; no _orig_mod wrapper prefixes',
        'training_attention': 'unchanged pinned OpenPI eager attention implementation',
    }
    compiled_forward = torch.compile(model.forward, backend='inductor', mode='default',
                                     fullgraph=False, dynamic=False)
    return model, compiled_forward, report
