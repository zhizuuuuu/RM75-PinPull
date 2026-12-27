#!/usr/bin/env python3
"""Convert the official pi05 checkpoint using the exact RM75 model configuration."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint-dir')
    parser.add_argument('--output-dir')
    parser.add_argument('--precision', choices=['bfloat16', 'float32'], default='bfloat16')
    parser.add_argument('--describe', action='store_true')
    args = parser.parse_args()
    from rm75_openpi import project_root, register
    from train_rm75_pi05 import load_upstream
    register()
    source = Path(args.checkpoint_dir) if args.checkpoint_dir else project_root() / 'models/pi05_base'
    output = Path(args.output_dir) if args.output_dir else project_root() / 'models/pi05_base_pytorch'
    if args.describe:
        print(json.dumps({'checkpoint_dir': str(source), 'output_dir': str(output),
                          'config_name': 'pi05_rm75_multitask', 'precision': args.precision,
                          'conversion_started': False}, indent=2))
        return
    if not (source / 'params/manifest.ocdbt').is_file():
        raise FileNotFoundError('Pass the checkpoint root containing params/, not the params directory itself')
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Conversion output must be empty: {output}')
    ancestor = output.parent
    while not ancestor.exists():
        ancestor = ancestor.parent
    if shutil.disk_usage(ancestor).free < 22 * 1024**3:
        raise RuntimeError('Conversion requires at least 22 GiB free here (up to 14 GiB output plus 8 GiB reserve)')
    limit_path = Path('/sys/fs/cgroup/memory.max')
    if limit_path.exists():
        limit = limit_path.read_text().strip()
        if limit.isdigit() and int(limit) < 32 * 1024**3:
            raise RuntimeError('The official converter loads full tensors; this container has less than 32 GiB RAM. Use normal A800 mode with sufficient host RAM.')
    upstream = load_upstream('rm75_upstream_convert', project_root() / 'openpi/examples/convert_jax_model_to_pytorch.py')
    # Upstream uses strict=False. Require complete parameter coverage, allowing only
    # missing aliases whose shared storage was demonstrably loaded through another key.
    import torch
    model_class = upstream.openpi.models_pytorch.pi0_pytorch.PI0Pytorch
    original_load = model_class.load_state_dict
    audit = {}

    def audited_load(model, state_dict, *load_args, **load_kwargs):
        result = original_load(model, state_dict, *load_args, **load_kwargs)
        actual = model.state_dict()
        def identity(tensor):
            return (tensor.untyped_storage().data_ptr(), tensor.storage_offset(),
                    tuple(tensor.shape), tuple(tensor.stride()))
        provided = {identity(actual[key]): key for key in state_dict if key in actual}
        aliases = {key: provided.get(identity(actual[key])) for key in result.missing_keys}
        unresolved = [key for key, alias in aliases.items() if alias is None]
        unused_head = 'paligemma_with_expert.gemma_expert.lm_head.weight'
        initialized_unused = []
        if unused_head in unresolved:
            # Pinned OpenPI calls gemma_expert.model.forward, then action_out_proj;
            # its CausalLM vocabulary head has no path to either training loss or
            # sample_actions. Keep the official checkpoint schema, deterministically
            # zeroing this unused parameter instead of saving a random tensor.
            expert = model.paligemma_with_expert.gemma_expert
            if expert.model.embed_tokens is not None or not isinstance(expert.lm_head, torch.nn.Linear):
                raise RuntimeError('Unexpected expert structure: cannot approve unused language head')
            with torch.no_grad():
                expert.lm_head.weight.zero_()
            initialized_unused.append(unused_head)
            unresolved.remove(unused_head)
            del aliases[unused_head]
        if result.unexpected_keys or unresolved:
            raise RuntimeError(f'Incomplete conversion: missing={unresolved}, unexpected={result.unexpected_keys}')
        for key, tensor in state_dict.items():
            loaded = actual[key]
            expected = tensor.to(device=loaded.device, dtype=loaded.dtype)
            if not torch.isfinite(loaded).all().item() or not torch.equal(loaded, expected):
                raise RuntimeError(f'Converted parameter is nonfinite or differs after loading: {key}')
        audit.update(provided_keys=len(state_dict), model_keys=len(actual),
                     shared_aliases=aliases, unexpected_keys=list(result.unexpected_keys),
                     unresolved_missing_keys=unresolved, loaded_values_match=True,
                     loaded_values_finite=True, unused_parameters_initialized_to_zero=initialized_unused,
                     unused_head_reason='The expert vocabulary head is not used by PI0Pytorch.forward or sample_actions; both use gemma_expert.model plus action_out_proj')
        return result

    model_class.load_state_dict = audited_load
    try:
        upstream.main(checkpoint_dir=str(source), config_name='pi05_rm75_multitask', output_path=str(output), precision=args.precision)
    finally:
        model_class.load_state_dict = original_load
    if not audit:
        raise RuntimeError('Upstream conversion did not call the audited parameter loader')
    weights = output / 'model.safetensors'
    digest = hashlib.sha256()
    with weights.open('rb') as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    audit.update(source=str(source), output=str(output), precision=args.precision,
                 weights_bytes=weights.stat().st_size, weights_sha256=digest.hexdigest(), status='passed')
    (output / 'conversion_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print(json.dumps(audit, indent=2))


if __name__ == '__main__':
    main()
