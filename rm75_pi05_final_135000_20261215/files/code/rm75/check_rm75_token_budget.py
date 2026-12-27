#!/usr/bin/env python3
"""Check the four prompts against synthetic boundary values of 29 discrete state tokens."""
import json
from pathlib import Path

import numpy as np
import sentencepiece

ROOT = Path('/root/autodl-tmp/pi_real')
manifest = json.loads((ROOT / 'configs/rm75_pi05/split_manifest.json').read_text())
tokenizer = sentencepiece.SentencePieceProcessor(model_file=str(ROOT / '.cache/openpi/big_vision/paligemma_tokenizer.model'))
rng = np.random.default_rng(42)
states = [np.full(29, value) for value in range(-1, 256)]
states.extend(rng.integers(-1, 256, size=(128, 29)))
results = {}
for name, entry in manifest['datasets'].items():
    prompt = entry['task'].strip().replace('_', ' ').replace('\n', ' ')
    lengths = []
    for state in states:
        state_text = ' '.join(map(str, state.tolist()))
        text = f'Task: {prompt}, State: {state_text};\nAction: '
        lengths.append(len(tokenizer.encode(text, add_bos=True)))
    assert max(lengths) < 200, (name, max(lengths))
    results[name] = {'prompt': entry['task'], 'synthetic_cases': len(lengths),
                     'minimum_tokens': min(lengths), 'maximum_tokens': max(lengths)}
report = {'status': 'passed', 'max_token_len': 200, 'state_dimensions': 29,
          'scope': 'Synthetic boundary and mixed-bin checks; not a full dataset token scan',
          'state_bins': [-1, 255], 'tasks': results}
path = ROOT / 'outputs/rm75_training_setup_20261128/token_budget_check.json'
path.write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report, indent=2))
