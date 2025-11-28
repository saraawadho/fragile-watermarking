# Results Directory

This directory stores experimental outputs and generated files.

## Generated Files

- `fragile_triggers.pth`: Generated watermark triggers (100 samples)
- `pruning_sensitivity.png`: Pruning attack sensitivity plot
- `*.log`: Experiment logs

## Trigger File Contents

The `fragile_triggers.pth` file contains:
```python
{
    'triggers': tensor (100, 3, 32, 32),
    'secret_key': tensor (100,),
    'generator_state': OrderedDict,
    'config': dict
}
```

## Expected Metrics

- AccTri: 1.0000
- Confidence: ~0.14-0.15
- Entropy: ~2.24 (97% of maximum)
