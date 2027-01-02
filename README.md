# VLA_Compress_SpecPruneVLA

**PAI-SG Phase 11 `SpecPrune-VLA` - S-verification FAILED - challengers welcome**

Part of the Physical AI Spider Grid (PAI-SG) of the Statera Working Group. **S level**: one fixed setting, no tuning, judged on seed 777, small controlled data. It is not a benchmark and not evidence for a robot, a Jetson or a driving stack.

## Status

| item | function (Taxonomy) | learning paradigm | evidence_level | S verdict (seed 777) | value (seed 777) | seeds passed |
|---|---|---|---|---|---|---|
| SpecPrune-VLA | `control.action_policy` | supervised (imitation) | from_scratch action expert on a frozen public VLM, S budget | fail(below_min) | 0.320 | 3 / 6 |

## Method

Image tokens are pruned with the policy attention of the previous inference and changed patches, then again at a middle layer together with the relevance for the instruction; more tokens are kept during slow motion. The first inference of an episode is not pruned. Reference as above for an ignored instruction; minimum = the larger of reference + 0.20 and 0.9 x the success of the uncompressed policy of the same run (see `result.json`). Base shared by the VLA repositories of this phase: frozen public SmolVLM-256M-Instruct (first 12 language layers, Apache-2.0) and a flow-matching action expert (4 layers, 384 wide), the layout of SmolVLA at a smaller size. In all of them two pointer queries made from the instruction attend to the image tokens, trained with an auxiliary loss on the demonstrated block and plate positions (not part of the papers). **These are not the SmolVLA weights and not the authors' base model.**

This is a **light re-implementation of the core idea** written for this check (small network, short schedule), not the authors' code and not a reproduction of the paper's numbers.

Paper: SpecPrune-VLA: Accelerating vision-language-action models via action-aware self-speculative pruning, 2025

## Results

Data: synthetic 2D table world written for this check (3 blocks and 2 plates of 5 different colours, instruction "put the <colour> block on the <colour> plate"); 6,000 frames from a noisy scripted expert; 200 fixed test scenes in closed loop.

Value: closed-loop success rate (right block released on the right plate within 48 steps).

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `va_specprune_v2` | 0.320 | 0.165 | 0.562 | 0.623 -> 0.041 | fail(below_min) |
| 778 | `va_specprune_v2_s778` | 0.990 | 0.165 | 0.900 | 0.413 -> 0.013 | pass |
| 779 | `va_specprune_v2_s779` | 0.325 | 0.165 | 0.634 | 0.619 -> 0.040 | fail(below_min) |
| 780 | `va_specprune_v2_s780` | 0.995 | 0.165 | 0.895 | 0.389 -> 0.013 | pass |
| 781 | `va_specprune_v2_s781` | 0.980 | 0.165 | 0.895 | 0.388 -> 0.013 | pass |
| 782 | `va_specprune_v2_s782` | 0.310 | 0.165 | 0.594 | 0.608 -> 0.039 | fail(below_min) |

All 6 finished seeds: mean 0.653, range 0.310 - 0.995 (failed runs included).

![training loss](curve.png)

<details><summary>Details of the seed-777 run</summary>

| key | value |
|---|---|
| trained_params | 14618117 |
| base | SmolVLM-256M-Instruct (first 12 language layers, frozen) + flow-matching expert |
| bs | 32 |
| demos | 6000 |
| simple_reference | 0.165 |
| train_min | 15.0 |
| success_uncompressed | 0.625 |
| success_pruning_path_keeping_all | 0.625 |
| image_tokens_kept_of_64 | 26.8333 |
| peak_vram_gb | 2.17 |

</details>

One synthetic task with simple graphics and idealised gripping. This says nothing about LIBERO, SimplerEnv or real robots, and speed-ups claimed in the paper were not measured.

## Earlier version (kept)

First version: an error of ours, not a result of the method. The instruction stands before the image, so under the causal mask its attention to the image was always zero; the token score was undefined and instruction tokens were dropped. Version 2 computes this relevance without the causal mask, uses the attention of the action policy from the previous inference and leaves the first inference complete.

| seed | run | value | reference | minimum | loss first 10 % -> last 10 % | S verdict |
|---|---|---|---|---|---|---|
| 777 | `va_specprune` | 0.015 | 0.165 | 0.567 | 0.619 -> 0.039 | fail(below_min) |

## Known failures - challengers welcome

**This method did not pass the S rule here (seed 777).** The failed runs are published as they are:

- seed 777 (`va_specprune_v2`): fail(below_min) - 0.3199999928474426 < 0.5625
- seed 779 (`va_specprune_v2_s779`): fail(below_min) - 0.32499998807907104 < 0.6345
- seed 782 (`va_specprune_v2_s782`): fail(below_min) - 0.3100000023841858 < 0.594

If you can make it pass on the same data and budget, please open an Issue or a Pull Request with your change and the resulting `results/<run>/` files.

S rule: completed; mean training loss of the last 10 % of the steps <= 0.8 x the first 10 %; value >= minimum. All limits were fixed before the runs.

## Weights

Release v1.0: `va_specprune_v2_model.pth` (58.5 MB), SHA-256 `57c70a5dfa5ea73d895e31286ed13c092475b4cb33a6321617e10b68dc22d953`.

## Reproduce

```bash
export P2_ROOT=$PWD/work && mkdir -p $P2_ROOT/datasets   # put the data named above in $P2_ROOT/datasets
cd code
P2_SEED=777 python p11_vla.py --model specprune --name va_specprune_v2
python s_table.py
```

Environment: RTX 4070 Laptop 8 GB, Ubuntu, PyTorch 2.5.1 + CUDA 12.4. Code license: MIT.
