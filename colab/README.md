# PP-DocLayoutV3 Colab training bundle

Use `PP_DocLayoutV3_Resume_T4_Stable.ipynb` to resume the full run from a
shared Google Drive account. Use `PP_DocLayoutV3_FineTuning_T4.ipynb` only for
the already-completed original smoke workflow.

```text
pp_doclayout_v3_final_647_v1.zip
```

## Recommended sequence

1. Upload or shortcut the dataset ZIP in Google Drive.
2. Share `full_pp_doclayout_v3_v1` with Editor permission and add its shortcut
   under `MyDrive/pp_doclayout_v3_runs/`.
3. Open the notebook in Google Colab.
4. Select a T4 GPU runtime.
5. Run cells in order. The notebook verifies the shared checkpoint, installs
   the pinned stack, and selects the newest optimizer-backed checkpoint.
6. Confirm section 9 reports the expected completed epoch count before
   allowing training to continue.

## Pinned environment

- PaddleX: `v3.6.1`
- PaddlePaddle GPU: `3.3.0`
- Wheel CUDA channel: `cu118`
- Training plugin: `PaddleDetection`

The notebook uses batch size 1 for the 15 GB T4. It leaves the official
PP-DocLayoutV3 pretrained-weight path in the pinned PaddleX configuration and
overrides the private-dataset class count to 13.

The stable resume notebook also uses `worker_num=0`, disables shared-memory
loading and per-iteration VisualDL writes, streams unbuffered progress, and
saves a checkpoint after every epoch.

## Training profiles

| Profile | Epochs | Batch | Learning rate | Purpose |
|---|---:|---:|---:|---|
| `smoke` | 1 | 1 | `1e-5` | Verify the complete pipeline |
| `full` | 30 | 1 | `2.5e-5` | First full fine-tuning experiment |

The Fire Insurance pages are used for validation. The Health Insurance pages
are evaluated through a temporary test-as-validation view only after training;
the original dataset is not modified.

Dataset limitation: Fire validation contains no `radio_button` or `stamp_area`
instances, and Health test contains no `stamp_area`. The notebook reports this
explicitly because those split-specific per-class AP values cannot be measured.

Official references:

- [PP-DocLayoutV3 layout-analysis tutorial](https://paddlepaddle.github.io/PaddleX/latest/en/module_usage/tutorials/ocr_modules/layout_analysis.html)
- [PaddleX plugin installation](https://paddlepaddle.github.io/PaddleX/3.5/en/installation/installation.html)
- [PaddleX training parameters](https://paddlepaddle.github.io/PaddleX/3.7/en/module_usage/instructions/config_parameters_common.html)
