# Hybrid Channel-Fusion Time Series Transformer (HCFT)

This is the official implementation of the report **Hybrid Channel-Fusion Time Series Transformer**. This codebase is built on [PatchTST/PatchTST_supervised](https://github.com/yuqinie98/PatchTST/tree/main/PatchTST_supervised). The log files and results for the experiments included in the report are stored in ``/results.txt`` and ``/logs``.


To reproduce the results, following the instructions below:

1. Downloading the data following the guidance of [Autoformer](https://drive.google.com/drive/folders/1ZOYpTUa82_jCcxIdTmyr0LXQfvaM9vIy). Please directly store the ``.csv`` files in ``/datasets``. We didn't test on the Traffic dataset due to the compute limit for over 800 channels.

2. Install requirements. ``pip install -r requirements.txt``.

3. Training. Directly running the corresponding scripts in ``/scripts/PatchTST_Hybrid`` for target datasets. The matrics results will be in both ``result.txt`` and log files. The model will be stored in ``/checkpoints`` by default. You could modify ``e_layers`` and ``n_cc_layers`` for the number of CI and CC layers, separately.

We tested the code with CUDA 12.8 and 4 NVIDIA A6000 GPUs.