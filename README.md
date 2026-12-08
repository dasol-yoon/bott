# BOTT (Bayesian Optimized Tilt & Thickness)

Use Bayesian Optimization to get thickness and tilt of the given position averaged convergent beam electron diffraction (PACBED) image. 

This package uses abTEM to simulate PACBEDs, which are used as input images during the Bayesian Optimization.

## Getting started
1. Install [miniforge](https://github.com/conda-forge/miniforge), then create the environment and install the package:

```bash
conda env create -f environment.yml
conda activate bott
pip install -e .
```

The environment pins torch 2.5.1 (CUDA 12.4 wheels), botorch 0.13, abTEM 1.0.12 and cupy. `cuda-nvcc` provides libNVVM
for abTEM's GPU kernels. Your NVIDIA driver must support CUDA 12.4 or newer (`nvidia-smi`).

2. Run the tests with `pytest`. The GPU golden tests are marked `slow`; run them with `pytest -m slow`.

The YAML-driven entry point is described in `PLAN.md` (Stage 2) and in the usage section that will follow.

## Support
If you run into problems, have questions or suggested features / modifications, please create an issue [here](https://github.com/dasol-yoon/bott/issues/new/choose).

## Authors
- Dasol Yoon (dy327@cornell.edu)
- Poompol Buathong (pb482@cornell.edu)
- Chia-Hao Lee (cl2696@cornell.edu)

## License

## Citation
