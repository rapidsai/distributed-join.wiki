## Setup the environment

**Step 1: create a new conda environment**
```bash
conda create --name join
conda activate join
```

**Step 2: Install UCX through conda**
```bash
conda install -c rapidsai ucx
```

**Step 3: Install cuDF**

We have two options for installing cuDF.

Either installing directly through conda,
```bash
conda install -c rapidsai -c nvidia -c numba -c conda-forge cudf=0.15 python=3.7 cudatoolkit=<your CUDA version>
```
or compile from source by following [these instructions](https://github.com/rapidsai/cudf/blob/branch-0.15/CONTRIBUTING.md#script-to-build-cudf-from-source).

## Run the code