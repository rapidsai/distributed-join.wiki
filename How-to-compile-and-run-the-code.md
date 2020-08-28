## Setup the environment

**Step 1: create a new conda environment**
```bash
conda create --name join
conda activate join
```

**Step 2: Install cuDF**

We have two options for installing cuDF.

Either installing directly through conda,
```bash
conda install -c rapidsai -c nvidia -c numba -c conda-forge cudf=0.15 python=3.7 cudatoolkit=<your CUDA version>
```
or compile from source by following [these instructions](https://github.com/rapidsai/cudf/blob/branch-0.15/CONTRIBUTING.md#script-to-build-cudf-from-source).

**Step 3: Install UCX through conda**
```bash
conda install -c rapidsai -c nvidia -c conda-forge -c defaults ucx ucx-proc=*=gpu
```

**Step 4: Setup the environment variables**

- Set `CUDA_HOME` to the installation location of the CUDA toolkit.
- Set `CUB_HOME` to the installation location of [CUB](https://nvlabs.github.io/cub/index.html). If you are using CUDA 11, set `CUB_HOME` to `$CUDA_HOME`.
- Set `CUDF_HOME` to `<conda install path>/envs/join`.
- Set `UCX_HOME` to `$CUDF_HOME`.
- Set `MPI_HOME` to the installation location of MPI.
- Append `$CUDF_HOME/lib` to `$LD_LIBRARY_PATH`.

**Step 5: Compile the distributed join code**

Get the code through
```bash
git clone https://github.com/rapidsai/distributed-join
```

Change the `CUDA_CFLAGS` in `Makefile` to accommodate your particular architecture. For example, if you are using Ampere, set `-arch=` to `sm_80`.

Then compile the code
```bash
make -j
```

## Run the code

```bash
UCX_MEMTYPE_CACHE=n UCX_TLS=sm,cuda_copy,cuda_ipc mpirun -n 4 --cpus-per-rank 2 benchmark/distributed_join
```