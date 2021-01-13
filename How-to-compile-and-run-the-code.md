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
conda install -c rapidsai-nightly -c nvidia -c conda-forge -c defaults cudf=0.17 python=3.8 cudatoolkit=<your CUDA version>
```
or compile from source by following [these instructions](https://github.com/rapidsai/cudf/blob/branch-0.17/CONTRIBUTING.md#script-to-build-cudf-from-source).

**Step 3: Install UCX and NCCL through conda**
```bash
conda install -c rapidsai-nightly -c nvidia -c conda-forge -c defaults ucx ucx-proc=*=gpu nccl
```

**Step 4: Install nvcomp**

Clone the nvcomp repo and build nvcomp
```bash
git clone https://github.com/NVIDIA/nvcomp && cd nvcomp
mkdir -p build && cd build && cmake ..
make -j
```

**Step 5: Setup the environment variables**

```
export CUDA_HOME=$(dirname $(dirname $(which nvcc)))
export CUDF_HOME=$CONDA_PREFIX
export UCX_HOME=$CUDF_HOME
export NCCL_HOME=$CUDF_HOME
export MPI_HOME=$(dirname $(dirname $(which mpirun)))
export NVCOMP_HOME=<nvcomp build directory in step 4>
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$CUDF_HOME/lib:$NVCOMP_HOME/lib
```

**Step 6: Compile the distributed join code**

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