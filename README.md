# Corgias
<div align="center">
<p align="center">
    <img src="CORGIAS.png?raw=true?" alt="corgias-logo" width="300">
   <br> This logo was generated with the aid from AI (DALL·E).
</p>
<h1>CORGIAS</h1>
<h3>CORrelated Genes Identifier by considering Ancestral State</h3>
</div>

[![DOI](https://zenodo.org/badge/961329653.svg)](https://doi.org/10.5281/zenodo.15583904)
[![install with bioconda](https://img.shields.io/badge/install%20with-bioconda-brightgreen.svg)](https://anaconda.org/bioconda/corgias)
[![Conda version](https://img.shields.io/conda/vn/bioconda/corgias.svg)](https://anaconda.org/bioconda/corgias)

CORGIAS is a phylogenetic profiling tool for a large-scale dataset comprising of thousands and tens of thousands of orthologs and genomes. As co- and anti-correlated orthologs are expexted to be functionally related, CORGIAS can help functional annotation of orthologs, especially those showing no sequence similarity to functionally known genes.


## Platform Support
| Feature | Linux | macOS |
|---|---|---|
| Core functionality | ✓ | ✓ |
| Polars acceleration | ✓ | ✓ |
| CuPy GPU acceleration | ✓ (NVIDIA GPU required) | ✗ |

## Installation

> **Note:** Python >=3.10, <3.13 is recommended. `ete3` is incompatible with Python 3.13+ (the `cgi` module was removed).

### Bioconda (recommended)
```bash
conda install bioconda::corgias

# or, to install into a dedicated environment
conda create -n corgias -c conda-forge -c bioconda corgias
conda activate corgias
```

This pulls in `pastml` and the other runtime dependencies for you. The Bioconda package itself is CPU-only; see the next section to add GPU support to a conda environment.

#### Adding GPU support to a conda environment (Linux + NVIDIA GPU)

CuPy is not a dependency of the Bioconda package, so install it into the same environment afterwards. Nothing else needs to be configured: CORGIAS exposes the `--gpu` and `-nb/--num_blocks` options for the `naive`, `cotr` and `sev` methods as soon as `cupy` can be imported.

```bash
# Create an environment with corgias, then add CuPy from conda-forge
conda create -n corgias-gpu -c conda-forge -c bioconda corgias
conda activate corgias-gpu
conda install -c conda-forge cupy "cuda-version=12"

# Verify that the GPU backend is picked up
python -c "import cupy; print(cupy.cuda.runtime.getDeviceCount())"
corgias profiling --help | grep -- --gpu

# Run a method with GPU acceleration
corgias profiling -m naive -og samples/archaea_COG_table99.csv \
                  -o naive_gpu.csv -c 4 --gpu -nb 4
```

Notes:

- conda-forge's `cupy` ships the CUDA runtime libraries it needs, so only an NVIDIA driver supporting CUDA 12.x is required on the host; a system-wide CUDA toolkit installation is not.
- GPU acceleration is Linux-only and applies to the `naive`, `cotr` and `sev` methods. On macOS `cupy` is unavailable, and `--gpu` is not shown in `corgias profiling --help`.
- If a run fails with a GPU out-of-memory error, set or increase `-nb/--num_blocks` (e.g. `-nb 4`) so the matrices are processed in smaller blocks.
- `mamba` can be substituted for `conda` in all of the commands above.

### Containers

Container images are built automatically for every Bioconda release and are distributed via BioContainers and the Galaxy Project depot.

```bash
# Docker
docker run --rm quay.io/biocontainers/corgias:1.2.0--pyhdfd78af_0-amd64 corgias --help

# Singularity / Apptainer
singularity run \
    https://depot.galaxyproject.org/singularity/corgias%3A1.2.0--pyhdfd78af_0-amd64 \
    corgias --help
```

Replace the tag with the build matching the release you want; available tags are listed on the [BioContainers quay.io repository](https://quay.io/repository/biocontainers/corgias?tab=tags).

### pip
```bash
# CPU-only
pip install corgias

# With GPU support (NVIDIA CUDA 12.x, Linux only)
pip install corgias[gpu]
```

### From source
```bash
git clone https://github.com/ynishimuraLv/corgias.git
cd corgias

# Create the virtual environment (Optional, but recommended)
python -m venv .venv
. .venv/bin/activate

# For System with GPU compatible CUDA 12.x
# This option is not available on macOS.
python -m pip install .[gpu]

# For System without a compatible GPU (CPU-only)
python -m pip install .
```

## Usage at a glance

**Detailed usage is discreibed [here](./USAGE.md)**

### Ancestral state reconstruction

```bash
# Reconstruct by a maximum-likelihood method
corgias asr -t samples/archaea_hq90.tre -d samples/archaea_COG_table99.csv -i 0  \
            --work_dir ML_result -c 4 --prediction_method ML --test 5

# Reconstruct by a maximum-parsimony method
corgias asr -t samples/archaea_hq90.tre -d samples/archaea_COG_table99.csv -i 0  \
            --work_dir MP_result -c 4 --prediction_method MP --test 5
```

### Phylogenetic profiling
```bash
# naime method
corgias profiling -m naive -og samples/archaea_COG_table99.csv \
                  -o naive_test.csv -c 4 --test 5

# run lenth encoding (RLE)
corgias profiling -m rle -og samples/archaea_COG_table99.csv \
                  -t samples/archaea_hq90.tre -o rle_test.csv -c 4 --test 5

# clade-wise adjustment (CWA)
corgias profiling -m cwa -og samples/archaea_COG_table99.csv \
                  -t samples/archaea_hq90.tre -o cwa_test.csv -c 4  --test 5

# ancestral state adjustment (ASA)
corgias profiling -m asa -a ML_result -t samples/archaea_hq90.tre -o asa_test.csv -c 4 --test 5

# cotransitions (cotr)
corgias profiling -m cotr -og samples/archaea_COG_table99.csv -t samples/archaea_hq90.tre -o cotr_test.csv -c 4 --test 5

# simultaneous evolution test (SEV)
corgias profiling -m sev -a MP_result -t samples/archaea_hq90.tre -o sev_test.csv -c 4 --test 5
```

### Statistical test
```bash
corgias stat -i naive_test.csv -m naive -o stat_naive.csv -c 4
corgias stat -i rle_test.csv -m rle -o stat_rle.csv -c 4
corgias stat -i cwa_test.csv -m cwa -o stat_cwa.csv -c 4
corgias stat -i asa_test.csv -m asa -o stat_asa.csv -c 4
corgias stat -i cotr_test.csv -m cotr -o stat_cotr.csv -c 4
corgias stat -i sev_test.csv -m sev -o stat_sev.csv -c 4
```

## License

This project is licensed under the GPL3.0 License. See the `LICENSE` file for details.

## Citation

If you use CORGIAS in your research, please the paper below:

```
Yuki Nishimura, Kimiho Omae, Kento Tominnaga, Wataru Iwasaki.
CORGIAS: identifying correlated gene pairs by considering evolutionary history in a large-scale prokaryotic genome dataset
NAR Genomics and Bioinformatics, 2025, https://doi.org/10.1093/nargab/lqaf182
```

The results in this paper can be reproduced by using the code [here](https://github.com/ynishimuraLv/CORGIAS_data.git)

## Contact

Yuki Nishimura (The University of Tokyo) yuki-nishimura@g.ecc.u-tokyo.ac.jp