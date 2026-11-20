# Miscellaneous scripts for image analysis, geometry processing, and data analysis

## Geometry processing & data analysis

The following scripts run in the environment defined under `environments/2025-shape-analysis`.

### Generate approximations and compute curvatures

Run the following, after updating the config file `data/input/configs/reconstruct.conf`:

```bash
geometry_processing/pipelines/run_approximate_nucleus_surface.sh
```
In the configuration file, `NUCLEI_BASE_DIR` is the path to a folder containing the unzipped `REP1`, `REP2`, and `REP3` directories. These can be downloaded from https://doi.org/10.18710/CIOCV3.

### Generate projections

To run this step, you will need preprocessed files matching the pattern `REP*_mesh_curvature_pillar_triplets.csv`, which can be found in `data/processed/curvatures/REP*`.  All paths should be absolute. The first column contains the path to each `REP*` mesh, the second column  contains the path to its curvature file, and the third column contains the  path to its pillar-coordinates file.

Example use:
```bash
python geometry_processing/pipelines/run_pillar_vs_interpillar_curvature_projections_from_csv.py \
--csv data/processed/curvatures/REP1/REP1_mesh_curvature_pillar_triplets.csv \
--out-dir data/processed/curvatures/REP1
```

### Quantify proximity (and generating classification vector)

To convert pillar coordinate files from .npz to .xyz, run the following (after updating REP number, time and pillar
height) in both `--coords-root` and `--recon-root`:

```bash
python geometry_processing/pipelines/convert_npy_to_xyz.py \
--coords-root path_to_REP1/coordinate_files/pillars/6h/1000nm \
--recon-root data/processed/SoRa_HeLa_6h_24h/REP1/pillars/6h/1000nm
```

To study the proximity of pillars to nuclei, run the following (after updating REP number in `--csv` and `--out-dir`):

```bash
python python geometry_processing/pipelines/run_quantify_pillar_nucleus_proximity_from_csv.py  \
--csv data/processed/curvatures/REP1/REP1_mesh_curvature_pillar_triplets.csv  \
--threshold 0.5 \
--out-dir data/processed/classification/REP1
```

### Data analysis

Assuming you have the data in the `data` folder, you can run the following:

```bash
python analysis/pipelines/analyse_pillar_effects_on_nuclear_meshes.py
```

Otherwise, two flags are available: `--distances` and `--classifications`.

To study descriptors, run:

```bash
python analysis/pipelines/analyse_global_descriptors.py --what nuclei
```

The `--what` flag can be either `nuclei` or `condensates`.
