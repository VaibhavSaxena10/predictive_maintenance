# Dataset: NASA C-MAPSS turbofan engine degradation

The raw data is not committed to this repository. Download it and place the
text files in this folder.

1. Download the **Turbofan Engine Degradation Simulation** dataset (C-MAPSS,
   entry 6) from the NASA Prognostics Center of Excellence data repository:
   <https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/>
   (direct link at the time of writing:
   <https://phm-datasets.s3.amazonaws.com/NASA/6.+Turbofan+Engine+Degradation+Simulation+Data+Set.zip>).
   It is also mirrored on Kaggle as "NASA CMAPSS". Entry 17 ("Degradation
   Simulation-2") is a different, newer dataset and is not used here.
2. Extract the archive and copy these files into `data/`:

```
data/
├── train_FD001.txt  test_FD001.txt  RUL_FD001.txt
├── train_FD002.txt  test_FD002.txt  RUL_FD002.txt
├── train_FD003.txt  test_FD003.txt  RUL_FD003.txt
└── train_FD004.txt  test_FD004.txt  RUL_FD004.txt
```

Each file is space-separated with 26 columns: engine id, cycle, three
operational settings and 21 sensor readings.

| Subset | Train engines | Test engines | Operating conditions | Fault modes |
|--------|---------------|--------------|----------------------|-------------|
| FD001  | 100           | 100          | 1                    | HPC degradation |
| FD002  | 260           | 259          | 6                    | HPC degradation |
| FD003  | 100           | 100          | 1                    | HPC + fan degradation |
| FD004  | 248           | 249          | 6                    | HPC + fan degradation |

Reference: A. Saxena, K. Goebel, D. Simon, N. Eklund, "Damage Propagation
Modeling for Aircraft Engine Run-to-Failure Simulation", PHM 2008.
