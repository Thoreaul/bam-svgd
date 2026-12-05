# Data

Experiment 3 uses the Covertype dataset in LIBSVM format (binary labels, features scaled to [0, 1]):

```bash
python scripts/download_data.py
```

downloads `covtype.libsvm.binary.scale.bz2` (581,012 rows, 54 features) from the
[LIBSVM data repository](https://www.csie.ntu.edu.tw/~cjlin/libsvmtools/datasets/binary.html)
into this folder. The file is not tracked by git.
