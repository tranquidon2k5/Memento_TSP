# TSP Synthetic Dataset

Generate examples:

```
python datasets/tsp/gen_synthetic.py --out data/tsp_uniform --n_list 100 --count 10 --dist uniform
python datasets/tsp/gen_synthetic.py --out data/tsp_cluster --n_list 200 1000 --count 10 --dist cluster --clusters 5
```

Outputs `.npy` instances with shape `(n, 2)` in [0,1]^2.



