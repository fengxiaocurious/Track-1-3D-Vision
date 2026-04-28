# Reference Baseline

From-scratch **PointNet++ (SSG)** classifier in plain PyTorch (FPS,
ball-query and grouping are implemented as ordinary tensor ops in
`pointnet2.py`; no external point-cloud libraries). 1,472,360 trainable
parameters. A vanilla PointNet implementation is also included as
`pointnet.py`.

## Files

| File             | Purpose                                                       |
|------------------|---------------------------------------------------------------|
| `pointnet2.py`   | The model.                                                    |
| `pointnet.py`    | Vanilla PointNet (alternative).                               |
| `train.py`       | Training loop. `--model {pointnet, pointnet2}`.               |
| `infer.py`       | Loads the checkpoint, writes `submission.csv`.                |
| `submission.csv` | Baseline predictions on the test set, accuracy 0.8660.        |

## Reproducing the baseline

```
python train.py --epochs 60 --batch 32 --model pointnet2
python infer.py
```
