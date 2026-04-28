# Track 1: 3D Point Cloud Classification

See `ECE364_Project_T1_SP26.pdf` for the full project specification.

## Layout

```
data_cls/
    train/<class>/<idx>.npy        25,086 corrupted, labelled
    val/<class>/<idx>.npy           4,434 corrupted, labelled
    test/<id>.npy                   7,404 corrupted, anonymised, no labels
    shape_names.txt
    stats.json
    submission_template.csv

baseline/
    pointnet2.py                    from-scratch PointNet++ (1.47M params)
    train.py / infer.py             baseline training and inference
    submission.csv                  baseline test predictions, acc 0.8660
    README.md
```

## Running the baseline

```
cd baseline/
python train.py --epochs 60 --batch 32 --model pointnet2
python infer.py
```
