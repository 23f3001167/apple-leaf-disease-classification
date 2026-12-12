# Dataset setup

Apple Leaf Disease Dataset: 1,730 RGB images (516 healthy, 622 rust, 592 scab).

Download from [Kaggle](https://www.kaggle.com/datasets/nirmalsankalana/apple-leaf-disease-dataset) or the original [Google Drive mirror](https://drive.google.com/drive/folders/1qoqluTfmpJTcow3T7woHLH_2PmRoSOCa?usp=drive_link). Check the original dataset terms before redistribution. Mirror access has not been verified.

Extract the images into:

```text
data/Dataset/
├── healthy/
├── rust/
└── scab/
```

The notebook uses 224 × 224 RGB inputs, batch size 32, seed 42 and stratified 70/15/15 splits. Data is not bundled.
