# HSTNet: A Hybrid Spatial–Channel Sparse Transformer Network for Infrared Small Target Detection

## 1. Environment Setup

Run the following commands from the repository root. The example uses PyTorch 2.8.0 with CUDA 12.8.

```bash
conda create -n hstnet python=3.10 -y
conda activate hstnet
pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt
```

For other CUDA versions, install the corresponding build from the [PyTorch installation guide](https://pytorch.org/get-started/previous-versions/).

## 2. Dataset Preparation

Organize the datasets as follows:

```text
datasets/
├── IRSTD-1K/
│   ├── images/
│   │   ├── XDU0.png
│   │   └── ...
│   ├── masks/
│   │   ├── XDU0.png
│   │   └── ...
│   └── img_idx/
│       ├── train.txt
│       └── test.txt
├── NUAA-SIRST/
│   ├── images/
│   ├── masks/
│   └── img_idx/
│       ├── train.txt
│       └── test.txt
└── IRSTD-Large/
    ├── images/
    ├── masks/
    └── img_idx/
        ├── train.txt
        └── test.txt
```

Each split file contains one image name per line, with or without the extension. Images and masks must have matching filenames, apart from their extensions. Masks should use 0/1 or 0/255 values.

For access to the **IRSTD-Large** dataset, please contact me. The dataset is available for non-commercial research only. **Commercial use is prohibited.**

## 3. Training

Train on **IRSTD-1K**:

```bash
python main.py \
  --dataset-dir datasets/IRSTD-1K \
  --mode train \
  --device cuda \
  --batch-size 32 \
  --epochs 400 \
  --lr 0.05 \
  --crop-size 256 \
  --num-workers 4
```

Train on **NUAA-SIRST** or **IRSTD-Large** with the same default settings:

```bash
python main.py --dataset-dir datasets/NUAA-SIRST --device cuda
python main.py --dataset-dir datasets/IRSTD-Large --device cuda
```

Training uses Adagrad with cosine annealing to a minimum learning rate of `1e-5`, SLJ loss, and FP32. Adjust `--batch-size` according to the available GPU memory. Set `--num-workers 0` for single-process data loading.

Weights and training logs are saved to `weight/HSTNet-<timestamp>/`. Use `--output-dir` to change the output directory.

## 4. Resume Training

```bash
python main.py \
  --dataset-dir datasets/IRSTD-1K \
  --device cuda \
  --epochs 400 \
  --resume weight/HSTNet-RUN/checkpoint.pkl
```

Replace `HSTNet-RUN` with the training run folder. Use the same settings as the original run; `--epochs` is the total number of training epochs.

## Acknowledgments

* The training pipeline and repository organization are adapted from [MSHNet](https://github.com/BIT-RuiLiu/MSHNet). We thank the authors for sharing their code.
* The model implementation draws on [SCTransNet](https://github.com/xdFai/SCTransNet). We thank Shuai Yuan and the other authors for sharing their code.

## Citation

If you find this project helpful, please give us a star. If HSTNet contributes to your research, please consider citing our paper. Thank you!

```bibtex
@article{li2025hstnet,
  title={{HSTNet}: A Hybrid Spatial-Channel Sparse Transformer Network for Infrared Small Target Detection},
  author={Li, Ke and Wang, Yining and Han, Fujun and Wang, Hu and Xiong, Zige and Tian, Yan},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  year={2025},
  publisher={IEEE}
}
```
