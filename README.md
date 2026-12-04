# PUSL3123 Assessment 1 (W1) - CIFAR-10

PyTorch notebooks and saved outputs for the Week 1 CIFAR-10 image classification exercises.

## What's in here

The folder contains four self-contained notebooks covering the four exercises:

- Exercise_1_MLP.ipynb: Baseline 3-layer MLP (3072 -> 512 -> 256 -> 10, 1,707,274 parameters). Flattening the 32x32 RGB images straight into a vector limits it to 51.43% test accuracy while hitting 81.59% on training (a 30.16 pp gap).
- Exercise_2_CNN.ipynb: A small CNN with two 3x3 conv layers (32 and 64 channels), 2x2 max pooling, and a single linear classifier head (60,362 parameters). Test accuracy improves to 69.27% and includes a direct comparison table and bar charts against the Exercise 1 MLP baseline.
- Exercise_3_Regularisation.ipynb: Tests dropout (p=0.5 before the linear layer) and data augmentation (random horizontal flips, 10-degree rotations, and random crops with 4px padding) separately on the baseline CNN. Dropout lifts test accuracy to 74.99% and data augmentation reaches 73.96% while narrowing the train-test gap from 23.01 pp to 2.09 pp.
- Exercise_4_Width_Depth.ipynb: Evaluates capacity scaling on the validation split over 20 epochs, comparing three conv channel widths (16/32, 32/64, 64/128) and three conv depths (1, 2, and 3 layers at 32 channels).

All training logs, summary tables, and figures are rendered inline inside each notebook so running them does not clutter the project folder with extra CSV, PNG, or checkpoint files.

## Setup and running

Install the required packages first:

    pip install -r requirements.txt

Notes before running:

- Open this folder in VS Code or launch Jupyter inside it and run any notebook top-to-bottom (Exercise_1_MLP.ipynb through Exercise_4_Width_Depth.ipynb).
- On the first run, torchvision automatically downloads and caches CIFAR-10 in the system temporary directory (tempfile.gettempdir()), keeping the project directory clean.
- Every notebook uses SEED = 42 with deterministic PyTorch/cuDNN flags (CUBLAS_WORKSPACE_CONFIG=:4096:8, cudnn.deterministic = True, cudnn.benchmark = False, use_deterministic_algorithms(True)`) for a reproducible 45,000 / 5,000 train-validation split (with the 10,000 test images kept separate) and trains for 20 epochs using Adam (lr=0.001), Cross-Entropy loss, and batch size 64.

## Contributors

Completed as a 4-member group submission for PUSL3123: AI and Machine Learning (BSc (Hons) in Software Engineering), with a 25% share each:

- **Don Kahawita (10965410)**
  - Implementation & Experiments: Exercise 1 MLP setup, dataset pipeline, SEED=42 split, and baseline evaluation.
  - Analysis & Report Writing: Exercise 1 curve analysis, report compilation, and submission packaging.
- **Ambalangoda Silva (10965566)**
  - Implementation & Experiments: Exercise 2 CNN architecture, parameter count comparison, and test evaluation.
  - Analysis & Report Writing: MLP vs CNN performance analysis, Table 2 formatting, and Exercise 2 section.
- **Balasuriya Chathushi (10965344)**
  - Implementation & Experiments: Exercise 3 Dropout (p=0.5) and Data Augmentation runs with eval-mode logging.
  - Analysis & Report Writing: Regularisation learning-curve evaluation, Table 3 gap analysis, and Exercise 3 write-up.
- **Pathirana Pathirana (10967187)**
  - Implementation & Experiments: Exercise 4 WidthCNN and DepthCNN scaling experiments and validation evaluation.
  - Analysis & Report Writing: Complexity vs overfitting analysis, Table 4, Discussion, Conclusion, and References.