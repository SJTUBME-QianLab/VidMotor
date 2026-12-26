# VidMotor

This repository provides the official implementation of the published paper:

**A video-based motor function foundation model for widely available medical assessment**

*Nature Biomedical Engineering* (2027)

# Table of Contents

- [System Requirements and Installation](#system-requirements-and-installation)
- [Recommended Workflow for Task-specific Fine-tuning](#recommended-workflow-for-task-specific-fine-tuning)
- [Dataset Preparation (MedMOT-40K)](#dataset-preparation-medmot-40k)
- [VidMotor Pretraining](#vidmotor-pretraining)
- [VidMotor Fine-tuning](#vidmotor-fine-tuning)
  - [1) Direct fine-tuning](#1-direct-fine-tuning)
  - [2) Fine-tuning in data-scarce scenarios](#2-fine-tuning-in-data-scarce-scenarios)
  - [3) Measuring inference time](#3-measuring-inference-time)
- [VidMotor's Generality across Other Alternative Backbone Architectures](#vidmotors-generality-across-other-alternative-backbone-architectures)
- [Comparative Approaches](#comparative-approaches)
- [Reproducibility](#reproducibility)
- [Figures](#figures)


# System Requirements and Installation

- **Hardware requirements:** VidMotor was implemented on NVIDIA GeForce RTX 3090 Ti GPUs (24 GB memory) and has also been tested on NVIDIA GeForce RTX 4090 and RTX 2080 Ti GPUs.

- **Operating system requirements:** The code has been tested on the system of Linux (Ubuntu 20.04).

- **Dependencies:** VidMotor was developed using **Python 3.10.13** and **PyTorch 2.0.1 with CUDA 11.8**.

- **Environment setup:** You can easily reproduce the environment using Conda:
  ```shell
  conda env create -f environment.yaml
  conda activate pytorch
  ```


# Recommended Workflow for Task-specific Fine-tuning

The repository includes [`example_script.py`](example_script.py), an example for downstream fine-tuning with the default VidMotor backbone. It uses the `SPHERE-Stair-Gait` task as a concrete example and is intended to be adapted to a user's own dataset quickly.

## What the example does

The script demonstrates the complete workflow:

1. Loads the pretrained model weights.
2. Loads and preprocesses a downstream dataset.
3. Performs a subject-wise data split.
4. Conducts a grid search over recommended configurations.
5. Selects the best model.
6. Reports `Accuracy`, `Balanced Accuracy`, `F1 Score`, and `AUROC`.


## Before running

Install the dependencies described in `environment.yaml`.
The pretrained checkpoint is `./VidMotor/pretrain-ST-GCN.pt`.
The default data file is `./data/Example/data_and_label_SPHERE-Stair-Gait.pkl`.

The feeder expects a pickle dictionary whose keys are sample names and whose values contain at least:
```python
{
    <sample name>: 
    {
        "data": <skeleton sequence>,
        "class_label": <integer class label>
    }, ...
}
```

Labels should be integer class IDs from `0` to `num_class - 1`. The example expects sample names beginning with a subject ID followed by an underscore, for example `subject01_trial01_...`; this is how it prevents samples from the same subject entering both splits.

## Run the example

```bash
python example_script.py --device 0
```
- Example output:
  
  ```textile
  ./example_results
  ├── <dataset_name>_grid_search.csv              # All grid trials and validation metrics
  ├── <dataset_name>_best_model.pt                # Selected model checkpoint
  └── <dataset_name>_best_model_results.json      # Selected hyperparameters and final metrics
  ```
# Dataset Preparation (MedMOT-40K)

To download our preprocessed structured datasets, access original data sources, or learn about our data preprocessing guideline, please refer to [README_data.md](data/README_data.md) in `./data`.

- Directory structure of `./data`:
  
  ```textile
  ./data
  ├── Pretrain          # Datasets for VidMotor pretraining
  │   ├── data_and_label_<dataset_name>.pkl
  │   └── ...
  ├── Finetune          # Datasets for VidMotor fine-tuning and validation
  │   ├── data_and_label_<dataset_name>.pkl
  │   └── ...
  ├── Preprocessing     # Preprocessing scripts for datasets
  │   ├── <dataset_name>.py
  │   └── ...
  ├── Example           # Example dataset
  │   └── data_and_label_<dataset_name>.pkl
  └── README_data.md    # Dataset access and processing guide
  ```

# VidMotor Pretraining

Main scripts are located in `./VidMotor`. Run:

```bash
python VidMotor/main_ST-GCN_pretrain.py --config VidMotor/config/Pretrain_ST-GCN/Pretrain.yaml \
                                        --work-dir ./results/VidMotor_pretrain \
                                        --device 0 1
```

> 💡Notes:
> 
> - Please carefully read [README_data.md](data/README_data.md) before running. Ensure that all datasets are properly stored in `./data/Pretrain`, except the 3D-Yoga, KIMORE, and UI-PRMD datasets, which require additional permission from their corresponding authors.
> - The above pretraining may require two GPUs to ensure efficient training.
> - **We provide the pretrained model weights, `pretrain-ST-GCN.pt`, in `./VidMotor`, which can be directly used for fine-tuning.**

- Example output:
  
  ```textile
  ./results/VidMotor_pretrain
  ├── config.yaml               # Configuration file
  ├── log.txt                   # Pretraining log
  └── epoch-<epoch_number>.pt   # Pretrained model weights
  ```

# VidMotor Fine-tuning

Pretrained weights and main scripts are located in `./VidMotor`. 

## 1) Direct fine-tuning

To fine-tune VidMotor on a specific dataset, run (example: SSBD-Line-Gait dataset):

```bash
python VidMotor/main_ST-GCN_finetune.py --config VidMotor/config/Finetune_ST-GCN/SSBD-Line-Gait.yaml \
                                        --work-dir ./results/VidMotor_finetune \
                                        --model-pretrain VidMotor/pretrain-ST-GCN.pt \
                                        --device 0
```

> 💡Notes:
> 
> - Please carefully read [README_data.md](data/README_data.md) before running. Ensure that the dataset is properly stored in `./data/Finetune`.
> - The fine-tuning only requires one GPU to ensure efficient training.
> - This direct fine-tuning supports tasks in abnormality recognition, clinical diagnosis and severity grading, and physical rehabilitation assessment.
> - The above is only for the SSBD-Line-Gait dataset example. To fine-tune on other datasets, modify the YAML configuration file in `./VidMotor/config/Finetune_ST-GCN`.

- Example output:
  
  ```textile
  <work_dir>/<dataset_name>
  ├── config.yaml                     # Configuration file
  ├── log.txt                         # Fine-tuning log
  ├── epoch-<epoch_number>.pt         # Fine-tuned model checkpoint
  └── epoch<epoch_number>_score.pkl   # Model prediction outputs
  ```

## 2) Fine-tuning in data-scarce scenarios

To fine-tune VidMotor on a specific dataset in data-scarce scenarios, run (example: SSBD-Line-Gait dataset with 10% training data for fine-tuning):

```bash
python VidMotor/main_ST-GCN_finetune_ratio.py --config VidMotor/config/Finetune_ST-GCN/SSBD-Line-Gait.yaml \
                                              --work-dir ./results/VidMotor_finetune \
                                              --model-pretrain VidMotor/pretrain-ST-GCN.pt \
                                              --train-ratio 0.1 \
                                              --device 0
```
- Example output: `<work_dir>/<dataset_name>_training-data0.1`, with a structure similar to that of direct fine-tuning.

## 3) Measuring inference time

To measure the per-sample inference time of VidMotor on a specific dataset, run (example: SSBD-Line-Gait dataset):

```bash
python VidMotor/main_ST-GCN_finetune_time.py --config VidMotor/config/Finetune_ST-GCN/SSBD-Line-Gait.yaml \
                                             --work-dir ./results/VidMotor_finetune \
                                             --model-pretrain VidMotor/pretrain-ST-GCN.pt \
                                             --device 0
```

- Example output:
  
  ```textile
  <work_dir>/<dataset_name>_inference-time
  ├── config.yaml                            # Configuration file
  ├── log.txt                                # Per-sample inference time log
  └── epoch-<epoch_number>.pt                # Fine-tuned model checkpoint
  ```

# VidMotor's Generality across Other Alternative Backbone Architectures

VidMotor supports other alternative backbone architecture options (ST-GCN architecture serving as the default backbone).

Example scripts for ST-GCN and CTR-GCN are located in `./VidMotor`. The pretrained weights can be downloaded at the following link, except for those corresponding to the ST-GCN architecture, which are already included in `./VidMotor`:

https://figshare.com/articles/dataset/VidMotor_data_and_model_resources/33965521

The downloaded weights should also be placed in `./VidMotor`.

| Backbone architecture |   Pretrained weights    |         Pretraining script         | Pretraining config directory  |                              Fine-tuning scripts                               | Fine-tuning config directory  |
|:---------------------:|:-----------------------:|:----------------------------------:|:-----------------------------:|:------------------------------------------------------------------------------:|:-----------------------------:|
|        ST-GCN         |   pretrain-ST-GCN.pt    |      main_ST-GCN_pretrain.py       |    config/Pretrain_ST-GCN/    |        main_ST-GCN_finetune.py        |    config/Finetune_ST-GCN/    |
|     CTR-GCN           | pretrain-CTR-GCN.pt     |      main_CTR-GCN_pretrain.py      |       config/Pretrain_CTR-GCN/       |       main_CTR-GCN_finetune.py       |   config/Finetune_CTR-GCN/    |


```bash
# Pretraining
python VidMotor/main_CTR-GCN_pretrain.py --config VidMotor/config/Pretrain_CTR-GCN/Pretrain.yaml --work-dir ./results/Backbone/CTR-GCN_pretrain --device 0 1 2
# Ensure the pretrained weights have been placed in `./VidMotor`.
# Fine-tuning on SSBD-Line-Gait dataset
python VidMotor/main_CTR-GCN_finetune.py --config VidMotor/config/Finetune_CTR-GCN/SSBD-Line-Gait.yaml --work-dir ./results/Backbone/CTR-GCN_finetune --model-pretrain VidMotor/pretrain-CTR-GCN.pt --device 0
```

Output structures are similar to those of VidMotor, as shown below:

- Pretraining output: `<work_dir>`.

- Fine-tuning example output: `<work_dir>/<dataset_name>`.



# Comparative Approaches

Please refer to [README_SOTA.md](SOTA/README_SOTA.md) in `./SOTA`.


# Reproducibility

To reproduce the reported performance results of VidMotor, run:

```bash
python reproducibility/run_VidMotor_and_SOTA_reproducibility.py
```

- Expected output: metrics saved to `./results/reproduce_VidMotor_and_SOTA_results.xlsx`.

# Figures

To reproduce the figures in our paper after appropriate transformations of the source data, run:
```bash
cd plot_figures
python Fig2.py 
python Fig3_4.py
python Fig5.py
python Fig6.py
```
- Expected output: generated figures saved to `./plot_figures/figures/examples`.
