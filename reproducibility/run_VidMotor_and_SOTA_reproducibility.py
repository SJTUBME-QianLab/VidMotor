import subprocess
import os


example_datasets = ['SSBD-Line-Gait']

# Set the GPU ID for running experiments
device = 0

# Remove existing results file to start fresh
# If the results Excel file exists, delete it to avoid overwriting issues
save_path = './results/reproduce_VidMotor_and_SOTA_results.xlsx'
if os.path.exists(save_path):
    os.remove(save_path)

# Loop over each dataset
for dataset in example_datasets:
    print(f'\nDataset: {dataset}')
    # Run VidMotor experiments with specific pretrained model and config
    cmd = ('python reproducibility/main_VidMotor_ST-GCN_reproducibility.py '
            '--config VidMotor/config/Finetune_ST-GCN/%s.yaml --model-pretrain VidMotor/pretrain-ST-GCN.pt --save-path %s --device %s'
            % (dataset, save_path, str(device)))
    result = subprocess.run(cmd, shell=True)