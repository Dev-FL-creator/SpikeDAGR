## Overview

Our network combines a CNN-based RGB backbone and an SNN-based event backbone through spike-driven cross-attention for object detection in challenging driving scenarios.

![Network Architecture](assets/OverallNetwork.png)

## Installation
First, download the github repository and its dependencies
```bash
WORK_DIR=/path/to/work/directory/
cd $WORK_DIR
git clone git@github.com:Dev-FL-creator/SpikeDAGR.git
SPIKEDAGR_DIR=$WORK_DIR/SpikeDAGR

cd $SPIKEDAGR_DIR 

```
Then start by installing the main libraries. Make sure Anaconda (or better Mamba), PyTorch, and CUDA is installed. 
```bash
cd $SPIKEDAGR_DIR
conda create -y -n spikedagr  python=3.8 
conda activate spikedagr 
conda install -y setuptools==69.5.1 mkl==2024.0 pytorch==1.11.0 torchvision==0.12.0 torchaudio==0.11.0 cudatoolkit=11.3 -c pytorch
```
Then install the pytorch-geometric libraries. This may take a while.
```bash
bash install_env.sh
```
The above bash file will figure out the CUDA and Torch version, and install the appropriate pytorch-geometric packages.
Then, download and install additional dependencies locally 
```bash
bash download_and_install_dependencies.sh
conda install -y h5py blosc-hdf5-plugin
```
Finally, install the repository as a local Python package:
```bash
pip install -e .
```

**Note**: You can refer to `requirements.txt` for a complete list of package versions used in the development environment.

## Run Example
After installing, you can download a data fragment, and checkpoint with 
```bash
bash download_example_data.sh
```
This will download a checkpoint and data fragment of DSEC-Detection on which you can test the code. 
Once downloaded, run the following command
```bash 
LOG_DIR=/path/to/log
DEVICE=1
CUDA_VISIBLE_DEVICES=$DEVICE python scripts/run_test_interframe.py --config config/dagr-s-dsec.yaml \
                                                                   --use_image \
                                                                   --img_net resnet50 \
                                                                   --checkpoint data/dagr_s_50.pth \
                                                                   --batch_size 8 \
                                                                   --dataset_directory data/DSEC_fragment \
                                                                   --no_eval \                                                        
                                                                   --output_directory $LOG_DIR
```
note the wandb directory as `$WANDB_DIR` and then visualize the detections with 
```bash
python scripts/visualize_detections.py --detections_folder $LOG_DIR/$WANDB_DIR \
                                       --dataset_directory data/DSEC_fragment/test \
                                       --vis_time_step_us 1000 \ 
                                       --event_time_window_us 5000 \
                                       --sequence zurich_city_13_b
```

## Test on DSEC
Start by downloading the DSEC dataset and the additional labelled data introduced in this work. 
To do so, follow [these instructions](https://github.com/uzh-rpg/dsec-det?tab=readme-ov-file#download-dsec). They are based on the scripts 
of [dsec-det](https://github.com/uzh-rpg/dsec-det), which can be found in `libs/dsec-det/scripts`.
To continue, complete sections [Download DSEC](https://github.com/uzh-rpg/dsec-det?tab=readme-ov-file#download-dsec) until [Test Alignment](https://github.com/uzh-rpg/dsec-det?tab=readme-ov-file#test-alignment). 
If you already downloaded DSEC, make sure `$DSEC_ROOT` points to it, and instead start at section [Download DSEC-extra
](https://github.com/uzh-rpg/dsec-det?tab=readme-ov-file#download-dsec-extra).  

After downloading all the data, change back to $SPIKEDAGR_DIR, and start by downsampling the events 
```bash
cd $SPIKEDAGR_DIR
bash scripts/downsample_all_events.sh $DSEC_ROOT
```

### Running Evaluation

**Important**: Before running any training or testing scripts, you need to configure the path variables in the shell scripts:
- `OUTPUT_DIR` — set to your desired output directory for logs and checkpoints (e.g., `/path/to/logs`)
- `DATASET_DIR` — set to your DSEC dataset root directory (e.g., `$DSEC_ROOT` or `/path/to/DSEC`)

These variables are defined at the top of each script in the `scripts/` folder and must be updated to match your local setup.

This repository provides three evaluation script variants matching the training variants below:

- `scripts/run_test_dsec_snn_v3_2branch_enhance.sh` — evaluation for the two-branch fusion model with feature enhancement.
- `scripts/run_test_dsec_snn_v3_2branch.sh` — evaluation for the two-branch fusion model without feature enhancement.
- `scripts/run_test_dsec_snn_v3.sh` — evaluation for the single-branch model without feature enhancement.

After configuring `OUTPUT_DIR` and `DATASET_DIR` in the script, run:
```bash
bash scripts/run_test_dsec_snn_v3_2branch_enhance.sh
```

Or run the Python scripts directly with custom arguments:
```bash
LOG_DIR=/path/to/log
DEVICE=0
CUDA_VISIBLE_DEVICES=$DEVICE python scripts/test_dsec_snn_v3_2branch_enhance.py \
    --config config/dagr-s-dsec.yaml \
    --use_image \
    --img_net resnet50 \
    --checkpoint path/to/checkpoint.pth \
    --batch_size 8 \
    --dataset_directory /path/to/DSEC \
    --output_directory $LOG_DIR
```

For interframe detection performance evaluation:
```bash
bash scripts/run_test_dsec_snn_v3_2branch_enhance_interframe.sh
```

Or customize directly:
```bash
LOG_DIR=/path/to/log
DEVICE=0
CUDA_VISIBLE_DEVICES=$DEVICE python scripts/test_dsec_snn_v3_2branch_enhance_interframe.py \
    --config config/dagr-s-dsec.yaml \
    --use_image \
    --img_net resnet50 \
    --checkpoint path/to/checkpoint.pth \
    --batch_size 8 \
    --dataset_directory /path/to/DSEC \
    --output_directory $LOG_DIR \
    --num_interframe_steps 10
```

To visualize the detections, use the following script: 
```bash
python scripts/visualize_detections.py --detections_folder $LOG_DIR/$WANDB_DIR \
                                       --dataset_directory $DSEC_ROOT/test/ \
                                       --vis_time_step_us 1000 \ 
                                       --event_time_window_us 5000 \
                                       --sequence zurich_city_13_b
                                       
```
This will start a visualization window showing the detections over a given sequence. If you want to save the detections 
to a video, use the `--write_to_output` flag, which will create a video in the folder `$LOG_DIR/$WANDB_DIR/visualization}`.

### Sample Detection Results

Below are example detection results on DSEC test sequences:

<table>
  <tr>
    <td><img src="assets/zurich_city_13_b.gif" width="400"/><br/><center>zurich_city_13_b</center></td>
    <td><img src="assets/zurich_city_14_b.gif" width="400"/><br/><center>zurich_city_14_b</center></td>
  </tr>
  <tr>
    <td><img src="assets/zurich_city_14_c.gif" width="400"/><br/><center>zurich_city_14_c</center></td>
    <td><img src="assets/zurich_city_15_a.gif" width="400"/><br/><center>zurich_city_15_a</center></td>
  </tr>
</table>  

## Training 
To train on DSEC, make a symlink to the data directory via 
```bash
ln -s $DSEC_ROOT $SPIKEDAGR_DIR/data/dsec 
```

This repository provides three dedicated training scripts for the SNN variants used in this work (located in `scripts/`):

**Note**: Before running these shell scripts, open the script file and configure:
- `OUTPUT_DIR` — set to your desired output directory for logs and checkpoints (e.g., `/path/to/logs`)
- `DATASET_DIR` — set to your DSEC dataset root directory (e.g., `$DSEC_ROOT` or `/path/to/DSEC`)

Available training scripts:

- `scripts/run_train_dsec_snn_v3_fusion_2branch_enhance.sh` — train two-branch fusion model with feature enhancement.
- `scripts/run_train_dsec_snn_v3_fusion_2branch.sh` — train two-branch fusion model without feature enhancement.
- `scripts/run_train_dsec_snn_v3.sh` — train single-branch model without feature enhancement.

After configuring the paths in the scripts, run training with:
```bash
bash scripts/run_train_dsec_snn_v3_fusion_2branch_enhance.sh
```

Or customize parameters directly:
```bash
LOG_DIR=/path/to/logs
CUDA_VISIBLE_DEVICES=0 python scripts/train_dsec_snn_v3_2branch_enhance.py \
    --config config/dagr-s-dsec.yaml \
    --exp_name dsec_fusion_enhance \
    --dataset_directory /path/to/DSEC \
    --output_directory $LOG_DIR \
    --use_image --img_net resnet50 --batch_size 16
```

To train the other variants, use `run_train_dsec_snn_v3_fusion_2branch.sh` or `run_train_dsec_snn_v3.sh`.

## Reproducing Paper Figures

This repository includes visualization scripts to reproduce figures from the paper:

### Spike Cross-Attention Visualization
To generate the spike-driven cross-attention comparison figure:
```bash
python scripts/draw/drawspikecrossattention.py
```
This script visualizes the differences between standard cross-attention and spike-driven cross-attention mechanisms, including attention collapse analysis under different noise levels.

### Voxel Spike Visualization
To generate the event voxel to spike conversion figure:
```bash
python scripts/draw/drawvoxelspike.py
```
This script demonstrates the conversion process from continuous event voxel representations to spike-based representations.

The generated plots correspond to the figures presented in the paper.
