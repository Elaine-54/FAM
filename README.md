# FAM


Implementation for FAM version1 (under review).

The codebase is heavily based on [VOS](https://github.com/deeplearning-wisc/vos), [ProbDet](https://github.com/asharakeh/probdet) and [Detectron2](https://github.com/facebookresearch/detectron2).
## Requirements
```
pip install -r requirements.txt
```
In addition, install detectron2 following [here](https://detectron2.readthedocs.io/en/latest/tutorials/install.html).

## Dataset Preparation

**PASCAL VOC**

Download the processed VOC 2007 and 2012 dataset 
**Auxiliary OOD Dataset**

Download the auxiliary OOD dataset. 

**OOD Validation Set**
Download our OOD Validation Set 


## Training and Envaluation

Firstly, enter the detection folder by running
```
cd detection
```

**with DFSA training**

Training
```
python train_net.py
    --dataset-dir path/to/datasets/VOC_0712_converted
    --oe-dataset-dir path/to/datasets/ImageNet1k_Val_OE 
    --config-file VOC-Detection/oe/fam.yaml
```

Envaluation
```
# evaluate ID dataset
python apply_net.py
       --dataset-dir path/to/datasets/VOCdatasets/VOC_0712_converted\
       --test-dataset voc_custom_val --config-file VOC-Detection/oe/fam.yaml
       --inference-config Inference/standard_nms.yaml --random-seed 0
       --image-corruption-level 0 --visualize 0

## evaluate openimages_ood
python apply_net.py
       --dataset-dir path/to/datasets/OpenImages/
       --test-dataset openimages_ood_val --config-file VOC-Detection/oe/fam.yaml
       --inference-config Inference/standard_nms.yaml --random-seed 0
       --image-corruption-level 0 --visualize 0
    
### evaluate coco_ood_val     
python apply_net.py
       --dataset-dir path/to/datasets/coco/
       --test-dataset coco_ood_val --config-file VOC-Detection/oe/fam.yaml
       --inference-config Inference/standard_nms.yaml --random-seed 0
       --image-corruption-level 0 --visualize 0

```

```
cd ..
python voc_coco_plot.py 
    --name fam.yaml 
    --ood-dataset coco_ood_val --model oe 
    --thres xxx --energy 1 --seed 0
```
Here the threshold is determined according to [ProbDet](https://github.com/asharakeh/probdet). It will be displayed in the screen as you finish evaluating on the in-distribution dataset.


## Envaluation with Pretrained Weights

In order to perform envaluation, we can do the following:
1. Download pretrained models and put them into wsoe/detection/data/checkpoints. The pretrained models can be downloaded from [fam](https://drive.google.com/drive/folders/1EWjAaJb1VuteJuppNLxfMx8MpbCz9m34?usp=drive_link).
2. Perform envaluation with these scripts:

    ```
    cd detection

    #envaluate ID dataset
    python apply_net.py
        --dataset-dir path/to/datasets/VOC_0712_converted\
        --test-dataset voc_custom_val --config-file VOC-Detection/oe/fam.yaml
        --inference-config Inference/standard_nms.yaml --random-seed 0
        --image-corruption-level 0 --visualize 0

    #evaluate coco_ood_val     
    python apply_net.py
        --dataset-dir path/to/datasets/coco/
        --test-dataset coco_ood_val --config-file VOC-Detection/oe/fam.yaml
        --inference-config Inference/standard_nms.yaml --random-seed 0
        --image-corruption-level 0 --visualize 0

    cd ..
    python voc_coco_plot.py 
        --name fam 
        --ood-dataset coco_ood_val --model oe 
        --thres xxx --energy 1 --seed 0
    ```


