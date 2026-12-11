
import argparse
import cv2
import numpy as np
import os
import torch
import tqdm
from detectron2.data.detection_utils import read_image
import time

def featuremap_2_heatmap(feature_map):
    assert isinstance(feature_map, torch.Tensor)
    
    # 1*256*200*256 # feat的维度要求，四维
    feature_map = feature_map.detach()
 
    # 1*256*200*256->1*200*256
    heatmap = feature_map[:,0,:,:]*0
    for c in range(feature_map.shape[1]):
        heatmap+=feature_map[:,c,:,:]
    heatmap = heatmap.cpu().numpy()
    heatmap = np.mean(heatmap, axis=0)
 
    heatmap = np.maximum(heatmap, 0)
    heatmap /= np.max(heatmap)
 
    return heatmap
 
def draw_feature_map(predictions, input_im, save_dir):
    height = input_im[0].get("height", 800)
    width = input_im[0].get("width", 800)  #原图尺寸
    i=0
    for idx, featuremap in list(enumerate(predictions.values())):
        # if idx == 4:
        #     break
        heatmap = featuremap_2_heatmap(featuremap)
        # 200*256->512*640
        heatmap = cv2.resize(heatmap, ( width, height))  # 将热力图的
        # 大小调整为与原始图像相同         
        heatmap = np.uint8(255 * heatmap)  # 将热力图转换为RGB格式
        # 512*640*3
        heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)  
        
        original_img = cv2.imread(input_im[0]["file_name"])
        # 将热力图应用于原始图像       
        superimposed_img = heatmap * 0.7 + 0.3*original_img  # 热力图强度因子，修改参数，

        cv2.imwrite(os.path.join(save_dir,input_im[0]["file_name"].split("/")[-1].split(".")[0]+'_'+str(idx)+'.jpg'), superimposed_img)  # 将图像保存                    
