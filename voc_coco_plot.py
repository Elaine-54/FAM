import pickle
import torch
import torch.nn.functional as F
import numpy as np
import argparse
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use('AGG')
import matplotlib.pyplot as plt
from metric_utils import *
from scipy.special import expit
recall_level_default = 0.95

parser = argparse.ArgumentParser(description='Evaluates an OOD Detector',
                                 formatter_class=argparse.ArgumentDefaultsHelpFormatter)
parser.add_argument('--energy', type=int, default=1, help='noise for Odin')
parser.add_argument('--score', type=str, default='energy', help='noise for Odin')

parser.add_argument('--T', default=1., type=float, help='temperature: energy|Odin')
parser.add_argument('--thres', default='' , type=float)
parser.add_argument('--name', default="fam", type=str)
parser.add_argument('--seed', default='0', type=str)
parser.add_argument('--model', default='oe', type=str) 
parser.add_argument('--ood-dataset', default='openimages_ood_val', type=str)# openimages_ood_val coco_ood_val
args = parser.parse_args()



concat = lambda x: np.concatenate(x, axis=0)
to_np = lambda x: x.data.cpu().numpy()



# ID data
id_data = pickle.load(open('/home/lyz/FAM/detection/data/VOC-Detection/' + args.model + '/'+args.name+'/random_seed'+'_' +str(args.seed) + +'/inference/voc_custom_val/standard_nms/corruption_level_0/probabilistic_scoring_res_odd_'+str(args.thres)+'.pkl', 'rb'))
id_data_inter_feat = id_data['inter_feat']
del id_data
ood_data = pickle.load(open('/home/lyz/FAM/detection/data/VOC-Detection/' + args.model + '/'+args.name+'/random_seed' +'_'+str(args.seed) + '/inference/'+ args.ood_dataset + '/standard_nms/corruption_level_0/probabilistic_scoring_res_odd_'+str(args.thres)+'.pkl', 'rb'))
ood_data_inter_feat = ood_data['inter_feat']


del ood_data
id = 0
T = 1
id_score = []
ood_score = []


# assert len(id_data['inter_feat'][0]) == 21# + 1024
if args.score == 'energy':
    id_ =  torch.stack(id_data_inter_feat)[:, :-1] / args.T
    id_score = -args.T * torch.logsumexp(id_, dim=1).cpu().data.numpy()
    # id_score = expit(-id_energy_score)
    
    ood_ = torch.stack(ood_data_inter_feat)[:, :-1] / args.T
    ood_score = -args.T * torch.logsumexp(ood_, dim=1).cpu().data.numpy() 
   
   
    
elif args.score == 'mcm':
    import clip
    model, preprocess = clip.load("RN50")
    model.cuda()
    CLASSNAMES = ["person", "bird", "cat", "cow", "dog", "horse", "sheep",
               "airplane", "bicycle", "boat", "bus", "car", "motorcycle",
               "train", "bottle", "chair", "dining table", "potted plant",
               "sofa", "television"] 
    texts = [f"a photo of a {c}" for c in CLASSNAMES]
    tokenized = clip.tokenize(texts).cuda()
    with torch.no_grad():
        text_feat = model.encode_text(tokenized) 
        text_feat = F.normalize(text_feat, dim=1).float() 
    
    id_box_feat =  torch.stack(id_data['visual_embedding']) 
    id_box_feat = F.normalize(id_box_feat, dim=1)
    id_smax = (id_box_feat @ text_feat.T )
    id_score = -torch.max(id_smax, dim=1).values.cpu().data.numpy()
    # id_score = -np.max(id_smax,axis=1)
    
    ood_box_feat = torch.stack(ood_data['visual_embedding'])
    ood_box_feat = F.normalize(ood_box_feat, dim=1)
    ood_smax = (ood_box_feat @ text_feat.T )
    ood_score = -torch.max(ood_smax, dim=1).values.cpu().data.numpy()
    # ood_score = -np.max(ood_smax,axis=1)

else:  #msp
    id_score = np.max(F.softmax(torch.stack(id_data_inter_feat)[:, :-1], dim=1).cpu().data.numpy(), axis=1)
    ood_score = np.max(F.softmax(torch.stack(ood_data_inter_feat)[:, :-1], dim=1).cpu().data.numpy(), axis=1)

###########
########
print(len(id_score))
print(len(ood_score))

measures = get_measures(id_score,ood_score, plot=True)

if args.energy:
    print_measures(measures[0], measures[1], measures[2], 'energy')
else:
    print_measures(measures[0], measures[1], measures[2], 'msp')

