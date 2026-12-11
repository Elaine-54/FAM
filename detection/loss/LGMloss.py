import torch.nn as nn
import torch.nn.functional as F
import torch
import math

class LGMLossFirstPart(nn.Module):
    """This part replaces the model classifier output layer nn.Linear()"""
    def __init__(self, num_features, num_classes, temperature=1.0):
        super(LGMLossFirstPart, self).__init__()
        self.num_features = num_features
        self.num_classes = num_classes
        self.temperature = temperature        
        self.means = nn.Parameter(torch.randn(self.num_classes, self.num_features ))#[10,768]
        # nn.init.xavier_uniform_(self.means)
        nn.init.kaiming_normal_(self.means)

    def forward(self, features):
        
        
        XY = torch.matmul(features, torch.transpose(self.means, 0, 1))
        XX = torch.sum(features ** 2, dim=1, keepdim=True)
        YY = torch.sum(torch.transpose(self.means, 0, 1)**2, dim=0, keepdim=True)
        neg_sqr_dist = -0.5 * (XX - 2.0 * XY + YY)  #-dk

        
        logits = neg_sqr_dist #【256，10】
        # The temperature may be calibrated after training to improve uncertainty estimation.
        return logits / self.temperature, self.means


class LGMLossSecondPart(nn.Module):
    """This part replaces the nn.CrossEntropyLoss()"""
    def __init__(self, alpha=0.3, lambda_=0.1 ):
        super(LGMLossSecondPart, self).__init__()
        self.alpha = alpha
        self.lambda_ = lambda_ 
    def forward(self, logits, targets,feat,means,device):
        batch_size = logits.size()[0]
        num_classes = logits.size()[1]
        distances =  logits
   
        
        if torch.cuda.is_available():
            if len(targets.shape)==1:
                labels_reshped = targets.view(targets.size()[0], -1)
                ALPHA = torch.zeros(batch_size, num_classes).to(device).scatter_(1, labels_reshped, self.alpha)
                K = ALPHA + torch.ones([batch_size, num_classes]).to(device)
                logits_with_margin = torch.mul(distances, K)
                means_batch = torch.index_select(means, dim=0, index=targets)
                likelihood_reg_loss = self.lambda_ * (torch.sum((feat - means_batch)**2) / 2) * (1. / batch_size)
        
            else:
                # target_list_OOD = torch.Tensor([item.cpu().detach().numpy() for item in targets]).cuda().to(torch.int64)
                y = torch.ones(targets.shape).cuda()
                targets_ = torch.where(targets > 0,  y, targets).to(torch.int64) * self.alpha
                K = targets_ + torch.ones(distances.shape).cuda()
                logits_with_margin = torch.mul(distances, K)
              
                likelihood_reg_loss = 0
                for i in range(logits.size(0)):
                    # index = torch.nonzero(targets[i,:])
                    # means_batch = torch.index_select(means, dim=0, index = torch.nonzero(targets[i,:]).squeeze())
                    means_batch = torch.index_select(means, dim=0, index = torch.nonzero(targets[i,:]==0).squeeze())
                    if means_batch.size(0) == 0:
                        continue
                    k = torch.sum(((feat[i,:] - means_batch)**2).sum(dim=-1)/2)
                    likelihood_reg_loss += self.lambda_ * k * (1. / batch_size)
                    
        return  logits_with_margin, likelihood_reg_loss
