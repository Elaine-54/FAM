
from .text_encoder import CLIPTextContextEncoder
from .backbone import CLIPResNetWithAttention
from .context_decoder import ContextDecoder

import torch
import torch.nn as nn
import torch.nn.functional as F

from detectron2.modeling import BACKBONE_REGISTRY, Backbone, ShapeSpec
from detectron2.modeling.backbone.fpn import FPN, LastLevelMaxPool

import clip

CLASSNAMES = ["person", "bird", "cat", "cow", "dog", "horse", "sheep",
               "airplane", "bicycle", "boat", "bus", "car", "motorcycle",
               "train", "bottle", "chair", "dining table", "potted plant",
               "sofa", "television"] 

__all__ = ["DenseClipRN50", "build_cliprn50_fpn_backbone",'build_cliprn50_backbone']
@BACKBONE_REGISTRY.register()
class DenseClipRN50(Backbone):
    # def __init__(self, cfg, context_length=5, tau=0.07, text_dim=512, token_embed_dim=512, ):
    def __init__(self, cfg, context_length=5, tau=0.07, text_dim=1024, token_embed_dim=512, ):
        super().__init__()
        self.cfg = cfg
        self.unfreeze = cfg.MODEL.BACKBONE.UNFREEZE 
        self.proj = nn.Linear(512,512)
        self.global_proj = nn.Linear(512,512)
        self.use_proj = cfg.MODEL.USE_PROJ 
        self._out_feature_channels = {'res2': 256, 'res3': 512, 'res4': 1024, 'res5': 2048+20}
        self._out_feature_strides = { 'res2': 4, 'res3': 8, 'res4': 16,  'res5': 32, }#
        self._out_features = ["res2", "res3", "res4", 'res5']#"p5",
        
        
        self.backbone = CLIPResNetWithAttention()
        self.text_encoder = CLIPTextContextEncoder(context_length=13,
                        embed_dim=1024,
                        # embed_dim=512,
                        transformer_width=512,
                        transformer_heads=8,
                        transformer_layers=12,)
        self.context_decoder = ContextDecoder(transformer_width=256,
                                            transformer_heads=4,
                                            transformer_layers=3,
                                            visual_dim=1024,
                                            # visual_dim=512,
                                            dropout=0.1,
                                            )
        self.context_length = context_length
        self.tau = tau
        
        self.texts = torch.cat([clip.tokenize(c, context_length=self.context_length) for c in CLASSNAMES])
        self.class_names = cfg.DATASETS.CLASSNAMES
        
        # learnable textual contexts
        context_length = self.text_encoder.context_length - self.context_length
        self.contexts = nn.Parameter(torch.randn(1, context_length, token_embed_dim))
        nn.init.trunc_normal_(self.contexts)
        self.gamma = nn.Parameter(torch.ones(text_dim) * 1e-4)

    def forward(self, image, dummy=False):
        x = self.backbone(image)
        text_features = self.compute_text_features(x, dummy=dummy)
        score_maps = self.compute_score_maps(x, text_features)
        x = list(x[:-1])
        x[3] = torch.cat([x[3], score_maps[3]], dim=1)
        return {"res2": x[0], "res3": x[1], "res4": x[2],"res5": x[3]}
    
    def compute_text_features(self, x, dummy=False):
        """compute text features to each of x
        Args:
            x ([list]): list of features from the backbone, 
                x[4] is the output of attentionpool2d
        """
        global_feat, visual_embeddings = x[4]

        B, C, H, W = visual_embeddings.shape
        self.B_ = B
        self.C_ = C
        self.W_ = W
        self.H_ = H
        visual_context = torch.cat([global_feat.reshape(B, C, 1), visual_embeddings.reshape(B, C, H*W)], dim=2).permute(0, 2, 1)  # B, N, C
        # text embeddings is (B, K, C)
        if dummy:
            text_embeddings = torch.randn(B, len(self.texts), C, device=global_feat.device)
        else:
            text_embeddings = self.text_encoder(self.texts.to(global_feat.device), self.contexts).expand(B, -1, -1)
            # text_embeddings_ori = text_embeddings
        text_diff = self.context_decoder(text_embeddings, visual_context)
        text_embeddings = text_embeddings + self.gamma * text_diff

        return text_embeddings  #, visual_context, text_embeddings_ori

    def compute_score_maps(self, x, text_features):
        # B, K, C
        _, visual_embeddings = x[4]
        text_features = F.normalize(text_features, dim=-1)
        visual_embeddings = F.normalize(visual_embeddings, dim=1)
        score_map3 = torch.einsum('bchw,bkc->bkhw', visual_embeddings, text_features) / self.tau
        # score_map0 = F.upsample(score_map3, x[0].shape[2:], mode='bilinear')
        score_map0 = F.interpolate(score_map3, size=x[0].shape[2:], mode='bilinear', align_corners=False)
        score_maps = [score_map0, None, None, score_map3]
        return score_maps

    def output_shape(self):

        return {
            name: ShapeSpec(
                channels=self._out_feature_channels[name], stride=self._out_feature_strides[name]
            )
            for name in self._out_features
        }

@BACKBONE_REGISTRY.register()
def build_cliprn50_backbone(cfg,):
    return DenseClipRN50(cfg)

@BACKBONE_REGISTRY.register()
def build_cliprn50_fpn_backbone(cfg, input_shape: ShapeSpec):
    bottom_up  = build_cliprn50_backbone(cfg)
    in_features = cfg.MODEL.FPN.IN_FEATURES
    out_channels = cfg.MODEL.FPN.OUT_CHANNELS
    backbone_fpn = FPN(
        bottom_up=bottom_up,
        in_features=in_features,
        out_channels=out_channels,
        norm=cfg.MODEL.FPN.NORM,
        top_block=LastLevelMaxPool(),
        fuse_type=cfg.MODEL.FPN.FUSE_TYPE,
    )
    return backbone_fpn 

