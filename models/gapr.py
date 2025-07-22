import torch
import torch.nn as nn
from typing import Dict

from models.utils.aggregation.gem import MeanGeM
from models.utils.extraction.mink.minkfpn import MinkFPN
from models.utils.transformers.transgeo import PCTrans
from models.utils.aggregation.SOP import SOP
from models.utils.bev.bev_feature import Multi_BEV
from models.utils.bev.bev_trans import PyramidTransformer
from models.utils.bev.bev_agent import Agent_PVT
import torch.nn.functional as F
from torchsparse.utils.quantize import sparse_quantize
from torchsparse.utils.collate import sparse_collate
from torchsparse import SparseTensor
from models.utils.sparseconvolution.sparse_convolution_pipeline import SparseConvolution
from models.utils.bev.NetVLAD import NetVLAD

class GAPR(nn.Module):
    def __init__(self, minkfpn:Dict, pctrans:Dict, meangem:Dict, **kw):
        super(GAPR, self).__init__()
        print("Model: GAPR")
        self.minkfpn = MinkFPN(**minkfpn)
        self.geneous_names = ["ground", "aerial"]

        self.ground_trans = PCTrans(**pctrans)
        self.aerial_trans = PCTrans(**pctrans)

        self.use_sop = kw['use_sop'] if 'use_sop' in kw else False
        if self.use_sop:
            print("Using SOP LOSS!")
            self.sop = SOP(signed_sqrt=False, do_fc=False, input_dim=256, is_tuple=False, do_pe=False)
        else:
            self.meangem = MeanGeM(**meangem)

        # self.mulBEV = Multi_BEV()
        self.bev_trans = PyramidTransformer()
        # self.bev_agent = Agent_PVT()
        self.linear = nn.Linear(384, 256) # 160 256
        self.bn = nn.BatchNorm1d(256)

        # self.sparse_convolution = SparseConvolution()

    
    def forward(self, coords:torch.Tensor, feats:torch.Tensor, geneous:torch.Tensor, bevs:torch.Tensor):
        BS = geneous.shape[0]
        cnn_coords, cnn_feats, dense_cnn_coords, dense_cnn_feats = self.minkfpn(coords, feats)
        attn_feats, attn_scores = [], []
        for ndx in range(BS): 
            if self.geneous_names[geneous[ndx].item()] == "ground":
                attn_feat, attn_score = self.ground_trans(cnn_feats[ndx].unsqueeze(0))
                attn_feats.append(attn_feat.squeeze(0))
                attn_scores.append(attn_score.squeeze(0))
            elif self.geneous_names[geneous[ndx].item()] == "aerial":
                attn_feat, attn_score = self.aerial_trans(cnn_feats[ndx].unsqueeze(0))
                attn_feats.append(attn_feat.squeeze(0))
                attn_scores.append(attn_score.squeeze(0))
            else: raise NotImplementedError
        
        for feat in attn_feats:
            if torch.isnan(feat).any():
                print('++++++++++++++++++++++++++++++++++++++++++++++++++=')
                print('attn_feats has NAN!')

        if self.use_sop:
            batch_feats = torch.stack([self.sop(feat.view(-1, 32, 8).mean(dim=-1).unsqueeze(0)) for feat in attn_feats], dim=0)
        else:
            batch_feats = torch.stack([self.meangem(feat) for feat in attn_feats], dim=0)# feat: N*D  batch_feats:1*D

        # bev_per_feature, bev_sum_feature = self.mulBEV(bevs)
        bev_per_feature, bev_sum_feature = self.bev_trans(bevs)
        # bev_per_feature, bev_sum_feature = self.bev_agent(bevs)
        concate_feats = torch.cat([bev_sum_feature, batch_feats], 1)
        batch_feats = F.relu(self.bn(self.linear(concate_feats)))
     
        return cnn_coords, cnn_feats, dense_cnn_coords, dense_cnn_feats, attn_scores, batch_feats, bev_per_feature
