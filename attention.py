import torch
import math
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, v, causal=True):
   scores = Q @ K.tranpose(-2,-1)
   d_k = K.size(-1)
   scaled = scores/math.sqrt(d_k)
   
   if causal:
      K
   return weights @ v