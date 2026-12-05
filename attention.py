import torch
import math
import torch.nn.functional as F

def scaled_dot_product_attention(Q, K, v, causal=True):
   
   scores = Q @ K.transpose(-2,-1)
   d_k = K.size(-1)
   scaled = scores/math.sqrt(d_k)
   
   if causal:
      seq_len = Q.size(-2)
      mask = torch.tril(torch.ones(seq_len, seq_len, device=Q.device, dtype=torch.bool))
      scaled = scaled.masked_fill(~mask, float("-inf"))

   weights = F.softmax(scaled, dim=-1)
   return weights @ v