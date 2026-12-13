"""Metadata-driven streaming encoder for H3 LightVAE-Lite keyframes.

Architecture/math adapted from the MiniMax-H3 VAE encoder reference in
Hugging Face Diffusers (Apache-2.0); this implementation is standalone.
"""
from __future__ import annotations
import gc, json, math
from collections.abc import Callable
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from safetensors import safe_open

DEFAULT = {
 "in_channels":3,"latent_channels":24,"block_out_channels":(128,256,256,512,512,1024),
 "layers_per_block":2,"spatial_downsample_factors":(2,2,2,2,1,1),
 "temporal_downsample_factors":(1,2,2,1,1,1),"norm_num_groups":32,
 "norm_eps":1e-6,"spatial_padding_mode":"reflect","tile_size":256,"tile_overlap":64,
 "latents_mean":(0.858090341091156,-0.9606591463088989,1.0661640167236328,-0.5090325474739075,
 -0.2727581858634949,-1.3675414323806763,-0.2553254961967468,-0.26907554268836975,
 -0.5376840829849243,-0.0464097298681736,0.6657370328903198,0.19690127670764923,
 -0.5460608005523682,-0.4035342037677765,-0.23683024942874908,0.25928452610969543,
 -0.30133944749832153,0.211341992020607,-1.1206848621368408,0.3581933379173279,
 -0.04225143790245056,0.2604829967021942,0.22864092886447906,0.7056031823158264),
 "latents_std":(1.2223774194717407,1.2767263650894165,1.6831774711608887,1.7549455165863037,
 1.5636216402053833,2.194143533706665,0.9653137922286987,1.0569885969161987,
 0.841948926448822,0.7729952931404114,1.8955937623977661,0.946841835975647,
 0.7996809482574463,0.44988900423049927,0.7197399735450745,0.6936293244361877,
 2.961095094680786,2.7694199085235596,3.0496184825897217,2.1088054180145264,
 3.276226282119751,3.1627357006073,2.2816812992095947,2.6127843856811523)
}
PIXEL_MEAN=(0.485,0.456,0.406)
PIXEL_STD=(0.229,0.224,0.225)


class _CausalConv3d(nn.Conv3d):
 def __init__(self,ic,oc,kernel,stride=1,spatial_padding=0,temporal_padding=0,padding_mode="reflect"):
  super().__init__(ic,oc,kernel_size=kernel,stride=stride,padding=0)
  self.spatial_padding=spatial_padding; self.temporal_padding=temporal_padding; self.padding_mode=padding_mode
 def forward(self,x):
  pad=(self.spatial_padding,)*4 if isinstance(self.spatial_padding,int) else self.spatial_padding
  if any(pad): x=F.pad(x,(*pad,0,0),mode=self.padding_mode)
  if self.temporal_padding: x=F.pad(x,(0,0,0,0,self.temporal_padding,0),mode="constant")
  return F.conv3d(x,self.weight,self.bias,stride=self.stride,padding=0,dilation=self.dilation)


class _FrameGroupNorm(nn.GroupNorm):
 def forward(self,x):
  b,c,t,h,w=x.shape
  x=x.permute(0,2,1,3,4).contiguous().view(b*t,c,1,h,w)
  with torch.autocast(device_type=x.device.type,enabled=False):
   weight=self.weight.to(x.dtype) if self.weight is not None else None
   bias=self.bias.to(x.dtype) if self.bias is not None else None
   x=F.group_norm(x,self.num_groups,weight,bias,self.eps)
  return x.view(b,t,c,h,w).permute(0,2,1,3,4).contiguous()


class _Resnet(nn.Module):
 def __init__(self,ic,oc,groups,eps,padding_mode):
  super().__init__()
  self.norm1=_FrameGroupNorm(groups,ic,eps=eps,affine=True)
  self.conv1=_CausalConv3d(ic,oc,3,spatial_padding=1,temporal_padding=2,padding_mode=padding_mode)
  self.norm2=_FrameGroupNorm(groups,oc,eps=eps,affine=True)
  self.conv2=_CausalConv3d(oc,oc,3,spatial_padding=1,temporal_padding=2,padding_mode=padding_mode)
  self.conv_shortcut=_CausalConv3d(ic,oc,1) if ic!=oc else None
 def forward(self,x):
  residual=x
  h=self.conv1(F.silu(self.norm1(x)))
  h=self.conv2(F.silu(self.norm2(h)))
  if self.conv_shortcut is not None: residual=self.conv_shortcut(residual)
  return residual+h


class _Shortcut(nn.Module):
 def __init__(self,block):
  super().__init__(); self.conv_shortcut=block.conv_shortcut
 def forward(self,x): return x if self.conv_shortcut is None else self.conv_shortcut(x)


class _Downsample(nn.Module):
 def __init__(self,c,ts,ss,padding_mode):
  super().__init__()
  self.conv=_CausalConv3d(c,c,3,stride=(ts,ss,ss),
   spatial_padding=(0,1,0,1) if ss==2 else 0,temporal_padding=2,padding_mode=padding_mode)
 def forward(self,x): return self.conv(x)


class _DownBlock(nn.Module):
 def __init__(self,ic,oc,layers,ts,ss,groups,eps,padding_mode):
  super().__init__()
  self.resnets=nn.ModuleList([_Resnet(ic if i==0 else oc,oc,groups,eps,padding_mode) for i in range(layers)])
  self.downsamplers=nn.ModuleList([_Downsample(oc,ts,ss,padding_mode)]) if ts*ss>1 else None
 def forward(self,x):
  for layer in self.resnets: x=layer(x)
  if self.downsamplers is not None:
   for layer in self.downsamplers: x=layer(x)
  return x


class _Encoder(nn.Module):
 def __init__(self,cfg):
  super().__init__()
  ch=tuple(cfg["block_out_channels"]); g=cfg["norm_num_groups"]; e=cfg["norm_eps"]; pm=cfg["spatial_padding_mode"]
  self.conv_in=_CausalConv3d(cfg["in_channels"],ch[0],3,spatial_padding=1,temporal_padding=2,padding_mode=pm)
  ins=(ch[0],)+ch[:-1]
  self.down_blocks=nn.ModuleList([
   _DownBlock(ins[i],ch[i],cfg["layers_per_block"],cfg["temporal_downsample_factors"][i],
              cfg["spatial_downsample_factors"][i],g,e,pm) for i in range(len(ch))
  ])
  self.norm_out=_FrameGroupNorm(g,ch[-1],eps=e,affine=True)
  self.conv_out=_CausalConv3d(ch[-1],cfg["latent_channels"]*2,3,spatial_padding=1,
                               temporal_padding=2,padding_mode=pm)


class _Model(nn.Module):
 def __init__(self,cfg):
  super().__init__(); self.config=cfg; self.latent_channels=cfg["latent_channels"]
  self.encoder=_Encoder(cfg)
  self.quant_conv=nn.Conv3d(self.latent_channels*2,self.latent_channels*2,1)
  self.register_buffer("latents_mean",torch.tensor(cfg["latents_mean"],dtype=torch.float32))
  self.register_buffer("latents_std",torch.tensor(cfg["latents_std"],dtype=torch.float32))
  kept=cfg.get("kept_residual_indices")
  if kept is not None:
   depth=sum(len(stage.resnets) for stage in self.encoder.down_blocks)
   if kept!=sorted(set(kept)) or any(i<0 or i>=depth for i in kept):
    raise ValueError("invalid H3 encoder kept_residual_indices")
   index=0
   for stage in self.encoder.down_blocks:
    for local,block in enumerate(stage.resnets):
     if index not in kept: stage.resnets[local]=_Shortcut(block)
     index+=1
 def _apply(self,fn,recurse=True):
  mean,std=self.latents_mean,self.latents_std
  super()._apply(fn,recurse)
  self.latents_mean=mean.to(device=self.latents_mean.device)
  self.latents_std=std.to(device=self.latents_std.device)
  return self


def _config(metadata, tensor_keys):
 if not metadata or "minimax_h3_video_vae" not in metadata:
  raise ValueError("Unsupported MiniMax-H3 VAE metadata; expected minimax_h3_video_vae")
 wrapper=json.loads(metadata["minimax_h3_video_vae"])
 source=wrapper.get("source_config") or {}
 cfg=dict(DEFAULT)
 # The published H3 VAE metadata uses the native encoder names (ch/ch_mult/
 # space_down/time_down), not this standalone module's config field names.
 ch=int(source.get("ch",128))
 ch_mult=tuple(source.get("ch_mult",(1,2,2,4,4,8)))
 cfg["block_out_channels"]=tuple(ch*m for m in ch_mult)
 cfg["spatial_downsample_factors"]=tuple(source.get("space_down",(2,2,2,2,1,1)))
 cfg["temporal_downsample_factors"]=tuple(source.get("time_down",(1,2,2,1,1,1)))
 cfg["layers_per_block"]=int(source.get("num_res_blocks",2))
 cfg["in_channels"]=3
 cfg["latent_channels"]=24
 cfg["latents_mean"]=wrapper.get("latents_mean",cfg["latents_mean"])
 cfg["latents_std"]=wrapper.get("latents_std",cfg["latents_std"])
 # LightVAE Lite prunes most residual blocks to their shortcut path.
 # The reference loader identifies full blocks by the presence of conv1.weight.
 kept=[]
 for key in tensor_keys:
  if key.startswith("encoder.down.") and key.endswith(".conv1.weight"):
   parts=key.split(".")
   if len(parts)>=6 and parts[3]=="block":
    kept.append(int(parts[2])*cfg["layers_per_block"]+int(parts[4]))
 cfg["kept_residual_indices"]=sorted(set(kept))
 cfg["tile_size"]=256
 cfg["tile_overlap"]=64
 if math.prod(cfg["spatial_downsample_factors"])!=16:
  raise ValueError("H3 encoder spatial compression must be 16")
 if len(cfg["latents_mean"])!=cfg["latent_channels"] or len(cfg["latents_std"])!=cfg["latent_channels"]:
  raise ValueError("H3 encoder latent statistics mismatch")
 return cfg


def _native_encoder_key(key):
 # Names match the native MiniMax H3 EncoderFCN3D tree.
 parts=key.split(".")
 if len(parts)>=6 and parts[0]=="encoder" and parts[1]=="down":
  stage=parts[2]
  if parts[3]=="block":
   block=parts[4]
   module=parts[5]
   module_map={"nin_shortcut":"conv_shortcut"}
   module=module_map.get(module,module)
   return ".".join(("encoder","down_blocks",stage,"resnets",block,module,*parts[6:]))
  if parts[3]=="downsample" and parts[4]=="conv":
   return ".".join(("encoder","down_blocks",stage,"downsamplers","0","conv",*parts[5:]))
 return key


def _split_tiles(length,size,overlap):
 if size<32 or size%32 or overlap<0 or overlap%16 or overlap>=size:
  raise ValueError("H3 encoder tile size must be /32 and overlap /16")
 if length<=size: return [slice(0,length//16)],[]
 count=math.ceil(length/size)
 while count*size-(count-1)*overlap<length: count+=1
 overlaps=[overlap]*(count-1); excess=count*size-sum(overlaps)-length
 for i in range(excess//16): overlaps[i%(count-1)]+=16
 starts=[0]
 for extent in overlaps: starts.append(starts[-1]+size-extent)
 return [slice(s//16,(s+size)//16) for s in starts],overlaps


def _blend(a,b,n,dim):
 n=min(n,a.shape[dim],b.shape[dim])
 if n<=0:return b
 shape=[1]*b.ndim;shape[dim]=n
 alpha=(torch.arange(n,device=b.device,dtype=b.dtype)/n).view(shape)
 mixed=a.narrow(dim,a.shape[dim]-n,n)*(1-alpha)+b.narrow(dim,0,n)*alpha
 return torch.cat((mixed,b.narrow(dim,n,b.shape[dim]-n)),dim=dim)


def _stitch(rows,yo,xo):
 result=[]
 for i,row in enumerate(rows):
  tiles=[]
  for j,tile in enumerate(row):
   if i: tile=_blend(rows[i-1][j],tile,yo[i-1],-2)
   if j: tile=_blend(row[j-1],tile,xo[j-1],-1)
   if i<len(rows)-1 and yo[i]: tile=tile[...,:-yo[i],:]
   if j<len(row)-1 and xo[j]: tile=tile[...,:,:-xo[j]]
   tiles.append(tile)
  result.append(torch.cat(tiles,dim=-1))
 return torch.cat(result,dim=-2)


class H3LightVAELiteVideoEncoder:
 """Dedicated-checkpoint, one-module-at-a-time FP16 keyframe encoder."""
 def __init__(self,checkpoint_path,*,device="cuda",dtype=torch.float16,tile_size=128,
              tile_overlap=64,posterior_mode="sample",encode_seed=42):
  self.path=Path(checkpoint_path); self.device=torch.device(device); self.dtype=dtype
  self.posterior_mode=posterior_mode; self.encode_seed=int(encode_seed)
  if posterior_mode not in ("sample","mean"): raise ValueError("posterior_mode must be sample or mean")
  if not self.path.is_file(): raise FileNotFoundError(f"H3 keyframe encoder checkpoint not found: {self.path}")
  with safe_open(str(self.path),framework="pt",device="cpu") as f:
   cfg=_config(f.metadata() or {}, f.keys())
   with torch.device("meta"): self.model=_Model(cfg)
   state={"latents_mean":torch.tensor(cfg["latents_mean"],dtype=torch.float32),
          "latents_std":torch.tensor(cfg["latents_std"],dtype=torch.float32)}
   for key in f.keys():
    if key.startswith(("encoder.","quant_conv.")):
     target=_native_encoder_key(key)
     if target in state:
      raise ValueError(f"duplicate encoder tensor mapping: {key} -> {target}")
     state[target]=f.get_tensor(key)
   self.model.load_state_dict(state,strict=True,assign=True)
  self.model.eval().requires_grad_(False).to(device="cpu",dtype=self.dtype)
  self.tile_size=int(tile_size);self.tile_overlap=int(tile_overlap)
  _split_tiles(32,self.tile_size,self.tile_overlap)

 @torch.no_grad()
 def _encode_clip(self,video,tile_index,on_progress,should_abort):
  mean=video.new_tensor(PIXEL_MEAN).view(1,3,1,1,1);std=video.new_tensor(PIXEL_STD).view(1,3,1,1,1)
  x=(((video+1.0)/2.0-mean)/std).to(device=self.device,dtype=self.dtype)
  enc=self.model.encoder
  enc.conv_in.to(device=self.device,dtype=self.dtype);x=enc.conv_in(x);enc.conv_in.to(device="cpu")
  for si,stage in enumerate(enc.down_blocks):
   for ri,resnet in enumerate(stage.resnets):
    if should_abort is not None and should_abort(): raise InterruptedError("H3 keyframe encoding cancelled")
    resnet.to(device=self.device,dtype=self.dtype);x=resnet(x);resnet.to(device="cpu")
    if on_progress is not None:on_progress(tile_index,si+1,ri+1)
   if stage.downsamplers is not None:
    for down in stage.downsamplers:
     if should_abort is not None and should_abort(): raise InterruptedError("H3 keyframe encoding cancelled")
     down.to(device=self.device,dtype=self.dtype);x=down(x);down.to(device="cpu")
  enc.norm_out.to(device=self.device,dtype=self.dtype);x=F.silu(enc.norm_out(x));enc.norm_out.to(device="cpu")
  enc.conv_out.to(device=self.device,dtype=self.dtype);x=enc.conv_out(x);enc.conv_out.to(device="cpu")
  self.model.quant_conv.to(device=self.device,dtype=self.dtype);moments=self.model.quant_conv(x);self.model.quant_conv.to(device="cpu")
  return moments.float().cpu()

 @torch.no_grad()
 def encode_condition(self,image,*,on_progress=None,should_abort=None):
  if hasattr(image,"convert"): image=image.convert("RGB")
  pixels=np.asarray(image)
  if pixels.ndim!=3 or pixels.shape[-1]!=3: raise ValueError("H3 keyframe must be RGB")
  if pixels.dtype!=np.uint8:
   if np.issubdtype(pixels.dtype,np.floating):pixels=np.clip(pixels,0,1)*255
   pixels=np.clip(pixels,0,255).astype(np.uint8)
  h,w=pixels.shape[:2]
  if h%16 or w%16:raise ValueError("H3 keyframe dimensions must be divisible by 16")
  x=torch.from_numpy(np.ascontiguousarray(pixels)).permute(2,0,1).unsqueeze(0).unsqueeze(2).float()/127.5-1
  yt,yo=_split_tiles(h,self.tile_size,self.tile_overlap);xt,xo=_split_tiles(w,self.tile_size,self.tile_overlap)
  rows=[];tile_id=0
  for ys in yt:
   row=[]
   for xs in xt:
    if should_abort is not None and should_abort():raise InterruptedError("H3 keyframe encoding cancelled")
    tile_id+=1
    crop=x[:,:,:,ys.start*16:ys.stop*16,xs.start*16:xs.stop*16]
    moments=self._encode_clip(crop,tile_id,on_progress,should_abort)
    expected=(1,48,1,ys.stop-ys.start,xs.stop-xs.start)
    if tuple(moments.shape)!=expected:raise RuntimeError(f"keyframe moments {tuple(moments.shape)} != {expected}")
    row.append(moments)
   rows.append(row)
  moments=_stitch(rows,[v//16 for v in yo],[v//16 for v in xo])
  expected=(1,48,1,h//16,w//16)
  if tuple(moments.shape)!=expected:raise RuntimeError(f"stitched moments {tuple(moments.shape)} != {expected}")
  mean,logvar=moments[:,:24].float(),moments[:,24:].float()
  if self.posterior_mode=="sample":
   gen=torch.Generator(device="cpu").manual_seed(self.encode_seed)
   noise=torch.randn(mean.shape,generator=gen,dtype=torch.float32)
   latents=(mean+torch.exp(0.5*logvar.clamp(-30,20))*noise).to(torch.float16).float()
  else:latents=mean
  lm=self.model.latents_mean.float().view(1,24,1,1,1);ls=self.model.latents_std.float().view(1,24,1,1,1)
  latents=(latents.cpu()-lm.cpu())/ls.cpu()
  if not torch.isfinite(latents).all():raise FloatingPointError("H3 keyframe encoder returned non-finite latents")
  return latents.contiguous()

 def close(self):
  self.model.to(device="cpu");del self.model;gc.collect()
  if torch.cuda.is_available():torch.cuda.empty_cache()
