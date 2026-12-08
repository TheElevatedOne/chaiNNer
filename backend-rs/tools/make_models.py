"""
Small random-weight models of each spandrel architecture, for parity tests.

usage: python make_models.py OUT_DIR [NAME_FILTER]
needs torch, spandrel and spandrel_extra_arches.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

OUT = Path(sys.argv[1])
FILTER = sys.argv[2] if len(sys.argv) > 2 else ""


def esrgan_new_keys(sd: dict) -> dict:
    """Old RRDBNet keys -> BasicSR (new) keys, like Real-ESRGAN releases."""
    out = {}
    for k, v in sd.items():
        p = k.split(".")
        if k.startswith("model.0."):
            out["conv_first." + p[-1]] = v
        elif k.startswith("model.1.sub.") and "RDB" in k:
            out[f"body.{p[3]}.rdb{p[4][3:]}.{p[5]}.{p[-1]}"] = v
        elif k.startswith("model.1.sub."):
            out["conv_body." + p[-1]] = v
        else:
            idx = int(p[1])
            out[{3: "conv_up1", 6: "conv_up2", 8: "conv_hr", 10: "conv_last"}[idx] + "." + p[-1]] = v
    return out


def models():
    from spandrel.architectures.Compact import Compact
    from spandrel.architectures.ESRGAN import ESRGAN

    yield "compact_x2", Compact(num_in_ch=3, num_out_ch=3, num_feat=16, num_conv=4, upscale=2), None
    yield "compact_x1_gray", Compact(num_in_ch=1, num_out_ch=1, num_feat=8, num_conv=2, upscale=1), None
    yield "esrgan_x4", ESRGAN(in_nc=3, out_nc=3, num_filters=16, num_blocks=2, scale=4), None
    yield "esrgan_x4_new", ESRGAN(in_nc=3, out_nc=3, num_filters=16, num_blocks=2, scale=4), esrgan_new_keys
    yield "esrgan_x1_plus", ESRGAN(in_nc=3, out_nc=3, num_filters=16, num_blocks=1, scale=1, plus=True), None
    yield "esrgan_x2_unshuffle", ESRGAN(in_nc=12, out_nc=3, num_filters=16, num_blocks=1, scale=4, shuffle_factor=2), None
    from spandrel.architectures.SPAN import SPAN

    yield "span_x2", SPAN(num_in_ch=3, num_out_ch=3, feature_channels=16, upscale=2), None
    yield "span_x1_nonorm", SPAN(num_in_ch=3, num_out_ch=3, feature_channels=8, upscale=1, norm=False), None
    from spandrel.architectures.PLKSR import PLKSR, RealPLKSR

    yield "plksr_x2", PLKSR(dim=16, n_blocks=2, upscaling_factor=2, kernel_size=7, split_ratio=0.25), None
    yield "plksr_sparse_x1", PLKSR(dim=16, n_blocks=1, upscaling_factor=1, ccm_type="ICCM", lk_type="SparsePLK", split_ratio=0.25), None
    yield "plksr_rect_x2", PLKSR(dim=16, n_blocks=1, upscaling_factor=2, ccm_type="DCCM", lk_type="RectSparsePLK", kernel_size=9, use_ea=False), None
    yield "realplksr_x2", RealPLKSR(dim=16, n_blocks=2, upscaling_factor=2, kernel_size=7), None
    yield "realplksr_ln_dys_x2", RealPLKSR(dim=16, n_blocks=2, upscaling_factor=2, kernel_size=7, dysample=True, layer_norm=True), None
    yield "realplksr_dys_x3", RealPLKSR(dim=16, n_blocks=1, upscaling_factor=3, kernel_size=5, dysample=True), None
    from spandrel.architectures.SwinIR import SwinIR

    sw = dict(img_size=32, embed_dim=24, depths=[2, 2], num_heads=[2, 3], window_size=8, mlp_ratio=2.0)
    yield "swinir_ps_x2", SwinIR(**sw, upscale=2, upsampler="pixelshuffle"), None
    yield "swinir_direct_x3_3conv", SwinIR(**sw, upscale=3, upsampler="pixelshuffledirect", resi_connection="3conv"), None
    yield "swinir_nc_x4", SwinIR(**sw, upscale=4, upsampler="nearest+conv"), None
    yield "swinir_denoise_w7", SwinIR(**{**sw, "window_size": 7, "img_size": 28}, upscale=1, upsampler="", img_range=255.0), None
    from spandrel.architectures.HAT import HAT

    hat = dict(img_size=32, embed_dim=24, depths=[2, 2], num_heads=[2, 3], window_size=8, mlp_ratio=2.0, num_feat=16, squeeze_factor=4)
    yield "hat_x2", HAT(**hat, upscale=2, compress_ratio=3), None
    yield "hat_x3_ov", HAT(**hat, upscale=3, compress_ratio=6, overlap_ratio=0.25), None
    from spandrel.architectures.DAT import DAT

    dat = dict(img_size=32, embed_dim=32, split_size=[4, 8], depth=[3, 2], num_heads=[4, 4], expansion_factor=2.0)
    yield "dat_x2", DAT(**dat, upscale=2), None
    yield "dat_direct_x3_3conv", DAT(**dat, upscale=3, upsampler="pixelshuffledirect", resi_connection="3conv"), None
    from spandrel.architectures.RealCUGAN import UpCunet2x, UpCunet2x_fast, UpCunet3x, UpCunet4x

    yield "cugan_x2", UpCunet2x(in_channels=3, out_channels=3), None
    yield "cugan_x3_pro", UpCunet3x(in_channels=3, out_channels=3, pro=True), None
    yield "cugan_x4", UpCunet4x(in_channels=3, out_channels=3), None
    yield "cugan_x2_fast", UpCunet2x_fast(in_channels=3, out_channels=3), None
    from spandrel.architectures.OmniSR import OmniSR

    yield "omnisr_x2", OmniSR(num_feat=32, block_num=1, window_size=8, res_num=2, up_scale=2), None
    yield "omnisr_x3_nope", OmniSR(num_feat=32, block_num=2, window_size=4, res_num=1, up_scale=3, pe=False), None
    from spandrel.architectures.DnCNN import DnCNN
    from spandrel.architectures.DRUNet import DRUNet
    from spandrel.architectures.RCAN import RCAN
    from spandrel.architectures.SAFMN import SAFMN
    from spandrel.architectures.SwiftSRGAN import SwiftSRGAN

    yield "dncnn", DnCNN(in_nc=3, out_nc=3, nc=16, nb=5, act_mode="BR"), None
    yield "fdncnn_r", DnCNN(in_nc=4, out_nc=3, nc=16, nb=8, act_mode="R", mode="FDnCNN"), None
    yield "drunet", DRUNet(in_nc=4, out_nc=3, nc=[8, 16, 16, 32], nb=2), None
    yield "drunet_ps_avg", DRUNet(in_nc=4, out_nc=3, nc=[8, 16, 16, 32], nb=2, downsample_mode="avgpool", upsample_mode="pixelshuffle"), None
    yield "rcan_x2", RCAN(scale=2, n_resgroups=2, n_resblocks=2, n_feats=16, reduction=4), None
    yield "rcan_x2_unshuffle_nonorm", RCAN(scale=2, n_resgroups=1, n_resblocks=2, n_feats=16, reduction=4, unshuffle_mod=True, norm=False), None
    yield "safmn_x2", SAFMN(dim=16, n_blocks=2, upscaling_factor=2), None
    yield "swift_x4", SwiftSRGAN(in_channels=3, num_channels=16, num_blocks=2, upscale_factor=4), None
    from spandrel.architectures.FBCNN import FBCNN
    from spandrel.architectures.MoSR import MoSR
    from spandrel.architectures.NAFNet import NAFNet

    yield "nafnet", NAFNet(img_channel=3, width=8, middle_blk_num=1, enc_blk_nums=[1, 1], dec_blk_nums=[1, 1]), None
    yield "mosr_x2", MoSR(in_ch=3, out_ch=3, upscale=2, n_block=2, dim=16), None
    yield "mosr_gps_x2", MoSR(in_ch=3, out_ch=3, upscale=2, n_block=1, dim=16, upsampler="gps", conv_ratio=0.5), None
    yield "mosr_dys_x2", MoSR(in_ch=3, out_ch=3, upscale=2, n_block=1, dim=16, upsampler="dys"), None
    yield "fbcnn", FBCNN(in_nc=3, out_nc=3, nc=[8, 16, 16, 512], nb=2), None
    from spandrel.architectures.DRCT import DRCT

    yield "drct_x2", DRCT(img_size=32, embed_dim=24, depths=[6, 6], num_heads=[2, 2], window_size=8, mlp_ratio=2.0, upscale=2, upsampler="pixelshuffle", gc=8), None
    from spandrel.architectures.Swin2SR import Swin2SR

    s2 = dict(img_size=32, embed_dim=24, depths=[2, 2], num_heads=[2, 3], window_size=8, mlp_ratio=2.0)
    yield "swin2sr_x2", Swin2SR(**s2, upscale=2, upsampler="pixelshuffle"), None
    yield "swin2sr_aux_x2", Swin2SR(**s2, upscale=2, upsampler="pixelshuffle_aux"), None
    yield "swin2sr_direct_x3_3conv", Swin2SR(**s2, upscale=3, upsampler="pixelshuffledirect", resi_connection="3conv"), None
    yield "swin2sr_nc_x4", Swin2SR(**s2, upscale=4, upsampler="nearest+conv"), None
    yield "swin2sr_jpeg", Swin2SR(**{**s2, "window_size": 7, "img_size": 28}, upscale=1, upsampler="", img_range=255.0), None
    from spandrel_extra_arches.architectures.SRFormer import SRFormer

    sf = dict(img_size=32, embed_dim=24, depths=[2, 2], num_heads=[2, 3], window_size=8, mlp_ratio=2.0)
    yield "srformer_x2", SRFormer(**sf, upscale=2, upsampler="pixelshuffle"), None
    yield "srformer_direct_x3", SRFormer(**sf, upscale=3, upsampler="pixelshuffledirect", resi_connection="3conv"), None
    from spandrel.architectures.ATD import ATD

    atd = dict(img_size=32, embed_dim=24, depths=[2, 2], num_heads=[2, 3], window_size=8, category_size=64, num_tokens=16, reducted_dim=4, convffn_kernel_size=5, mlp_ratio=2.0)
    yield "atd_x2", ATD(**atd, upscale=2, upsampler="pixelshuffle"), None
    yield "atd_direct_x3", ATD(**atd, upscale=3, upsampler="pixelshuffledirect", resi_connection="3conv"), None
    from spandrel.architectures.SCUNet import SCUNet

    yield "scunet", SCUNet(in_nc=3, config=[2, 2, 2, 2, 2, 2, 2], dim=64), None
    from spandrel.architectures.RGT import RGT

    yield "rgt_x2", RGT(img_size=32, embed_dim=32, depth=[3, 2], num_heads=[4, 4], mlp_ratio=2.0, upscale=2, split_size=[4, 8], c_ratio=0.5), None
    from spandrel.architectures.SAFMNBCIE import SAFMNBCIE

    yield "safmnbcie", SAFMNBCIE(dim=16, n_blocks=2, num_layers=2, upscaling_factor=2), None
    from spandrel.architectures.MoESR import MoESR

    me = dict(in_ch=3, out_ch=3, dim=32, n_blocks=1, n_block=2)
    yield "moesr_psd_x2", MoESR(**me, scale=2, upsampler="pixelshuffledirect"), None
    yield "moesr_ps_x2", MoESR(**me, scale=2, upsampler="pixelshuffle", upsample_dim=16), None
    yield "moesr_nc_x4", MoESR(**me, scale=4, upsampler="nearest+conv"), None
    yield "moesr_dys_x2", MoESR(**me, scale=2, upsampler="dysample"), None
    from spandrel.architectures.DITN import DITN

    yield "ditn_x2", DITN(dim=24, ITL_blocks=2, SAL_blocks=2, UFONE_blocks=1, ffn_expansion_factor=2, upscale=2), None
    from spandrel.architectures.DCTLSA import DCTLSA

    yield "dctlsa_x2", DCTLSA(in_nc=3, nf=20, num_modules=6, out_nc=3, upscale=2, num_head=5), None
    from spandrel.architectures.SeemoRe import SeemoRe

    yield "seemore_x2", SeemoRe(scale=2, in_chans=3, num_experts=3, num_layers=2, embedding_dim=24, global_kernel_size=7, lr_space="double", topk=1, recursive=2, use_shuffle=True), None
    from spandrel.architectures.HVICIDNet import HVICIDNet

    yield "hvicidnet", HVICIDNet(channels=[16, 16, 32, 64], heads=[1, 2, 4, 8], norm=False), None
    yield "hvicidnet_norm", HVICIDNet(channels=[16, 16, 32, 64], heads=[1, 2, 4, 8], norm=True), None
    from spandrel.architectures.MixDehazeNet import MixDehazeNet

    yield "mixdehaze", MixDehazeNet(in_chans=3, out_chans=4, embed_dims=[16, 32, 64, 32, 16], depths=[1, 1, 2, 1, 1]), None
    from spandrel.architectures.RetinexFormer import RetinexFormer

    yield "retinexformer", RetinexFormer(in_channels=3, out_channels=3, n_feat=16, stage=2, num_blocks=[1, 2, 2]), None
    from spandrel.architectures.CRAFT import CRAFT

    yield "craft_x2", CRAFT(in_chans=3, window_size=16, embed_dim=48, depths=[1, 2], num_heads=[4, 4], split_size_0=4, split_size_1=16, mlp_ratio=2.0, upscale=2), None
    from spandrel.architectures.FFTformer import FFTformer

    yield "fftformer", FFTformer(inp_channels=3, out_channels=3, dim=16, num_blocks=[1, 1, 2], num_refinement_blocks=1, ffn_expansion_factor=3, bias=False), None
    from spandrel.architectures.KBNet import KBNet_l, KBNet_s

    yield "kbnet_s", KBNet_s(img_channel=3, width=32, middle_blk_num=1, enc_blk_nums=[1, 1], dec_blk_nums=[1, 1], lightweight=False, ffn_scale=2), None
    yield "kbnet_s_light", KBNet_s(img_channel=3, width=32, middle_blk_num=1, enc_blk_nums=[1, 1], dec_blk_nums=[1, 1], lightweight=True, ffn_scale=2), None
    yield "kbnet_l", KBNet_l(inp_channels=3, out_channels=3, dim=48, num_blocks=[1, 1, 1, 1], num_refinement_blocks=1, heads=[1, 2, 4, 8], ffn_expansion_factor=1.5, bias=False), None
    from spandrel.architectures.MMRealSR import MMRealSR

    mm = dict(num_in_ch=3, num_out_ch=3, num_feat=32, num_block=2, num_grow_ch=16, num_degradation=2, num_feats=[16, 32, 64, 128], num_blocks=[1, 1, 1, 1], downscales=[2, 2, 2, 1])
    yield "mmrealsr_x4", MMRealSR(**mm, scale=4), None
    yield "mmrealsr_x2", MMRealSR(**mm, scale=2), None
    from spandrel.architectures.IPT import IPT

    ipt = dict(patch_size=48, patch_dim=3, n_feats=24, rgb_range=1, n_colors=3, num_heads=12, num_layers=1, num_queries=1)
    yield "ipt_x2", IPT(**ipt, scale=[2]), None
    yield "ipt_x1_nompl", IPT(**ipt, scale=[1], mlp=False, no_norm=True), None
    from spandrel.architectures.Uformer import Uformer

    uf = dict(img_size=256, in_chans=3, dd_in=3, embed_dim=16, depths=[1, 2, 1, 1, 1, 1, 1, 2, 1], num_heads=[1, 2, 4, 8, 16, 16, 8, 4, 2], win_size=8, mlp_ratio=2.0)
    yield "uformer_leff", Uformer(**uf, token_projection="linear", token_mlp="leff", modulator=True), None
    # token_projection="conv" crashes in spandrel itself (SepConv2d gets bias as dilation)
    yield "uformer_conv_mlp", Uformer(**uf, token_projection="linear", token_mlp="mlp", cross_modulator=True), None
    yield "uformer_fastleff", Uformer(**uf, token_projection="linear", token_mlp="fastleff"), None
    from spandrel.architectures.GRL import GRL

    g = dict(in_channels=3, out_channels=3, embed_dim=32, depths=[4, 2], num_heads_window=[2, 2], num_heads_stripe=[2, 2], mlp_ratio=2, anchor_window_down_factor=4, stripe_shift=True)
    yield "grl_x1", GRL(**g, img_size=64, upscale=1, upsampler="", window_size=8, stripe_size=[8, 8], local_connection=True), None
    yield "grl_x2", GRL(**g, img_size=64, upscale=2, upsampler="pixelshuffle", window_size=32, stripe_size=[64, 64]), None
    yield "grl_x1_sep", GRL(**g, img_size=64, upscale=1, upsampler="", window_size=8, stripe_size=[8, 8], qkv_proj_type="separable_conv", anchor_proj_type="separable_conv", conv_type="3conv"), None
    yield "grl_x1_conv2", GRL(**g, img_size=64, upscale=1, upsampler="", window_size=8, stripe_size=[8, 8], anchor_proj_type="conv2d", anchor_one_stage=False), None
    from spandrel_extra_arches.architectures.Restormer import Restormer

    rs = dict(inp_channels=3, out_channels=3, dim=16, num_blocks=[1, 1, 1, 2], num_refinement_blocks=1, heads=[1, 2, 4, 8], ffn_expansion_factor=2.66)
    yield "restormer", Restormer(**rs, bias=False, LayerNorm_type="WithBias"), None
    yield "restormer_biasfree", Restormer(**rs, bias=True, LayerNorm_type="BiasFree"), None
    from spandrel_extra_arches.architectures.MPRNet import MPRNet

    yield "mprnet", MPRNet(in_c=3, out_c=3, n_feat=16, scale_unetfeats=8, scale_orsnetfeats=8, num_cab=2, kernel_size=3, reduction=4, bias=False), None
    from spandrel_extra_arches.architectures.MIRNet2 import MIRNet2

    yield "mirnet2", MIRNet2(inp_channels=3, out_channels=3, n_feat=16, chan_factor=1.5, n_MRB=1, bias=False), None
    from spandrel_extra_arches.architectures.M3SNet import M3SNet

    yield "m3snet", M3SNet(img_channel=3, width=16, middle_blk_num=1, enc_blk_nums=[1, 1, 1, 2], dec_blk_nums=[1, 1, 1, 1]), None
    from spandrel.architectures.GFPGAN import GFPGAN

    # StyleConv noise weights zeroed: the noise is random on every run
    yield "gfpgan", GFPGAN(out_size=512, num_style_feat=512, channel_multiplier=2, decoder_load_path=None, fix_decoder=False, num_mlp=8, input_is_latent=True, different_w=True, narrow=1, sft_half=True), lambda sd: {k: v * 0 if v.shape == (1,) and k.startswith("stylegan_decoder.") else v for k, v in sd.items()}
    from spandrel.architectures.RestoreFormer import RestoreFormer

    yield "restoreformer", RestoreFormer(), None
    from spandrel_extra_arches.architectures.CodeFormer import CodeFormer

    yield "codeformer", CodeFormer(), None
    from spandrel.architectures.LaMa import LaMa

    yield "lama", LaMa(in_nc=4, out_nc=3), None
    from spandrel_extra_arches.architectures.MAT import MAT

    # mapping.fc0 zeroed: the latent z is random per load, this makes w independent of it
    yield "mat", MAT(), lambda sd: {k: v * 0 if k == "model.mapping.fc0.weight" else v for k, v in sd.items()}
    from spandrel_extra_arches.architectures.DDColor import DDColor

    yield "ddcolor", DDColor(encoder_name="convnext-t", num_output_channels=2, last_norm="Spectral"), None
    yield "ddcolor_w", DDColor(encoder_name="convnext-t", num_output_channels=2, last_norm="Weight", decoder_name="SingleColorDecoder"), None
    from spandrel_extra_arches.architectures.FeMaSR import FeMaSR
    from spandrel_extra_arches.architectures.AdaCode import AdaCode

    yield "femasr_x4", FeMaSR(in_channel=3, codebook_params=[[32, 1024, 512]], gt_resolution=256, LQ_stage=True, scale_factor=4), None
    yield "femasr_hq", FeMaSR(in_channel=3, codebook_params=[[32, 512, 256]], gt_resolution=256, LQ_stage=False, norm_type="in"), None
    yield "adacode_x2", AdaCode(in_channel=3, codebook_params=[[32, 256, 256], [32, 256, 256]], gt_resolution=256, LQ_stage=True, scale_factor=2, norm_type="gn"), lambda sd: {k: v * 0.01 if k.startswith("out_conv.") else v for k, v in sd.items()}
    yield "esrgan_x4_rgba", ESRGAN(in_nc=4, out_nc=4, num_filters=8, num_blocks=1, scale=4), None


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    for name, model, convert in models():
        if FILTER not in name:
            continue
        # random weights, scaled down so activations stay in a sane range
        with torch.no_grad():
            for p in model.parameters():
                if p.requires_grad:  # frozen ones are constants (e.g. IPT's MeanShift)
                    p.copy_(torch.randn_like(p) * 0.05)
        sd = model.state_dict()
        if convert:
            sd = convert(sd)
        torch.save(sd, OUT / f"{name}.pth")
        print(name)


if __name__ == "__main__":
    main()
