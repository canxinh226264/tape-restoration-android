"""
Exports:
  1. Trained PyTorch TAPE-Net -> TensorFlow Keras exact NHWC mirror -> TFLite FP32 [1, 256, 256, 3]:
     - tape_fp32_256.tflite: every op is accepted by the TFLite GPU delegate (batch = 1, NHWC)
     - tape_partial_gpu_fp32_256.tflite: same weights and output, plus identity REVERSE_V2 nodes that
       the GPU delegate cannot run: CNN decoder -> GPU, CNN encoder + transformer -> CPU
  2. YOLOv8n Object Detection -> yolov8n_det_fp32.tflite (FP32, 640x640)
  3. YOLOv8n Instance Segmentation -> yolov8n_seg_fp32.tflite (FP32, 640x640)
  4. Numerical verification between PyTorch and TFLite FP32 models + op inspection.
"""

import argparse
import shutil
from pathlib import Path
from typing import Dict

import numpy as np
import tensorflow as tf
import torch
from ultralytics import YOLO

from models.tape_net import TAPENet, TAPENetConfig


def _copy_conv(pt_conv: torch.nn.Conv2d, tf_conv: tf.keras.layers.Conv2D):
    # PyTorch Conv2d weight: (out_c, in_c, kH, kW) -> TF Conv2D kernel: (kH, kW, in_c, out_c)
    w = pt_conv.weight.detach().cpu().numpy().transpose(2, 3, 1, 0)
    b = pt_conv.bias.detach().cpu().numpy()
    tf_conv.set_weights([w, b])


def _copy_linear(pt_lin: torch.nn.Linear, tf_dense: tf.keras.layers.Dense):
    # PyTorch Linear weight: (out_f, in_f) -> TF Dense kernel: (in_f, out_f)
    w = pt_lin.weight.detach().cpu().numpy().T
    b = pt_lin.bias.detach().cpu().numpy()
    tf_dense.set_weights([w, b])


def _copy_linear_1x1(pt_lin: torch.nn.Linear, tf_conv: tf.keras.layers.Conv2D):
    w = pt_lin.weight.detach().cpu().numpy().T[None, None]
    tf_conv.set_weights([w, pt_lin.bias.detach().cpu().numpy()])


def _project_tokens(conv_1x1, x, num_tokens: int, dim: int):
    """Linear layer as a 1x1 conv: a Dense here is folded into a 2D op, i.e. batch = num_tokens."""
    return tf.reshape(conv_1x1(tf.reshape(x, [1, 1, num_tokens, dim])), [1, num_tokens, dim])


def _copy_ln(pt_ln: torch.nn.LayerNorm, tf_ln: tf.keras.layers.LayerNormalization):
    gamma = pt_ln.weight.detach().cpu().numpy()
    beta = pt_ln.bias.detach().cpu().numpy()
    tf_ln.set_weights([gamma, beta])


def _cpu_barrier(x):
    """
    Identity (reverse twice) built from REVERSE_V2, which the GPU delegate does not support.
    The delegate only takes the single largest supported partition, so these barriers decide
    which part of the graph lands on the GPU. Numerically it is a no-op.
    """
    return tf.reverse(tf.reverse(x, axis=[1]), axis=[1])


class TFResConvBlock(tf.keras.layers.Layer):
    def __init__(self, channels: int, name: str):
        super().__init__(name=name)
        self.conv1 = tf.keras.layers.Conv2D(channels, 3, padding="same", activation=None, name=f"{name}_c1")
        self.conv2 = tf.keras.layers.Conv2D(channels, 3, padding="same", activation=None, name=f"{name}_c2")

    def call(self, x):
        h = tf.nn.leaky_relu(self.conv1(x), alpha=0.1)
        h = self.conv2(h)
        return tf.nn.leaky_relu(x + h, alpha=0.1)

    def load_from_pt(self, pt_block):
        _copy_conv(pt_block.conv1, self.conv1)
        _copy_conv(pt_block.conv2, self.conv2)


class TFMultiHeadAttention(tf.keras.layers.Layer):
    """
    Multi-Head Attention on 4D tensors whose batch dimension is always 1:
      (1, Nq, D) -> Dense -> (1, Nq, H, dh) -> (1, H, Nq, dh)
      softmax((1, H, Nq, dh) x (1, H, dh, Nk) * scale) x (1, H, Nk, dh)
    A 3D (Nq, H, dh) layout would be read by the GPU delegate as batch = Nq, which it either
    rejects ("Batch size mismatch, expected 1 but got 256") or pads with extra reshapes.
    """

    def __init__(self, embed_dim: int, num_heads: int, name: str):
        super().__init__(name=name)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = float(self.head_dim ** -0.5)

        self.q_proj = tf.keras.layers.Dense(embed_dim, name=f"{name}_q")
        self.k_proj = tf.keras.layers.Dense(embed_dim, name=f"{name}_k")
        self.v_proj = tf.keras.layers.Dense(embed_dim, name=f"{name}_v")
        self.out_proj = tf.keras.layers.Conv2D(embed_dim, 1, name=f"{name}_out")

    def call(self, query, key, value):
        # query: (1, Nq, D), key/value: (1, Nk, D)
        nq = query.shape[1]
        nk = key.shape[1]
        h = self.num_heads
        dh = self.head_dim

        q = tf.transpose(tf.reshape(self.q_proj(query), [1, nq, h, dh]), [0, 2, 1, 3])  # (1, H, Nq, dh)
        k = tf.transpose(tf.reshape(self.k_proj(key), [1, nk, h, dh]), [0, 2, 3, 1])    # (1, H, dh, Nk)
        v = tf.transpose(tf.reshape(self.v_proj(value), [1, nk, h, dh]), [0, 2, 1, 3])  # (1, H, Nk, dh)

        attn = tf.linalg.matmul(q, k) * self.scale  # (1, H, Nq, Nk)
        attn = tf.nn.softmax(attn, axis=-1)
        out = tf.linalg.matmul(attn, v)             # (1, H, Nq, dh)
        out = tf.transpose(out, [0, 2, 1, 3])       # (1, Nq, H, dh)
        return _project_tokens(self.out_proj, out, nq, self.embed_dim)

    def load_from_pt(self, pt_mha):
        _copy_linear(pt_mha.q_proj, self.q_proj)
        _copy_linear(pt_mha.k_proj, self.k_proj)
        _copy_linear(pt_mha.v_proj, self.v_proj)
        _copy_linear_1x1(pt_mha.out_proj, self.out_proj)


class TFPriorAdaptAttention(tf.keras.layers.Layer):
    """
    Cross-attention whose QUERY is the constant prior bank Q (values = image tokens).

    Written naively, the converter folds q = Wq*Q into a constant and emits
    BATCH_MATMUL(CONST q, runtime k). The TFLite GPU delegate rejects that op
    ("BATCH_MATMUL: Not supported batched mat mul case"), so the WHOLE model fails to
    load on GPU on every device. Because q is constant, the attention logits are just a
    linear map of the tokens:
        logits[h, q, n] = scale * <q_const[h, q], Wk_h * token_n + bk_h>
    i.e. one Dense(D -> H*Nq) with precomputed weights: same maths, GPU-friendly.
    """

    def __init__(self, embed_dim: int, num_heads: int, num_queries: int, name: str):
        super().__init__(name=name)
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.num_queries = num_queries
        self.logit_proj = tf.keras.layers.Dense(num_heads * num_queries, name=f"{name}_logits")
        self.v_proj = tf.keras.layers.Dense(embed_dim, name=f"{name}_v")
        self.out_proj = tf.keras.layers.Conv2D(embed_dim, 1, name=f"{name}_out")

    def call(self, tokens):
        nk, h, nq, dh = tokens.shape[1], self.num_heads, self.num_queries, self.head_dim
        logits = tf.reshape(self.logit_proj(tokens), [1, nk, h, nq])
        attn = tf.nn.softmax(tf.transpose(logits, [0, 2, 3, 1]), axis=-1)    # (1, H, Nq, Nk)
        v = tf.transpose(tf.reshape(self.v_proj(tokens), [1, nk, h, dh]), [0, 2, 1, 3])
        out = tf.transpose(tf.linalg.matmul(attn, v), [0, 2, 1, 3])          # (1, Nq, H, dh)
        return _project_tokens(self.out_proj, out, nq, self.embed_dim)

    def load_from_pt(self, pt_mha, pt_norm, pt_queries):
        h, dh, nq = self.num_heads, self.head_dim, self.num_queries
        with torch.no_grad():
            q = pt_mha.q_proj(pt_norm(pt_queries))[0].view(nq, h, dh).double()   # (Nq, H, dh)
            wk = pt_mha.k_proj.weight.view(h, dh, self.embed_dim).double()       # (H, dh, D)
            bk = pt_mha.k_proj.bias.view(h, dh).double()
            kernel = torch.einsum("qhe,hed->dhq", q, wk).reshape(self.embed_dim, h * nq) * pt_mha.scale
            bias = torch.einsum("qhe,he->hq", q, bk).reshape(h * nq) * pt_mha.scale
        self.logit_proj.set_weights([kernel.float().numpy(), bias.float().numpy()])
        _copy_linear(pt_mha.v_proj, self.v_proj)
        _copy_linear_1x1(pt_mha.out_proj, self.out_proj)


class TFTransformerEncoderLayer(tf.keras.layers.Layer):
    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, name: str, use_barrier: bool = False):
        super().__init__(name=name)
        self.use_barrier = use_barrier
        self.norm1 = tf.keras.layers.LayerNormalization(axis=-1, epsilon=1e-5, name=f"{name}_n1")
        self.self_attn = TFMultiHeadAttention(embed_dim, num_heads, name=f"{name}_sa")
        self.norm2 = tf.keras.layers.LayerNormalization(axis=-1, epsilon=1e-5, name=f"{name}_n2")
        self.ffn_fc1 = tf.keras.layers.Dense(ffn_dim, activation=None, name=f"{name}_fc1")
        self.ffn_fc2 = tf.keras.layers.Dense(embed_dim, name=f"{name}_fc2")

    def call(self, x):
        barrier = _cpu_barrier if self.use_barrier else (lambda t: t)
        h = barrier(self.norm1(x))
        x = barrier(x + self.self_attn(h, h, h))
        h2 = self.norm2(x)
        return barrier(x + self.ffn_fc2(tf.nn.leaky_relu(self.ffn_fc1(h2), alpha=0.1)))

    def load_from_pt(self, pt_layer):
        _copy_ln(pt_layer.norm1, self.norm1)
        self.self_attn.load_from_pt(pt_layer.self_attn)
        _copy_ln(pt_layer.norm2, self.norm2)
        _copy_linear(pt_layer.ffn_fc1, self.ffn_fc1)
        _copy_linear(pt_layer.ffn_fc2, self.ffn_fc2)


class TFTransformerDecoderLayer(tf.keras.layers.Layer):
    def __init__(self, embed_dim: int, num_heads: int, ffn_dim: int, name: str, use_barrier: bool = False):
        super().__init__(name=name)
        self.use_barrier = use_barrier
        self.norm1 = tf.keras.layers.LayerNormalization(axis=-1, epsilon=1e-5, name=f"{name}_n1")
        self.self_attn = TFMultiHeadAttention(embed_dim, num_heads, name=f"{name}_sa")
        self.norm2 = tf.keras.layers.LayerNormalization(axis=-1, epsilon=1e-5, name=f"{name}_n2")
        self.prior_norm = tf.keras.layers.LayerNormalization(axis=-1, epsilon=1e-5, name=f"{name}_pn")
        self.cross_attn = TFMultiHeadAttention(embed_dim, num_heads, name=f"{name}_ca")
        self.norm3 = tf.keras.layers.LayerNormalization(axis=-1, epsilon=1e-5, name=f"{name}_n3")
        self.ffn_fc1 = tf.keras.layers.Dense(ffn_dim, activation=None, name=f"{name}_fc1")
        self.ffn_fc2 = tf.keras.layers.Dense(embed_dim, name=f"{name}_fc2")

    def call(self, x, prior_q):
        barrier = _cpu_barrier if self.use_barrier else (lambda t: t)
        h = barrier(self.norm1(x))
        x = barrier(x + self.self_attn(h, h, h))
        hq = barrier(self.norm2(x))
        hp = barrier(self.prior_norm(prior_q))
        x = barrier(x + self.cross_attn(hq, hp, hp))
        h3 = self.norm3(x)
        x = x + self.ffn_fc2(tf.nn.leaky_relu(self.ffn_fc1(h3), alpha=0.1))
        return x

    def load_from_pt(self, pt_layer):
        _copy_ln(pt_layer.norm1, self.norm1)
        self.self_attn.load_from_pt(pt_layer.self_attn)
        _copy_ln(pt_layer.norm2, self.norm2)
        _copy_ln(pt_layer.prior_norm, self.prior_norm)
        self.cross_attn.load_from_pt(pt_layer.cross_attn)
        _copy_ln(pt_layer.norm3, self.norm3)
        _copy_linear(pt_layer.ffn_fc1, self.ffn_fc1)
        _copy_linear(pt_layer.ffn_fc2, self.ffn_fc2)


class TFTAPENet(tf.keras.Model):
    """Exact TensorFlow NHWC mirror of PyTorch TAPENet for clean FP32 TFLite export."""

    def __init__(self, cfg: TAPENetConfig, partial_gpu_mode: bool = False):
        super().__init__()
        self.cfg = cfg
        self.partial_gpu_mode = partial_gpu_mode
        c0, c1, c2, c3, D = cfg.base_channels, cfg.c1, cfg.c2, cfg.c3, cfg.embed_dim
        ffn_dim = D * cfg.ffn_ratio
        G = cfg.token_grid

        # Stride-2 convs in PyTorch use padding=1 (symmetric 1px on all sides)
        self.enc_stem1 = tf.keras.layers.Conv2D(c0, 3, padding="same", activation=None, name="enc_stem1")
        self.enc_stem2 = tf.keras.layers.Conv2D(c0, 3, padding="same", activation=None, name="enc_stem2")
        self.enc_res0 = TFResConvBlock(c0, "enc_res0")

        self.pad1 = tf.keras.layers.ZeroPadding2D(padding=((1, 1), (1, 1)))
        self.down1 = tf.keras.layers.Conv2D(c1, 3, strides=2, padding="valid", activation=None, name="down1")
        self.enc_res1 = TFResConvBlock(c1, "enc_res1")

        self.pad2 = tf.keras.layers.ZeroPadding2D(padding=((1, 1), (1, 1)))
        self.down2 = tf.keras.layers.Conv2D(c2, 3, strides=2, padding="valid", activation=None, name="down2")
        self.enc_res2 = TFResConvBlock(c2, "enc_res2")

        self.pad3 = tf.keras.layers.ZeroPadding2D(padding=((1, 1), (1, 1)))
        self.down3 = tf.keras.layers.Conv2D(c3, 3, strides=2, padding="valid", activation=None, name="down3")
        self.enc_res3 = TFResConvBlock(c3, "enc_res3")

        self.pad4 = tf.keras.layers.ZeroPadding2D(padding=((1, 1), (1, 1)))
        self.down4 = tf.keras.layers.Conv2D(D, 3, strides=2, padding="valid", activation=None, name="down4")

        self.pos_embed = self.add_weight(
            name="pos_embed", shape=(1, G * G, D), initializer="zeros", trainable=False
        )
        self.transformer_encoder = [
            TFTransformerEncoderLayer(D, cfg.num_heads, ffn_dim, f"t_enc_{i}", use_barrier=partial_gpu_mode)
            for i in range(cfg.num_enc_layers)
        ]

        self.prior_queries = self.add_weight(
            name="prior_queries", shape=(1, cfg.num_prior_queries, D), initializer="zeros", trainable=False
        )
        self.prior_adapt_attn = TFPriorAdaptAttention(
            D, cfg.num_heads, cfg.num_prior_queries, "prior_adapt_attn"
        )

        self.transformer_decoder = [
            TFTransformerDecoderLayer(D, cfg.num_heads, ffn_dim, f"t_dec_{i}", use_barrier=partial_gpu_mode)
            for i in range(cfg.num_dec_layers)
        ]
        self.dec_token_norm = tf.keras.layers.LayerNormalization(axis=-1, epsilon=1e-5, name="dec_token_norm")

        self.up4_fuse = tf.keras.layers.Conv2D(c3, 3, padding="same", activation=None, name="up4_fuse")
        self.dec_res3 = TFResConvBlock(c3, "dec_res3")

        self.up3_fuse = tf.keras.layers.Conv2D(c2, 3, padding="same", activation=None, name="up3_fuse")
        self.dec_res2 = TFResConvBlock(c2, "dec_res2")

        self.up2_fuse = tf.keras.layers.Conv2D(c1, 3, padding="same", activation=None, name="up2_fuse")
        self.dec_res1 = TFResConvBlock(c1, "dec_res1")

        self.up1_fuse = tf.keras.layers.Conv2D(c0, 3, padding="same", activation=None, name="up1_fuse")
        self.dec_res0 = TFResConvBlock(c0, "dec_res0")

        self.dec_head1 = tf.keras.layers.Conv2D(c0, 3, padding="same", activation=None, name="dec_head1")
        self.dec_head2 = tf.keras.layers.Conv2D(cfg.out_channels, 3, padding="same", activation=None, name="dec_head2")

    @staticmethod
    def _bilinear_up2x(x, target_h: int, target_w: int):
        # Matches PyTorch F.interpolate(..., mode='bilinear', align_corners=False)
        return tf.compat.v1.image.resize_bilinear(
            x, size=[target_h, target_w], align_corners=False, half_pixel_centers=True
        )

    def call(self, x):
        # x: (1, 256, 256, 3) NHWC float32
        G = self.cfg.token_grid
        D = self.cfg.embed_dim

        e0 = tf.nn.leaky_relu(self.enc_stem2(tf.nn.leaky_relu(self.enc_stem1(x), alpha=0.1)), alpha=0.1)
        s0 = self.enc_res0(e0)                                                      # (1, 256, 256, c0)
        s1 = self.enc_res1(tf.nn.leaky_relu(self.down1(self.pad1(s0)), alpha=0.1))  # (1, 128, 128, c1)
        s2 = self.enc_res2(tf.nn.leaky_relu(self.down2(self.pad2(s1)), alpha=0.1))  # (1, 64, 64, c2)
        s3 = self.enc_res3(tf.nn.leaky_relu(self.down3(self.pad3(s2)), alpha=0.1))  # (1, 32, 32, c3)
        b4 = tf.nn.leaky_relu(self.down4(self.pad4(s3)), alpha=0.1)                 # (1, 16, 16, D)

        # Partial variant: barriers cut the transformer into pieces smaller than the CNN decoder,
        # so the decoder (the bulk of the FLOPs) runs on GPU and encoder + transformer on CPU.
        if self.partial_gpu_mode:
            b4 = _cpu_barrier(b4)
        tokens = tf.reshape(b4, [1, G * G, D]) + self.pos_embed

        for layer in self.transformer_encoder:
            tokens = layer(tokens)

        q_bank = self.prior_queries
        prior_q = self.prior_adapt_attn(tokens) + q_bank
        if self.partial_gpu_mode:
            prior_q = _cpu_barrier(prior_q)

        dec_tokens = tokens
        for layer in self.transformer_decoder:
            dec_tokens = layer(dec_tokens, prior_q)
        dec_tokens = self.dec_token_norm(dec_tokens)

        d4 = tf.reshape(dec_tokens, [1, G, G, D])
        if self.partial_gpu_mode:
            d4 = _cpu_barrier(d4)

        u3 = self._bilinear_up2x(d4, 32, 32)
        d3 = self.dec_res3(tf.nn.leaky_relu(self.up4_fuse(tf.concat([u3, s3], axis=-1)), alpha=0.1))

        u2 = self._bilinear_up2x(d3, 64, 64)
        d2 = self.dec_res2(tf.nn.leaky_relu(self.up3_fuse(tf.concat([u2, s2], axis=-1)), alpha=0.1))

        u1 = self._bilinear_up2x(d2, 128, 128)
        d1 = self.dec_res1(tf.nn.leaky_relu(self.up2_fuse(tf.concat([u1, s1], axis=-1)), alpha=0.1))

        u0 = self._bilinear_up2x(d1, 256, 256)
        d0 = self.dec_res0(tf.nn.leaky_relu(self.up1_fuse(tf.concat([u0, s0], axis=-1)), alpha=0.1))

        res = self.dec_head2(tf.nn.leaky_relu(self.dec_head1(d0), alpha=0.1))
        out = tf.clip_by_value(x + res, 0.0, 1.0)
        return out

    def load_from_pt(self, pt_model: TAPENet):
        # Build graph first with a dummy call
        _ = self(tf.zeros((1, 256, 256, 3), dtype=tf.float32))

        _copy_conv(pt_model.enc_stem1, self.enc_stem1)
        _copy_conv(pt_model.enc_stem2, self.enc_stem2)
        self.enc_res0.load_from_pt(pt_model.enc_res0)
        _copy_conv(pt_model.down1, self.down1)
        self.enc_res1.load_from_pt(pt_model.enc_res1)
        _copy_conv(pt_model.down2, self.down2)
        self.enc_res2.load_from_pt(pt_model.enc_res2)
        _copy_conv(pt_model.down3, self.down3)
        self.enc_res3.load_from_pt(pt_model.enc_res3)
        _copy_conv(pt_model.down4, self.down4)

        self.pos_embed.assign(pt_model.pos_embed.detach().cpu().numpy())
        for tf_l, pt_l in zip(self.transformer_encoder, pt_model.transformer_encoder):
            tf_l.load_from_pt(pt_l)

        self.prior_queries.assign(pt_model.prior_queries.detach().cpu().numpy())
        self.prior_adapt_attn.load_from_pt(
            pt_model.prior_adapt_attn, pt_model.prior_adapt_norm, pt_model.prior_queries
        )

        for tf_l, pt_l in zip(self.transformer_decoder, pt_model.transformer_decoder):
            tf_l.load_from_pt(pt_l)
        _copy_ln(pt_model.dec_token_norm, self.dec_token_norm)

        _copy_conv(pt_model.up4_fuse, self.up4_fuse)
        self.dec_res3.load_from_pt(pt_model.dec_res3)
        _copy_conv(pt_model.up3_fuse, self.up3_fuse)
        self.dec_res2.load_from_pt(pt_model.dec_res2)
        _copy_conv(pt_model.up2_fuse, self.up2_fuse)
        self.dec_res1.load_from_pt(pt_model.dec_res1)
        _copy_conv(pt_model.up1_fuse, self.up1_fuse)
        self.dec_res0.load_from_pt(pt_model.dec_res0)

        _copy_conv(pt_model.dec_head1, self.dec_head1)
        _copy_conv(pt_model.dec_head2, self.dec_head2)


def _assert_gpu_friendly(interp: tf.lite.Interpreter):
    """GPU delegate only accepts BATCH_MATMUL with two runtime inputs (or a 2D constant rhs)."""
    ops = interp._get_ops_details()
    runtime = {int(o) for op in ops for o in op["outputs"]}
    runtime |= {int(d["index"]) for d in interp.get_input_details()}
    bad = [
        i for i, op in enumerate(ops)
        if op["op_name"] == "BATCH_MATMUL" and any(int(x) not in runtime for x in op["inputs"])
    ]
    assert not bad, f"BATCH_MATMUL with constant input at ops {bad}: GPU delegate would reject the model"
    shapes = {int(t["index"]): t["shape"] for t in interp.get_tensor_details()}
    batched = [i for i, op in enumerate(ops) for o in op["outputs"] if len(shapes[int(o)]) and shapes[int(o)][0] != 1]
    assert not batched, f"Ops {batched} produce tensors with batch != 1"


def _assert_partial_split(interp: tf.lite.Interpreter):
    """
    Replays how TFLite groups supported nodes and checks that the group the GPU delegate will take
    (the largest one) is the CNN decoder, using only ops that its OpenGL backend also supports.
    """
    ops = interp._get_ops_details()
    maker = {int(t): i for i, op in enumerate(ops) for t in op["outputs"]}
    deps = [{maker[int(t)] for t in op["inputs"] if int(t) in maker} for op in ops]
    done, groups = set(), []
    while len(done) < len(ops):
        kind, group, grew = None, [], True
        while grew:
            grew = False
            for i, op in enumerate(ops):
                if i in done or not deps[i] <= done:
                    continue
                supported = op["op_name"] != "REVERSE_V2"
                kind = supported if kind is None else kind
                if supported == kind:
                    done.add(i)
                    group.append(i)
                    grew = True
        if kind:
            groups.append(group)
    largest = max(groups, key=len)
    names = {ops[i]["op_name"] for i in largest}
    print(f"  GPU part: {len(largest)}/{len(ops)} ops {sorted(names)}, next largest {sorted(map(len, groups))[-2]}")
    assert "RESIZE_BILINEAR" in names, "Largest group is not the CNN decoder"
    assert not names & {"MEAN", "TRANSPOSE", "BATCH_MATMUL"}, "GPU part has ops missing in the OpenGL backend"


def export_tape_to_tflite(pt_ckpt: Path, export_dir: Path):
    export_dir.mkdir(parents=True, exist_ok=True)
    ckpt = torch.load(pt_ckpt, map_location="cpu", weights_only=False)
    cfg = TAPENetConfig(**ckpt["config"])
    pt_model = TAPENet(cfg)
    pt_model.load_state_dict(ckpt["model_state_dict"])
    pt_model.eval()

    # Reference random input for exact parity verification
    rng = np.random.default_rng(123)
    sample_nhwc = rng.random((1, 256, 256, 3), dtype=np.float32)
    sample_nchw = sample_nhwc.transpose(0, 3, 1, 2)
    with torch.no_grad():
        pt_out = pt_model(torch.from_numpy(sample_nchw)).numpy().transpose(0, 2, 3, 1)

    for variant_name, partial_flag in [
        ("tape_fp32_256.tflite", False),
        ("tape_partial_gpu_fp32_256.tflite", True),
    ]:
        tf_model = TFTAPENet(cfg, partial_gpu_mode=partial_flag)
        tf_model.load_from_pt(pt_model)

        from tensorflow.python.framework.convert_to_constants import (
            convert_variables_to_constants_v2,
        )

        @tf.function(input_signature=[tf.TensorSpec(shape=[1, 256, 256, 3], dtype=tf.float32, name="input_image")])
        def serve(img):
            return tf_model(img)

        concrete_fn = serve.get_concrete_function()
        frozen_fn = convert_variables_to_constants_v2(concrete_fn)
        converter = tf.lite.TFLiteConverter.from_concrete_functions([frozen_fn])
        # Pure FP32 (no quantization) using built-in TFLite ops only
        converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
        tflite_bytes = converter.convert()

        out_path = export_dir / variant_name
        out_path.write_bytes(tflite_bytes)

        # Verify with TFLite Interpreter
        interp = tf.lite.Interpreter(
            model_path=str(out_path),
            experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
        )
        interp.allocate_tensors()
        in_det = interp.get_input_details()[0]
        out_det = interp.get_output_details()[0]
        interp.set_tensor(in_det["index"], sample_nhwc)
        interp.invoke()
        tflite_out = interp.get_tensor(out_det["index"])
        max_diff = float(np.max(np.abs(pt_out - tflite_out)))
        mean_diff = float(np.mean(np.abs(pt_out - tflite_out)))

        # Inspect op types inside the TFLite graph
        ops = sorted({op["op_name"] for op in interp._get_ops_details()})
        _assert_gpu_friendly(interp)
        if partial_flag:
            _assert_partial_split(interp)
        print(f"[Export] {variant_name}: {out_path.stat().st_size / (1024*1024):.2f} MB")
        print(f"         Input:  shape={in_det['shape'].tolist()}, dtype={in_det['dtype']}")
        print(f"         Output: shape={out_det['shape'].tolist()}, dtype={out_det['dtype']}")
        print(f"         Parity vs PyTorch: max_abs_diff={max_diff:.6e}, mean_abs_diff={mean_diff:.6e}")
        print(f"         Ops ({len(ops)}): {', '.join(ops)}")
        assert max_diff < 1e-4, f"Parity mismatch too high: {max_diff}"


def export_yolo_models(export_dir: Path):
    import sys
    import types

    # Shim ai_edge_litert.interpreter using tf.lite.Interpreter on Windows
    if "ai_edge_litert.interpreter" not in sys.modules:
        pkg = types.ModuleType("ai_edge_litert")
        sub = types.ModuleType("ai_edge_litert.interpreter")
        sub.Interpreter = tf.lite.Interpreter
        pkg.interpreter = sub
        sys.modules["ai_edge_litert"] = pkg
        sys.modules["ai_edge_litert.interpreter"] = sub

    import onnx2tf
    import onnx2tf.onnx2tf as _o2t_mod
    import onnx2tf.utils.common_functions as _o2t_cf

    # Prevent onnx2tf from trying to download remote calibration npy when exporting FP32 offline
    _dummy_calib = lambda *a, **kw: np.zeros((1, 224, 224, 3), dtype=np.float32)
    _o2t_cf.download_test_image_data = _dummy_calib
    _o2t_mod.download_test_image_data = _dummy_calib

    export_dir.mkdir(parents=True, exist_ok=True)
    for pt_name, target_name in [
        ("yolov8n.pt", "yolov8n_det_fp32.tflite"),
        ("yolov8n-seg.pt", "yolov8n_seg_fp32.tflite"),
    ]:
        target_path = export_dir / target_name
        if target_path.exists():
            print(f"[YOLO Export] Already exists: {target_path}", flush=True)
            continue
        print(f"[YOLO Export] Exporting {pt_name} -> ONNX -> {target_name} (FP32, imgsz=640)...", flush=True)
        model = YOLO(pt_name)
        onnx_path = Path(model.export(format="onnx", imgsz=640, opset=17, simplify=True, dynamic=False))
        tf_out_dir = export_dir / f"_tmp_{onnx_path.stem}_tf"
        if tf_out_dir.exists():
            shutil.rmtree(tf_out_dir)

        onnx2tf.convert(
            input_onnx_file_path=str(onnx_path),
            output_folder_path=str(tf_out_dir),
            non_verbose=True,
            output_signaturedefs=True,
        )

        # onnx2tf emits <stem>_float32.tflite directly inside tf_out_dir
        fp32_candidates = list(tf_out_dir.glob("*float32.tflite"))
        if fp32_candidates:
            shutil.copy2(fp32_candidates[0], target_path)
        else:
            converter = tf.lite.TFLiteConverter.from_saved_model(str(tf_out_dir))
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
            target_path.write_bytes(converter.convert())

        shutil.rmtree(tf_out_dir, ignore_errors=True)

        interp = tf.lite.Interpreter(model_path=str(target_path))
        interp.allocate_tensors()
        print(f"[YOLO Export] {target_name}: {target_path.stat().st_size / (1024*1024):.2f} MB", flush=True)
        for d in interp.get_input_details():
            print(f"         Input:  shape={d['shape'].tolist()}, dtype={d['dtype']}", flush=True)
        for d in interp.get_output_details():
            print(f"         Output: shape={d['shape'].tolist()}, dtype={d['dtype']}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-tape", action="store_true", help="skip the (slow) YOLO export")
    parser.add_argument("--checkpoint", default="checkpoints/real/best.pt", help="TAPE weights, relative to this folder")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    ckpt_path = project_root / args.checkpoint
    export_dir = project_root / "exported_models"

    export_tape_to_tflite(ckpt_path, export_dir)
    if not args.only_tape:
        export_yolo_models(export_dir)


if __name__ == "__main__":
    main()
