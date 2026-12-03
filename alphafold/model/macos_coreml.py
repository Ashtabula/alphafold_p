# Copyright 2026 AlphaFold macOS Apple Silicon Port
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Core ML / Apple Neural Engine (ANE) subgraph acceleration and inspection.

Translates AlphaFold 2 Haiku module parameters directly into Core ML MLProgram
subgraphs (preserving original model architecture and pretrained weights),
inspects actual backend placement via MLComputePlan, and provides an optional
CoreMLHybridRuntime with automatic JAX CPU fallback for RunModel inference.
"""

from __future__ import annotations

import contextlib
import contextvars
import gc
import hashlib
import os
import pathlib
import shutil
import tempfile
import time
import traceback
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import coremltools as ct
from coremltools.converters.mil import Builder as mb
from coremltools.converters.mil.mil import types
from coremltools.models.compute_plan import MLComputePlan
import numpy as np


LAYER_NORM_EPS = 1e-5
SOFTMAX_MASK_VALUE = -1e4  # Safe for fp16 and fp32 while zeroing masked probs.
DEFAULT_ATTN_MASK_MAX_ELEMENTS = 64 * 1024 * 1024
DEFAULT_OPM_OUTER_MAX_ELEMENTS = 64 * 1024 * 1024

_ACTIVE_RUNTIME: contextvars.ContextVar[Optional["CoreMLHybridRuntime"]] = (
    contextvars.ContextVar("alphafold_macos_coreml_runtime", default=None)
)


def _as_f32(arr: Any) -> np.ndarray:
  return np.asarray(arr, dtype=np.float32)


def _as_c_f32(arr: Any) -> np.ndarray:
  return np.array(arr, dtype=np.float32, copy=True, order="C")


def _mil_layer_norm_last(x, scale, offset, eps: float = LAYER_NORM_EPS):
  """Last-axis LayerNorm in Core ML MIL for runtime-parameterized GPU graphs."""
  mean = mb.reduce_mean(x=x, axes=[-1], keep_dims=True)
  diff = mb.sub(x=x, y=mean)
  var = mb.reduce_mean(x=mb.mul(x=diff, y=diff), axes=[-1], keep_dims=True)
  inv_std = mb.rsqrt(x=mb.add(x=var, y=np.float32(eps)))
  return mb.add(x=mb.mul(x=mb.mul(x=diff, y=inv_std), y=scale), y=offset)


def _protected_extra_layer_norm(prefix):
  """Name every operation in a selective FP32 LayerNorm."""
  from itertools import count
  names = count()
  diff_name, eps_name, inverse_name = (
      ("centered", "epsilon", "rsqrt") if prefix == "fp32_pair_norm_"
      else ("difference", "variance_plus_epsilon", "inverse"))

  def layer_norm(x, scale, offset):
    tag = f"{prefix}{next(names)}_"
    mean = mb.reduce_mean(x=x, axes=[-1], keep_dims=True, name=tag+"mean")
    diff = mb.sub(x=x, y=mean, name=tag+diff_name)
    square = mb.mul(x=diff, y=diff, name=tag+"square")
    var = mb.reduce_mean(x=square, axes=[-1], keep_dims=True, name=tag+"variance")
    adjusted = mb.add(x=var, y=np.float32(LAYER_NORM_EPS), name=tag+eps_name)
    inv = mb.rsqrt(x=adjusted, name=tag+inverse_name)
    normalized = mb.mul(x=diff, y=inv, name=tag+"normalized")
    scaled = mb.mul(x=normalized, y=scale, name=tag+"scale")
    return mb.add(x=scaled, y=offset, name=tag+"offset")

  return layer_norm


def _mil_linear_param(x, w, b=None):
  y = mb.matmul(x=x, y=w)
  if b is not None:
    y = mb.add(x=y, y=b)
  return y


def _mil_sdpa_with_all_masked_mean(query, key, value, attn_mask, key_mask):
  """Match JAX's uniform softmax when every key is masked.

  An additive finite mask preserves QK/pair-bias differences on empty rows.
  JAX replaces every logit with the same constant there, so its context is
  the unweighted mean of V (including nonzero padded activations).
  """
  context = mb.scaled_dot_product_attention(
      query=query, key=key, value=value, attn_mask=attn_mask)
  has_keys = mb.greater(
      x=mb.reduce_sum(x=key_mask, axes=[-1], keep_dims=True),
      y=np.float32(0.0))
  mean_value = mb.reduce_mean(x=value, axes=[-2], keep_dims=True)
  return mb.select(cond=has_keys, a=context, b=mean_value)


def default_attention_tile_size(
    batch: int,
    num_heads: int,
    seq_len: int,
    *,
    max_mask_elements: Optional[int] = None,
) -> int:
  """Select exact batch-axis tile size bounding [tile_b, H, L, L] mask broadcast."""
  b, h, l = int(batch), int(num_heads), int(seq_len)
  if min(b, h, l) < 1:
    raise ValueError("Attention dimensions must be positive")
  limit = int(DEFAULT_ATTN_MASK_MAX_ELEMENTS if max_mask_elements is None else max_mask_elements)
  per_batch = h * l * l
  if b * per_batch <= limit:
    return b
  return max(1, min(b, limit // per_batch))


def default_opm_tile_size(
    num_res: int,
    c_outer: int,
    *,
    max_outer_elements: Optional[int] = None,
) -> int:
  """Select exact output-residue tile size bounding [tile_i, Co, N, Co] outer product."""
  n, co = int(num_res), int(c_outer)
  if min(n, co) < 1:
    raise ValueError("OPM dimensions must be positive")
  limit = int(DEFAULT_OPM_OUTER_MAX_ELEMENTS if max_outer_elements is None else max_outer_elements)
  per_row = n * co * co
  if n * per_row <= limit:
    return n
  return max(1, min(n, limit // per_row))


def _mil_tiled_sdpa_with_all_masked_mean(
    query,
    key,
    value,
    m_bias,
    nb_bias,
    key_mask,
    *,
    tile_size: Optional[int] = None,
    explicit: bool = False,
):
  """Exact SDPA with all-masked fallback, tiling batch axis when pair bias broadcasts.

  Every key/value along L and the complete softmax domain are retained for every
  batch slice. Only the independent batch axis B is sliced so [tile_b, H, L, L]
  never materializes the full [B, H, L, L] broadcast mask at once.
  """
  b, h, l, d = (int(x) for x in query.shape)
  attention = (_mil_explicit_attention_with_all_masked_mean if explicit
               else _mil_sdpa_with_all_masked_mean)
  tile = default_attention_tile_size(b, h, l) if tile_size is None else int(tile_size)
  if tile < 1:
    raise ValueError("Attention tile size must be positive")
  if nb_bias is None or tile >= b:
    attn_mask = m_bias if nb_bias is None else mb.add(x=m_bias, y=nb_bias)
    return attention(query, key, value, attn_mask, key_mask)
  tiles = []
  for b0 in range(0, b, tile):
    b1 = min(b0 + tile, b)
    qt = mb.slice_by_index(x=query, begin=[b0, 0, 0, 0], end=[b1, h, l, d])
    kt = mb.slice_by_index(x=key, begin=[b0, 0, 0, 0], end=[b1, h, l, d])
    vt = mb.slice_by_index(x=value, begin=[b0, 0, 0, 0], end=[b1, h, l, d])
    mt = mb.slice_by_index(x=m_bias, begin=[b0, 0, 0, 0], end=[b1, 1, 1, l])
    kmt = mb.slice_by_index(x=key_mask, begin=[b0, 0, 0, 0], end=[b1, 1, 1, l])
    am = mb.add(x=mt, y=nb_bias)
    tiles.append(attention(qt, kt, vt, am, kmt))
  return mb.concat(values=tiles, axis=0)


def _mil_explicit_attention_with_all_masked_mean(query, key, value, attn_mask, key_mask):
  scaled = mb.mul(x=query, y=np.float32(query.shape[-1] ** -0.5), name="row_attention_scale")
  logits = mb.matmul(x=scaled, y=key, transpose_y=True, name="row_attention_qk")
  logits = mb.add(x=logits, y=attn_mask, name="row_attention_bias")
  weights = mb.softmax(x=logits, axis=-1, name="row_attention_softmax")
  context = mb.matmul(x=weights, y=value, name="row_attention_weighted_values")
  has_keys = mb.greater(x=mb.reduce_sum(x=key_mask, axes=[-1], keep_dims=True),
                        y=np.float32(0.0))
  mean = mb.reduce_mean(x=value, axes=[-2], keep_dims=True, name="row_attention_mean")
  return mb.select(cond=has_keys, a=context, b=mean, name="row_attention_select")


def _selective_fp16_precision(compute_precision: Any, *, protect_extra_norms=False) -> Any:
  if compute_precision == ct.precision.FLOAT16:
    protected = ("stable_triangle_", "stable_opm_")
    if protect_extra_norms:
      protected += ("fp32_extra_norm_", "fp32_pair_norm_")
    return ct.transform.FP16ComputePrecision(
        op_selector=lambda op: not op.name.startswith(protected)
    )
  return compute_precision


def _mil_tiled_opm_projection(
    left,
    right,
    op_ow,
    *,
    tile_size: Optional[int] = None,
):
  """Exact OPM contraction and projection tiled over output residue axis i.

  Contracts complete MSA axis S for every tile [i0:i1, N] and projects each
  [ti, N, Co*Co] tile by op_ow into [ti, N, Cz] before concatenation, avoiding
  materializing [N, Co, N, Co] or exceeding 32-bit element counts on long chains.
  Caller adds output bias once, divides by denominator, and adds residual.
  """
  s, n, co = (int(x) for x in left.shape)
  tile = default_opm_tile_size(n, co) if tile_size is None else int(tile_size)
  if tile < 1:
    raise ValueError("OPM tile size must be positive")
  left_t = mb.transpose(x=left, perm=[1, 2, 0])  # [N, Co, S]
  right_mat = mb.reshape(x=right, shape=[s, n * co])
  if tile >= n:
    left_mat = mb.reshape(x=left_t, shape=[n * co, s])
    outer = mb.matmul(x=left_mat, y=right_mat, name="stable_opm_outer")
    outer = mb.reshape(x=outer, shape=[n, co, n, co], name="stable_opm_reshape1")
    outer = mb.reshape(
        x=mb.transpose(x=outer, perm=[0, 2, 1, 3], name="stable_opm_transpose"),
        shape=[n, n, co * co],
        name="stable_opm_reshape2",
    )
    return mb.matmul(x=outer, y=op_ow, name="stable_opm_proj")
  tiles = []
  for idx, i0 in enumerate(range(0, n, tile)):
    i1 = min(i0 + tile, n)
    ti = i1 - i0
    lt = mb.slice_by_index(x=left_t, begin=[i0, 0, 0], end=[i1, co, s])
    lm = mb.reshape(x=lt, shape=[ti * co, s])
    outer = mb.matmul(x=lm, y=right_mat, name=f"stable_opm_outer_{idx}")
    outer = mb.reshape(x=outer, shape=[ti, co, n, co], name=f"stable_opm_reshape1_{idx}")
    outer = mb.reshape(
        x=mb.transpose(x=outer, perm=[0, 2, 1, 3], name=f"stable_opm_transpose_{idx}"),
        shape=[ti, n, co * co],
        name=f"stable_opm_reshape2_{idx}",
    )
    tiles.append(mb.matmul(x=outer, y=op_ow, name=f"stable_opm_proj_{idx}"))
  return mb.concat(values=tiles, axis=0, name="stable_opm_concat")


def build_parameterized_pair_stack_coreml(
    num_res: int,
    c_z: int = 128,
    c_hidden_tri_mul: int = 128,
    c_hidden_tri_att: int = 32,
    num_head: int = 4,
    c_hidden_trans: int = 512,
    compute_precision: Any = ct.precision.FLOAT16,
    compute_units: ct.ComputeUnit = ct.ComputeUnit.CPU_AND_GPU,
    tri_attn_tile: Optional[int] = None,
    protect_layer_norms: bool = False,
    skip_model_load: bool = False,
) -> ct.models.MLModel:
  """Compiles ONE runtime-parameterized Core ML MLProgram for the 5-op Pair Stack.

  Fuses triangle_multiplication_outgoing, triangle_multiplication_incoming,
  triangle_attention_starting_node, triangle_attention_ending_node, and
  pair_transition into a single compiled model reused across all Evoformer and
  Extra-MSA blocks (eliminating per-layer compilation and ANE bundle thrashing).
  """
  N = int(num_res)
  C = int(c_z)
  Cm = int(c_hidden_tri_mul)
  H = int(num_head)
  D = int(c_hidden_tri_att)
  HD = H * D
  Ct = int(c_hidden_trans)
  layer_norm = (_protected_extra_layer_norm("fp32_pair_norm_") if protect_layer_norms
                else _mil_layer_norm_last)

  def _tri_mul(
      pair_act, mask_3d, outgoing: bool,
      ln_s, ln_b, lp_w, lp_b, rp_w, rp_b, lg_w, lg_b, rg_w, rg_b,
      cln_s, cln_b, op_w, op_b, gb_w, gb_b,
  ):
    act = layer_norm(pair_act, ln_s, ln_b)
    input_act = act
    left = mb.mul(x=mask_3d, y=_mil_linear_param(act, lp_w, lp_b))
    right = mb.mul(x=mask_3d, y=_mil_linear_param(act, rp_w, rp_b))
    left = mb.mul(x=left, y=mb.sigmoid(x=_mil_linear_param(act, lg_w, lg_b)))
    right = mb.mul(x=right, y=mb.sigmoid(x=_mil_linear_param(act, rg_w, rg_b)))
    if outgoing:
      l_c = mb.transpose(x=left, perm=[2, 0, 1])
      r_c = mb.transpose(x=right, perm=[2, 1, 0])
      prefix = "stable_triangle_tmo"
    else:
      l_c = mb.transpose(x=right, perm=[2, 1, 0])
      r_c = mb.transpose(x=left, perm=[2, 0, 1])
      prefix = "stable_triangle_tmi"
    prod = mb.matmul(x=l_c, y=r_c, name=prefix + "_product")
    out = mb.transpose(x=prod, perm=[1, 2, 0], name=prefix + "_layout")
    mean = mb.reduce_mean(x=out, axes=[-1], keep_dims=True, name=prefix + "_mean")
    diff = mb.sub(x=out, y=mean, name=prefix + "_diff")
    square = mb.mul(x=diff, y=diff, name=prefix + "_square")
    var = mb.reduce_mean(x=square, axes=[-1], keep_dims=True, name=prefix + "_variance")
    inv = mb.rsqrt(x=mb.add(x=var, y=np.float32(LAYER_NORM_EPS), name=prefix + "_epsilon"), name=prefix + "_rsqrt")
    normed = mb.mul(x=diff, y=inv, name=prefix + "_normalized")
    out = mb.add(x=mb.mul(x=normed, y=cln_s, name=prefix + "_scale"), y=cln_b, name=prefix + "_offset")
    out = _mil_linear_param(out, op_w, op_b)
    gate = mb.sigmoid(x=_mil_linear_param(input_act, gb_w, gb_b))
    return mb.add(x=pair_act, y=mb.mul(x=out, y=gate))

  def _tri_att(
      pair_act, pair_mask, ending: bool,
      qn_s, qn_b, fb_w, q_w, k_w, v_w, g_w, g_b, o_w, o_b,
  ):
    pa = mb.transpose(x=pair_act, perm=[1, 0, 2]) if ending else pair_act
    pm = mb.transpose(x=pair_mask, perm=[1, 0]) if ending else pair_mask
    act = layer_norm(pa, qn_s, qn_b)
    nb_bias = mb.expand_dims(
        x=mb.transpose(x=mb.matmul(x=act, y=fb_w), perm=[2, 0, 1]), axes=[0]
    )
    m_bias = mb.expand_dims(
        x=mb.mul(x=mb.sub(x=pm, y=np.float32(1.0)), y=np.float32(-SOFTMAX_MASK_VALUE)),
        axes=[1, 2],
    )
    q = mb.transpose(x=mb.reshape(x=mb.matmul(x=act, y=q_w), shape=[N, N, H, D]), perm=[0, 2, 1, 3])
    k = mb.transpose(x=mb.reshape(x=mb.matmul(x=act, y=k_w), shape=[N, N, H, D]), perm=[0, 2, 1, 3])
    v = mb.transpose(x=mb.reshape(x=mb.matmul(x=act, y=v_w), shape=[N, N, H, D]), perm=[0, 2, 1, 3])
    weighted = _mil_tiled_sdpa_with_all_masked_mean(
        q, k, v, m_bias, nb_bias, mb.expand_dims(x=pm, axes=[1, 2]),
        tile_size=tri_attn_tile)
    weighted = mb.reshape(x=mb.transpose(x=weighted, perm=[0, 2, 1, 3]), shape=[N, N, HD])
    gate = mb.sigmoid(x=_mil_linear_param(act, g_w, g_b))
    out = _mil_linear_param(mb.mul(x=weighted, y=gate), o_w, o_b)
    if ending:
      out = mb.transpose(x=out, perm=[1, 0, 2])
    return mb.add(x=pair_act, y=out)

  def _pair_trans(pair_act, ln_s, ln_b, t1_w, t1_b, t2_w, t2_b):
    act = layer_norm(pair_act, ln_s, ln_b)
    act = mb.relu(x=_mil_linear_param(act, t1_w, t1_b))
    act = _mil_linear_param(act, t2_w, t2_b)
    return mb.add(x=pair_act, y=act)

  specs = [
      mb.TensorSpec(shape=(N, N, C), dtype=types.fp32),
      mb.TensorSpec(shape=(N, N), dtype=types.fp32),
      # tmo
      mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32),
      mb.TensorSpec(shape=(C, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(C, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(C, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(C, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, C), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32),
      mb.TensorSpec(shape=(C, C), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32),
      # tmi
      mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32),
      mb.TensorSpec(shape=(C, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(C, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(C, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(C, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, C), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32),
      mb.TensorSpec(shape=(C, C), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32),
      # tas
      mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32),
      mb.TensorSpec(shape=(C, H), dtype=types.fp32),
      mb.TensorSpec(shape=(C, HD), dtype=types.fp32), mb.TensorSpec(shape=(C, HD), dtype=types.fp32), mb.TensorSpec(shape=(C, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(C, HD), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(HD, C), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32),
      # tae
      mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32),
      mb.TensorSpec(shape=(C, H), dtype=types.fp32),
      mb.TensorSpec(shape=(C, HD), dtype=types.fp32), mb.TensorSpec(shape=(C, HD), dtype=types.fp32), mb.TensorSpec(shape=(C, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(C, HD), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(HD, C), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32),
      # pt
      mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32),
      mb.TensorSpec(shape=(C, Ct), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Ct), dtype=types.fp32),
      mb.TensorSpec(shape=(Ct, C), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, C), dtype=types.fp32),
  ]

  @mb.program(input_specs=specs, opset_version=ct.target.macOS15)
  def prog(
      pair_act, pair_mask,
      tmo_ln_s, tmo_ln_b, tmo_lp_w, tmo_lp_b, tmo_rp_w, tmo_rp_b,
      tmo_lg_w, tmo_lg_b, tmo_rg_w, tmo_rg_b, tmo_cln_s, tmo_cln_b,
      tmo_op_w, tmo_op_b, tmo_gb_w, tmo_gb_b,
      tmi_ln_s, tmi_ln_b, tmi_lp_w, tmi_lp_b, tmi_rp_w, tmi_rp_b,
      tmi_lg_w, tmi_lg_b, tmi_rg_w, tmi_rg_b, tmi_cln_s, tmi_cln_b,
      tmi_op_w, tmi_op_b, tmi_gb_w, tmi_gb_b,
      tas_qn_s, tas_qn_b, tas_fb_w, tas_q_w, tas_k_w, tas_v_w, tas_g_w, tas_g_b, tas_o_w, tas_o_b,
      tae_qn_s, tae_qn_b, tae_fb_w, tae_q_w, tae_k_w, tae_v_w, tae_g_w, tae_g_b, tae_o_w, tae_o_b,
      pt_ln_s, pt_ln_b, pt_t1_w, pt_t1_b, pt_t2_w, pt_t2_b,
  ):
    mask_3d = mb.expand_dims(x=pair_mask, axes=[-1])
    z = _tri_mul(
        pair_act, mask_3d, True,
        tmo_ln_s, tmo_ln_b, tmo_lp_w, tmo_lp_b, tmo_rp_w, tmo_rp_b,
        tmo_lg_w, tmo_lg_b, tmo_rg_w, tmo_rg_b, tmo_cln_s, tmo_cln_b,
        tmo_op_w, tmo_op_b, tmo_gb_w, tmo_gb_b,
    )
    z = _tri_mul(
        z, mask_3d, False,
        tmi_ln_s, tmi_ln_b, tmi_lp_w, tmi_lp_b, tmi_rp_w, tmi_rp_b,
        tmi_lg_w, tmi_lg_b, tmi_rg_w, tmi_rg_b, tmi_cln_s, tmi_cln_b,
        tmi_op_w, tmi_op_b, tmi_gb_w, tmi_gb_b,
    )
    z = _tri_att(
        z, pair_mask, False,
        tas_qn_s, tas_qn_b, tas_fb_w, tas_q_w, tas_k_w, tas_v_w,
        tas_g_w, tas_g_b, tas_o_w, tas_o_b,
    )
    z = _tri_att(
        z, pair_mask, True,
        tae_qn_s, tae_qn_b, tae_fb_w, tae_q_w, tae_k_w, tae_v_w,
        tae_g_w, tae_g_b, tae_o_w, tae_o_b,
    )
    z = _pair_trans(z, pt_ln_s, pt_ln_b, pt_t1_w, pt_t1_b, pt_t2_w, pt_t2_b)
    return mb.identity(x=z, name="out")

  prefixes = ("stable_triangle_", "fp32_pair_norm_") if protect_layer_norms else ("stable_triangle_",)
  precision_arg = (
      ct.transform.FP16ComputePrecision(
          op_selector=lambda op: not op.name.startswith(prefixes)
      )
      if compute_precision == ct.precision.FLOAT16
      else compute_precision
  )
  return ct.convert(
      prog,
      convert_to="mlprogram",
      minimum_deployment_target=ct.target.macOS15,
      compute_precision=precision_arg,
      compute_units=compute_units,
      skip_model_load=skip_model_load,
  )


def build_parameterized_msa_opm_coreml(
    num_seq: int,
    num_res: int,
    c_m: int = 256,
    c_z: int = 128,
    num_head: int = 8,
    c_head: int = 32,
    c_trans: int = 1024,
    c_outer: int = 32,
    compute_precision: Any = ct.precision.FLOAT16,
    compute_units: ct.ComputeUnit = ct.ComputeUnit.CPU_AND_GPU,
    row_attn_tile: Optional[int] = None,
    opm_tile: Optional[int] = None,
    skip_model_load: bool = False,
) -> ct.models.MLModel:
  """Compiles ONE runtime-parameterized Core ML MLProgram for MSA Stack + OPM."""
  S = int(num_seq)
  N = int(num_res)
  Cm = int(c_m)
  Cz = int(c_z)
  H = int(num_head)
  D = int(c_head)
  HD = H * D
  Ct = int(c_trans)
  Co = int(c_outer)

  specs = [
      mb.TensorSpec(shape=(S, N, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(S, N), dtype=types.fp32),
      mb.TensorSpec(shape=(N, N, Cz), dtype=types.fp32),
      # MSARowAttentionWithPairBias
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cz), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cz), dtype=types.fp32),
      mb.TensorSpec(shape=(Cz, H), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, HD), dtype=types.fp32), mb.TensorSpec(shape=(Cm, HD), dtype=types.fp32), mb.TensorSpec(shape=(Cm, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, HD), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(HD, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      # MSAColumnAttention
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, HD), dtype=types.fp32), mb.TensorSpec(shape=(Cm, HD), dtype=types.fp32), mb.TensorSpec(shape=(Cm, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, HD), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(HD, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      # MSATransition
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, Ct), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Ct), dtype=types.fp32),
      mb.TensorSpec(shape=(Ct, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      # OuterProductMean
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, Co), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Co), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, Co), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Co), dtype=types.fp32),
      mb.TensorSpec(shape=(Co * Co, Cz), dtype=types.fp32), mb.TensorSpec(shape=(1, 1, Cz), dtype=types.fp32),
  ]

  @mb.program(input_specs=specs, opset_version=ct.target.macOS15)
  def prog(
      msa_act, msa_mask, pair_act,
      mr_qn_s, mr_qn_b, mr_fn_s, mr_fn_b, mr_fb_w,
      mr_q_w, mr_k_w, mr_v_w, mr_g_w, mr_g_b, mr_o_w, mr_o_b,
      mc_qn_s, mc_qn_b,
      mc_q_w, mc_k_w, mc_v_w, mc_g_w, mc_g_b, mc_o_w, mc_o_b,
      mt_ln_s, mt_ln_b, mt_t1_w, mt_t1_b, mt_t2_w, mt_t2_b,
      op_ln_s, op_ln_b, op_lp_w, op_lp_b, op_rp_w, op_rp_b, op_ow, op_ob,
  ):
    act = _mil_layer_norm_last(msa_act, mr_qn_s, mr_qn_b)
    p_norm = _mil_layer_norm_last(pair_act, mr_fn_s, mr_fn_b)
    nb_bias = mb.expand_dims(
        x=mb.transpose(x=mb.matmul(x=p_norm, y=mr_fb_w), perm=[2, 0, 1]), axes=[0]
    )
    m_bias = mb.expand_dims(
        x=mb.mul(x=mb.sub(x=msa_mask, y=np.float32(1.0)), y=np.float32(-SOFTMAX_MASK_VALUE)),
        axes=[1, 2],
    )
    qr = mb.transpose(x=mb.reshape(x=mb.matmul(x=act, y=mr_q_w), shape=[S, N, H, D]), perm=[0, 2, 1, 3])
    kr = mb.transpose(x=mb.reshape(x=mb.matmul(x=act, y=mr_k_w), shape=[S, N, H, D]), perm=[0, 2, 1, 3])
    vr = mb.transpose(x=mb.reshape(x=mb.matmul(x=act, y=mr_v_w), shape=[S, N, H, D]), perm=[0, 2, 1, 3])
    wr = _mil_tiled_sdpa_with_all_masked_mean(
        qr, kr, vr, m_bias, nb_bias, mb.expand_dims(x=msa_mask, axes=[1, 2]),
        tile_size=row_attn_tile)
    wr = mb.reshape(x=mb.transpose(x=wr, perm=[0, 2, 1, 3]), shape=[S, N, HD])
    gr = mb.sigmoid(x=_mil_linear_param(act, mr_g_w, mr_g_b))
    msa = mb.add(x=msa_act, y=_mil_linear_param(mb.mul(x=wr, y=gr), mr_o_w, mr_o_b))

    msa_t = mb.transpose(x=msa, perm=[1, 0, 2])
    mask_t = mb.transpose(x=msa_mask, perm=[1, 0])
    act_c = _mil_layer_norm_last(msa_t, mc_qn_s, mc_qn_b)
    m_bias_c = mb.expand_dims(
        x=mb.mul(x=mb.sub(x=mask_t, y=np.float32(1.0)), y=np.float32(-SOFTMAX_MASK_VALUE)),
        axes=[1, 2],
    )
    qc = mb.transpose(x=mb.reshape(x=mb.matmul(x=act_c, y=mc_q_w), shape=[N, S, H, D]), perm=[0, 2, 1, 3])
    kc = mb.transpose(x=mb.reshape(x=mb.matmul(x=act_c, y=mc_k_w), shape=[N, S, H, D]), perm=[0, 2, 1, 3])
    vc = mb.transpose(x=mb.reshape(x=mb.matmul(x=act_c, y=mc_v_w), shape=[N, S, H, D]), perm=[0, 2, 1, 3])
    wc = _mil_sdpa_with_all_masked_mean(
        qc, kc, vc, m_bias_c, mb.expand_dims(x=mask_t, axes=[1, 2]))
    wc = mb.reshape(x=mb.transpose(x=wc, perm=[0, 2, 1, 3]), shape=[N, S, HD])
    gc_ = mb.sigmoid(x=_mil_linear_param(act_c, mc_g_w, mc_g_b))
    out_c = mb.transpose(x=_mil_linear_param(mb.mul(x=wc, y=gc_), mc_o_w, mc_o_b), perm=[1, 0, 2])
    msa = mb.add(x=msa, y=out_c)

    act_t = _mil_layer_norm_last(msa, mt_ln_s, mt_ln_b)
    act_t = mb.relu(x=_mil_linear_param(act_t, mt_t1_w, mt_t1_b))
    msa = mb.add(x=msa, y=_mil_linear_param(act_t, mt_t2_w, mt_t2_b))

    mask_3d = mb.expand_dims(x=msa_mask, axes=[-1])
    act_o = _mil_layer_norm_last(msa, op_ln_s, op_ln_b)
    left = mb.mul(x=mask_3d, y=_mil_linear_param(act_o, op_lp_w, op_lp_b))
    right = mb.mul(x=mask_3d, y=_mil_linear_param(act_o, op_rp_w, op_rp_b))
    opm = mb.add(x=_mil_tiled_opm_projection(left, right, op_ow, tile_size=opm_tile), y=op_ob, name="stable_opm_bias")
    norm = mb.matmul(x=mb.transpose(x=msa_mask, perm=[1, 0]), y=msa_mask, name="stable_opm_norm")
    norm = mb.expand_dims(x=mb.add(x=norm, y=np.float32(1e-3), name="stable_opm_eps"), axes=[-1], name="stable_opm_norm3")
    pair_out = mb.add(x=pair_act, y=mb.real_div(x=opm, y=norm, name="stable_opm_div"))
    return mb.identity(x=msa, name="msa_out"), mb.identity(x=pair_out, name="pair_out")

  return ct.convert(
      prog,
      convert_to="mlprogram",
      minimum_deployment_target=ct.target.macOS15,
      compute_precision=_selective_fp16_precision(compute_precision),
      compute_units=compute_units,
      skip_model_load=skip_model_load,
  )


def extract_pair_stack_weights(
    layer_params: Mapping[str, Mapping[str, Any]],
    prefix: str,
) -> Dict[str, np.ndarray]:
  """Extracts contiguous fp32 weight dict for build_parameterized_pair_stack_coreml."""
  def g(sub: str) -> Mapping[str, Any]:
    return _get_subparams(layer_params, prefix, sub)

  def v11(x: Any) -> np.ndarray:
    return _as_c_f32(x).reshape(1, 1, -1)

  def pack_tm(tag: str, name: str) -> Dict[str, np.ndarray]:
    return {
        f"{tag}_ln_s": v11(g(f"{name}/layer_norm_input")["scale"]),
        f"{tag}_ln_b": v11(g(f"{name}/layer_norm_input")["offset"]),
        f"{tag}_lp_w": _as_c_f32(g(f"{name}/left_projection")["weights"]),
        f"{tag}_lp_b": v11(g(f"{name}/left_projection")["bias"]),
        f"{tag}_rp_w": _as_c_f32(g(f"{name}/right_projection")["weights"]),
        f"{tag}_rp_b": v11(g(f"{name}/right_projection")["bias"]),
        f"{tag}_lg_w": _as_c_f32(g(f"{name}/left_gate")["weights"]),
        f"{tag}_lg_b": v11(g(f"{name}/left_gate")["bias"]),
        f"{tag}_rg_w": _as_c_f32(g(f"{name}/right_gate")["weights"]),
        f"{tag}_rg_b": v11(g(f"{name}/right_gate")["bias"]),
        f"{tag}_cln_s": v11(g(f"{name}/center_layer_norm")["scale"]),
        f"{tag}_cln_b": v11(g(f"{name}/center_layer_norm")["offset"]),
        f"{tag}_op_w": _as_c_f32(g(f"{name}/output_projection")["weights"]),
        f"{tag}_op_b": v11(g(f"{name}/output_projection")["bias"]),
        f"{tag}_gb_w": _as_c_f32(g(f"{name}/gating_linear")["weights"]),
        f"{tag}_gb_b": v11(g(f"{name}/gating_linear")["bias"]),
    }

  def pack_ta(tag: str, name: str) -> Dict[str, np.ndarray]:
    att = g(f"{name}/attention")
    c_in = att["query_w"].shape[0]
    hd = att["query_w"].shape[1] * att["query_w"].shape[2]
    return {
        f"{tag}_qn_s": v11(g(f"{name}/query_norm")["scale"]),
        f"{tag}_qn_b": v11(g(f"{name}/query_norm")["offset"]),
        f"{tag}_fb_w": _as_c_f32(g(name)["feat_2d_weights"]),
        f"{tag}_q_w": _as_c_f32(att["query_w"]).reshape(c_in, hd),
        f"{tag}_k_w": _as_c_f32(att["key_w"]).reshape(c_in, hd),
        f"{tag}_v_w": _as_c_f32(att["value_w"]).reshape(c_in, hd),
        f"{tag}_g_w": _as_c_f32(att["gating_w"]).reshape(c_in, hd),
        f"{tag}_g_b": v11(att["gating_b"]),
        f"{tag}_o_w": _as_c_f32(att["output_w"]).reshape(hd, c_in),
        f"{tag}_o_b": v11(att["output_b"]),
    }

  w: Dict[str, np.ndarray] = {}
  w.update(pack_tm("tmo", "triangle_multiplication_outgoing"))
  w.update(pack_tm("tmi", "triangle_multiplication_incoming"))
  w.update(pack_ta("tas", "triangle_attention_starting_node"))
  w.update(pack_ta("tae", "triangle_attention_ending_node"))
  w.update({
      "pt_ln_s": v11(g("pair_transition/input_layer_norm")["scale"]),
      "pt_ln_b": v11(g("pair_transition/input_layer_norm")["offset"]),
      "pt_t1_w": _as_c_f32(g("pair_transition/transition1")["weights"]),
      "pt_t1_b": v11(g("pair_transition/transition1")["bias"]),
      "pt_t2_w": _as_c_f32(g("pair_transition/transition2")["weights"]),
      "pt_t2_b": v11(g("pair_transition/transition2")["bias"]),
  })
  return w


def extract_msa_opm_weights(
    layer_params: Mapping[str, Mapping[str, Any]],
    prefix: str,
) -> Dict[str, np.ndarray]:
  """Extracts contiguous fp32 weight dict for build_parameterized_msa_opm_coreml."""
  def g(sub: str) -> Mapping[str, Any]:
    return _get_subparams(layer_params, prefix, sub)

  def v11(x: Any) -> np.ndarray:
    return _as_c_f32(x).reshape(1, 1, -1)

  att_r = g("msa_row_attention_with_pair_bias/attention")
  cm = att_r["query_w"].shape[0]
  hd = att_r["query_w"].shape[1] * att_r["query_w"].shape[2]
  att_c = g("msa_column_attention/attention")
  op = g("outer_product_mean")
  co = op["output_w"].shape[0]
  cz = op["output_w"].shape[2]
  return {
      "mr_qn_s": v11(g("msa_row_attention_with_pair_bias/query_norm")["scale"]),
      "mr_qn_b": v11(g("msa_row_attention_with_pair_bias/query_norm")["offset"]),
      "mr_fn_s": v11(g("msa_row_attention_with_pair_bias/feat_2d_norm")["scale"]),
      "mr_fn_b": v11(g("msa_row_attention_with_pair_bias/feat_2d_norm")["offset"]),
      "mr_fb_w": _as_c_f32(g("msa_row_attention_with_pair_bias")["feat_2d_weights"]),
      "mr_q_w": _as_c_f32(att_r["query_w"]).reshape(cm, hd),
      "mr_k_w": _as_c_f32(att_r["key_w"]).reshape(cm, hd),
      "mr_v_w": _as_c_f32(att_r["value_w"]).reshape(cm, hd),
      "mr_g_w": _as_c_f32(att_r["gating_w"]).reshape(cm, hd),
      "mr_g_b": v11(att_r["gating_b"]),
      "mr_o_w": _as_c_f32(att_r["output_w"]).reshape(hd, cm),
      "mr_o_b": v11(att_r["output_b"]),
      "mc_qn_s": v11(g("msa_column_attention/query_norm")["scale"]),
      "mc_qn_b": v11(g("msa_column_attention/query_norm")["offset"]),
      "mc_q_w": _as_c_f32(att_c["query_w"]).reshape(cm, hd),
      "mc_k_w": _as_c_f32(att_c["key_w"]).reshape(cm, hd),
      "mc_v_w": _as_c_f32(att_c["value_w"]).reshape(cm, hd),
      "mc_g_w": _as_c_f32(att_c["gating_w"]).reshape(cm, hd),
      "mc_g_b": v11(att_c["gating_b"]),
      "mc_o_w": _as_c_f32(att_c["output_w"]).reshape(hd, cm),
      "mc_o_b": v11(att_c["output_b"]),
      "mt_ln_s": v11(g("msa_transition/input_layer_norm")["scale"]),
      "mt_ln_b": v11(g("msa_transition/input_layer_norm")["offset"]),
      "mt_t1_w": _as_c_f32(g("msa_transition/transition1")["weights"]),
      "mt_t1_b": v11(g("msa_transition/transition1")["bias"]),
      "mt_t2_w": _as_c_f32(g("msa_transition/transition2")["weights"]),
      "mt_t2_b": v11(g("msa_transition/transition2")["bias"]),
      "op_ln_s": v11(g("outer_product_mean/layer_norm_input")["scale"]),
      "op_ln_b": v11(g("outer_product_mean/layer_norm_input")["offset"]),
      "op_lp_w": _as_c_f32(g("outer_product_mean/left_projection")["weights"]),
      "op_lp_b": v11(g("outer_product_mean/left_projection")["bias"]),
      "op_rp_w": _as_c_f32(g("outer_product_mean/right_projection")["weights"]),
      "op_rp_b": v11(g("outer_product_mean/right_projection")["bias"]),
      "op_ow": _as_c_f32(op["output_w"]).reshape(co * co, cz),
      "op_ob": v11(op["output_b"]),
  }


def build_parameterized_extra_msa_row_attn_coreml(
    chunk_seq: int,
    num_res: int,
    c_m: int = 64,
    num_head: int = 8,
    c_head: int = 8,
    compute_precision: Any = ct.precision.FLOAT16,
    compute_units: ct.ComputeUnit = ct.ComputeUnit.CPU_AND_GPU,
    row_attn_tile: Optional[int] = None,
    protect_layer_norms: bool = False,
    skip_model_load: bool = False,
) -> ct.models.MLModel:
  """Compiles ONE runtime-parameterized Core ML MLProgram for Extra-MSA Row Attention."""
  S = int(chunk_seq)
  N = int(num_res)
  Cm = int(c_m)
  H = int(num_head)
  D = int(c_head)
  HD = H * D
  layer_norm = (_protected_extra_layer_norm("fp32_extra_norm_") if protect_layer_norms
                else _mil_layer_norm_last)

  specs = [
      mb.TensorSpec(shape=(S, N, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(S, N), dtype=types.fp32),
      mb.TensorSpec(shape=(1, H, N, N), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(HD, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
  ]

  @mb.program(input_specs=specs, opset_version=ct.target.macOS15)
  def prog(
      msa_act, msa_mask, pair_bias,
      mr_qn_s, mr_qn_b,
      mr_q_w, mr_k_w, mr_v_w, mr_g_w, mr_g_b, mr_o_w, mr_o_b,
  ):
    act = layer_norm(msa_act, mr_qn_s, mr_qn_b)
    m_bias = mb.expand_dims(
        x=mb.mul(x=mb.sub(x=msa_mask, y=np.float32(1.0)), y=np.float32(-SOFTMAX_MASK_VALUE)),
        axes=[1, 2],
    )
    qr = mb.transpose(x=mb.reshape(x=mb.matmul(x=act, y=mr_q_w), shape=[S, N, H, D]), perm=[0, 2, 1, 3])
    kr = mb.transpose(x=mb.reshape(x=mb.matmul(x=act, y=mr_k_w), shape=[S, N, H, D]), perm=[0, 2, 1, 3])
    vr = mb.transpose(x=mb.reshape(x=mb.matmul(x=act, y=mr_v_w), shape=[S, N, H, D]), perm=[0, 2, 1, 3])
    wr = _mil_tiled_sdpa_with_all_masked_mean(
        qr, kr, vr, m_bias, pair_bias, mb.expand_dims(x=msa_mask, axes=[1, 2]),
        tile_size=row_attn_tile, explicit=protect_layer_norms)
    wr = mb.reshape(x=mb.transpose(x=wr, perm=[0, 2, 1, 3]), shape=[S, N, HD])
    gr = mb.sigmoid(x=_mil_linear_param(act, mr_g_w, mr_g_b))
    msa_out = mb.add(x=msa_act, y=_mil_linear_param(mb.mul(x=wr, y=gr), mr_o_w, mr_o_b))
    return mb.identity(x=msa_out, name="msa_out")

  return ct.convert(
      prog,
      convert_to="mlprogram",
      minimum_deployment_target=ct.target.macOS15,
      compute_precision=_selective_fp16_precision(
          compute_precision, protect_extra_norms=True) if protect_layer_norms else compute_precision,
      compute_units=compute_units,
      skip_model_load=skip_model_load,
  )


def build_parameterized_extra_msa_col_global_attn_coreml(
    num_seq: int,
    chunk_res: int,
    c_m: int = 64,
    num_head: int = 8,
    c_head: int = 8,
    compute_precision: Any = ct.precision.FLOAT16,
    compute_units: ct.ComputeUnit = ct.ComputeUnit.CPU_AND_GPU,
    protect_layer_norms: bool = False,
    skip_model_load: bool = False,
) -> ct.models.MLModel:
  """Compiles ONE runtime-parameterized Core ML MLProgram for MSAColumnGlobalAttention."""
  S = int(num_seq)
  B = int(chunk_res)
  Cm = int(c_m)
  H = int(num_head)
  D = int(c_head)
  HD = H * D
  layer_norm = (_protected_extra_layer_norm("fp32_extra_norm_") if protect_layer_norms
                else _mil_layer_norm_last)

  specs = [
      mb.TensorSpec(shape=(B, S, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(B, S, 1), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, D), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, D), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, HD), dtype=types.fp32),
      mb.TensorSpec(shape=(HD, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
  ]

  @mb.program(input_specs=specs, opset_version=ct.target.macOS15)
  def prog(
      msa_act_t, msa_mask_t,
      mc_qn_s, mc_qn_b,
      mc_q_w, mc_k_w, mc_v_w, mc_g_w, mc_g_b, mc_o_w, mc_o_b,
  ):
    act = layer_norm(msa_act_t, mc_qn_s, mc_qn_b)
    mask_sum = mb.reduce_sum(x=msa_mask_t, axes=[1], keep_dims=False)
    mask_denom = mb.maximum(x=mask_sum, y=np.float32(1e-5))
    q_avg = mb.real_div(
        x=mb.reduce_sum(x=mb.mul(x=act, y=msa_mask_t), axes=[1], keep_dims=False),
        y=mask_denom,
    )
    q = mb.reshape(x=mb.matmul(x=q_avg, y=mc_q_w), shape=[B, H, D])
    k = mb.matmul(x=act, y=mc_k_w)
    v = mb.matmul(x=act, y=mc_v_w)
    logits = mb.matmul(x=q, y=k, transpose_x=False, transpose_y=True)
    mask_b = mb.transpose(x=msa_mask_t, perm=[0, 2, 1])
    neg_mask = mb.mul(
        x=mb.sub(x=mask_b, y=np.float32(1.0)),
        y=np.float32(-SOFTMAX_MASK_VALUE),
    )
    # GlobalAttention replaces masked logits; additive bias is not equivalent
    # on an entirely masked column with nonzero projection offsets.
    masked_logits = mb.select(
        cond=mb.not_equal(x=mask_b, y=np.float32(0.0)),
        a=logits, b=np.float32(SOFTMAX_MASK_VALUE))
    weights = mb.softmax(x=masked_logits, axis=-1)
    w_avg = mb.matmul(x=weights, y=v)
    w_avg_flat = mb.reshape(x=w_avg, shape=[B, 1, HD])
    gate = mb.sigmoid(x=_mil_linear_param(act, mc_g_w, mc_g_b))
    gated = mb.mul(x=w_avg_flat, y=gate)
    out = mb.add(x=msa_act_t, y=_mil_linear_param(gated, mc_o_w, mc_o_b))
    return mb.identity(x=out, name="msa_out_t")

  return ct.convert(
      prog,
      convert_to="mlprogram",
      minimum_deployment_target=ct.target.macOS15,
      compute_precision=_selective_fp16_precision(
          compute_precision, protect_extra_norms=True) if protect_layer_norms else compute_precision,
      compute_units=compute_units,
      skip_model_load=skip_model_load,
  )


def build_parameterized_extra_msa_trans_opm_coreml(
    chunk_seq: int,
    num_res: int,
    c_m: int = 64,
    c_z: int = 128,
    c_trans: int = 256,
    c_outer: int = 32,
    compute_precision: Any = ct.precision.FLOAT16,
    compute_units: ct.ComputeUnit = ct.ComputeUnit.CPU_AND_GPU,
    opm_tile: Optional[int] = None,
) -> ct.models.MLModel:
  """Compiles ONE runtime-parameterized Core ML MLProgram for Extra-MSA Transition + partial OPM."""
  S = int(chunk_seq)
  N = int(num_res)
  Cm = int(c_m)
  Cz = int(c_z)
  Ct = int(c_trans)
  Co = int(c_outer)

  specs = [
      mb.TensorSpec(shape=(S, N, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(S, N), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, Ct), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Ct), dtype=types.fp32),
      mb.TensorSpec(shape=(Ct, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, Co), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Co), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, Co), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Co), dtype=types.fp32),
      mb.TensorSpec(shape=(Co * Co, Cz), dtype=types.fp32),
  ]

  @mb.program(input_specs=specs, opset_version=ct.target.macOS15)
  def prog(
      msa_act, msa_mask,
      mt_ln_s, mt_ln_b, mt_t1_w, mt_t1_b, mt_t2_w, mt_t2_b,
      op_ln_s, op_ln_b, op_lp_w, op_lp_b, op_rp_w, op_rp_b, op_ow,
  ):
    act_t = _mil_layer_norm_last(msa_act, mt_ln_s, mt_ln_b)
    act_t = mb.relu(x=_mil_linear_param(act_t, mt_t1_w, mt_t1_b))
    msa = mb.add(x=msa_act, y=_mil_linear_param(act_t, mt_t2_w, mt_t2_b))

    mask_3d = mb.expand_dims(x=msa_mask, axes=[-1])
    act_o = _mil_layer_norm_last(msa, op_ln_s, op_ln_b)
    left = mb.mul(x=mask_3d, y=_mil_linear_param(act_o, op_lp_w, op_lp_b))
    right = mb.mul(x=mask_3d, y=_mil_linear_param(act_o, op_rp_w, op_rp_b))
    opm_partial = _mil_tiled_opm_projection(left, right, op_ow, tile_size=opm_tile)
    return mb.identity(x=msa, name="msa_out"), mb.identity(x=opm_partial, name="opm_partial")

  return ct.convert(
      prog,
      convert_to="mlprogram",
      minimum_deployment_target=ct.target.macOS15,
      compute_precision=_selective_fp16_precision(compute_precision),
      compute_units=compute_units,
  )


def build_parameterized_extra_msa_trans_lr_coreml(
    chunk_seq: int,
    num_res: int,
    c_m: int = 64,
    c_trans: int = 256,
    c_outer: int = 32,
    compute_precision: Any = ct.precision.FLOAT16,
    compute_units: ct.ComputeUnit = ct.ComputeUnit.CPU_AND_GPU,
    protect_layer_norms: bool = False,
    skip_model_load: bool = False,
) -> ct.models.MLModel:
  """Compiles ONE runtime-parameterized Core ML MLProgram for Extra-MSA Transition + OPM L/R projections."""
  S = int(chunk_seq)
  N = int(num_res)
  Cm = int(c_m)
  Ct = int(c_trans)
  Co = int(c_outer)
  layer_norm = (_protected_extra_layer_norm("fp32_extra_norm_") if protect_layer_norms
                else _mil_layer_norm_last)

  specs = [
      mb.TensorSpec(shape=(S, N, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(S, N), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, Ct), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Ct), dtype=types.fp32),
      mb.TensorSpec(shape=(Ct, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Cm), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, Co), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Co), dtype=types.fp32),
      mb.TensorSpec(shape=(Cm, Co), dtype=types.fp32),
      mb.TensorSpec(shape=(1, 1, Co), dtype=types.fp32),
  ]

  @mb.program(input_specs=specs, opset_version=ct.target.macOS15)
  def prog(
      msa_act, msa_mask,
      mt_ln_s, mt_ln_b, mt_t1_w, mt_t1_b, mt_t2_w, mt_t2_b,
      op_ln_s, op_ln_b, op_lp_w, op_lp_b, op_rp_w, op_rp_b,
  ):
    act_t = layer_norm(msa_act, mt_ln_s, mt_ln_b)
    act_t = mb.relu(x=_mil_linear_param(act_t, mt_t1_w, mt_t1_b))
    msa = mb.add(x=msa_act, y=_mil_linear_param(act_t, mt_t2_w, mt_t2_b))

    mask_3d = mb.expand_dims(x=msa_mask, axes=[-1])
    act_o = layer_norm(msa, op_ln_s, op_ln_b)
    left = mb.mul(x=mask_3d, y=_mil_linear_param(act_o, op_lp_w, op_lp_b))
    right = mb.mul(x=mask_3d, y=_mil_linear_param(act_o, op_rp_w, op_rp_b))
    return (
        mb.identity(x=msa, name="msa_out"),
        mb.identity(x=left, name="left"),
        mb.identity(x=right, name="right"),
    )

  return ct.convert(
      prog,
      convert_to="mlprogram",
      minimum_deployment_target=ct.target.macOS15,
      compute_precision=_selective_fp16_precision(
          compute_precision, protect_extra_norms=True) if protect_layer_norms else compute_precision,
      compute_units=compute_units,
      skip_model_load=skip_model_load,
  )


def build_parameterized_opm_tile_proj_coreml(
    s_contract: int,
    tile_i: int,
    num_res: int,
    c_outer: int = 32,
    c_z: int = 128,
    compute_precision: Any = ct.precision.FLOAT16,
    compute_units: ct.ComputeUnit = ct.ComputeUnit.CPU_AND_GPU,
    skip_model_load: bool = False,
) -> ct.models.MLModel:
  """Compiles ONE selective-FP32 residue-tiled OPM contraction + op_ow projection over S_contract."""
  S = int(s_contract)
  Ti = int(tile_i)
  N = int(num_res)
  Co = int(c_outer)
  Cz = int(c_z)

  specs = [
      mb.TensorSpec(shape=(Ti * Co, S), dtype=types.fp32),
      mb.TensorSpec(shape=(S, N * Co), dtype=types.fp32),
      mb.TensorSpec(shape=(Co * Co, Cz), dtype=types.fp32),
  ]

  @mb.program(input_specs=specs, opset_version=ct.target.macOS15)
  def prog(left_mat, right_mat, op_ow):
    outer = mb.matmul(x=left_mat, y=right_mat, name="stable_opm_outer")
    outer = mb.reshape(x=outer, shape=[Ti, Co, N, Co], name="stable_opm_reshape1")
    outer = mb.reshape(
        x=mb.transpose(x=outer, perm=[0, 2, 1, 3], name="stable_opm_transpose"),
        shape=[Ti, N, Co * Co],
        name="stable_opm_reshape2",
    )
    proj = mb.matmul(x=outer, y=op_ow, name="stable_opm_proj")
    return mb.identity(x=proj, name="opm_tile_proj")

  return ct.convert(
      prog,
      convert_to="mlprogram",
      minimum_deployment_target=ct.target.macOS15,
      compute_precision=_selective_fp16_precision(compute_precision),
      compute_units=compute_units,
      skip_model_load=skip_model_load,
  )


def extract_extra_msa_weights(
    layer_params: Mapping[str, Mapping[str, Any]],
    prefix: str,
) -> Dict[str, Any]:
  """Extracts contiguous fp32 weight dicts for parameterized Extra-MSA Core ML models."""
  def g(sub: str) -> Mapping[str, Any]:
    return _get_subparams(layer_params, prefix, sub)

  def v11(x: Any) -> np.ndarray:
    return _as_c_f32(x).reshape(1, 1, -1)

  att_r = g("msa_row_attention_with_pair_bias/attention")
  cm = att_r["query_w"].shape[0]
  hd_r = att_r["query_w"].shape[1] * att_r["query_w"].shape[2]

  att_c = g("msa_column_global_attention/attention")
  c_head_c = att_c["query_w"].shape[2]
  hd_c = att_c["query_w"].shape[1] * c_head_c

  op = g("outer_product_mean")
  co = op["output_w"].shape[0]
  cz = op["output_w"].shape[2]

  row_weights = {
      "mr_qn_s": v11(g("msa_row_attention_with_pair_bias/query_norm")["scale"]),
      "mr_qn_b": v11(g("msa_row_attention_with_pair_bias/query_norm")["offset"]),
      "mr_q_w": _as_c_f32(att_r["query_w"]).reshape(cm, hd_r),
      "mr_k_w": _as_c_f32(att_r["key_w"]).reshape(cm, hd_r),
      "mr_v_w": _as_c_f32(att_r["value_w"]).reshape(cm, hd_r),
      "mr_g_w": _as_c_f32(att_r["gating_w"]).reshape(cm, hd_r),
      "mr_g_b": v11(att_r["gating_b"]),
      "mr_o_w": _as_c_f32(att_r["output_w"]).reshape(hd_r, cm),
      "mr_o_b": v11(att_r["output_b"]),
  }
  pair_bias_weights = {
      "mr_fn_s": _as_c_f32(g("msa_row_attention_with_pair_bias/feat_2d_norm")["scale"]),
      "mr_fn_b": _as_c_f32(g("msa_row_attention_with_pair_bias/feat_2d_norm")["offset"]),
      "mr_fb_w": _as_c_f32(g("msa_row_attention_with_pair_bias")["feat_2d_weights"]),
  }
  col_weights = {
      "mc_qn_s": v11(g("msa_column_global_attention/query_norm")["scale"]),
      "mc_qn_b": v11(g("msa_column_global_attention/query_norm")["offset"]),
      "mc_q_w": _as_c_f32(att_c["query_w"] * (c_head_c ** -0.5)).reshape(cm, hd_c),
      "mc_k_w": _as_c_f32(att_c["key_w"]),
      "mc_v_w": _as_c_f32(att_c["value_w"]),
      "mc_g_w": _as_c_f32(att_c["gating_w"]).reshape(cm, hd_c),
      "mc_g_b": v11(att_c["gating_b"]),
      "mc_o_w": _as_c_f32(att_c["output_w"]).reshape(hd_c, cm),
      "mc_o_b": v11(att_c["output_b"]),
  }
  trans_opm_weights = {
      "mt_ln_s": v11(g("msa_transition/input_layer_norm")["scale"]),
      "mt_ln_b": v11(g("msa_transition/input_layer_norm")["offset"]),
      "mt_t1_w": _as_c_f32(g("msa_transition/transition1")["weights"]),
      "mt_t1_b": v11(g("msa_transition/transition1")["bias"]),
      "mt_t2_w": _as_c_f32(g("msa_transition/transition2")["weights"]),
      "mt_t2_b": v11(g("msa_transition/transition2")["bias"]),
      "op_ln_s": v11(g("outer_product_mean/layer_norm_input")["scale"]),
      "op_ln_b": v11(g("outer_product_mean/layer_norm_input")["offset"]),
      "op_lp_w": _as_c_f32(g("outer_product_mean/left_projection")["weights"]),
      "op_lp_b": v11(g("outer_product_mean/left_projection")["bias"]),
      "op_rp_w": _as_c_f32(g("outer_product_mean/right_projection")["weights"]),
      "op_rp_b": v11(g("outer_product_mean/right_projection")["bias"]),
      "op_ow": _as_c_f32(op["output_w"]).reshape(co * co, cz),
  }
  return {
      "row": row_weights,
      "pair_bias": pair_bias_weights,
      "col": col_weights,
      "trans_opm": trans_opm_weights,
      "op_ob": _as_c_f32(op["output_b"]),
  }


def _get_subparams(
    params: Mapping[str, Mapping[str, Any]],
    prefix: str,
    submodule: str,
) -> Mapping[str, Any]:
  key = f"{prefix}/{submodule}" if prefix else submodule
  if key not in params:
    raise KeyError(
        f"Expected Haiku parameter key '{key}' not found. "
        f"Available keys sample: {sorted(params.keys())[:10]}"
    )
  return params[key]


def _slice_layer_params(
    params: Mapping[str, Mapping[str, Any]],
    prefix: str,
    layer_idx: int,
) -> Dict[str, Dict[str, np.ndarray]]:
  """Slices stacked layer_stack Haiku params along axis 0 for a single layer."""
  sliced: Dict[str, Dict[str, np.ndarray]] = {}
  prefix_slash = prefix + "/"
  for key, subdict in params.items():
    if key == prefix or key.startswith(prefix_slash):
      sliced[key] = {
          pname: np.asarray(pval[layer_idx]) for pname, pval in subdict.items()
      }
  return sliced


def _layer_norm_nchw(x, scale_4d: np.ndarray, offset_4d: np.ndarray):
  """ANE-friendly channel-axis (axis=1) LayerNorm on 4D NCHW tensors."""
  mean = mb.reduce_mean(x=x, axes=[1], keep_dims=True)
  diff = mb.sub(x=x, y=mean)
  var = mb.reduce_mean(x=mb.mul(x=diff, y=diff), axes=[1], keep_dims=True)
  inv_std = mb.rsqrt(x=mb.add(x=var, y=np.float32(LAYER_NORM_EPS)))
  norm = mb.mul(x=diff, y=inv_std)
  return mb.add(x=mb.mul(x=norm, y=scale_4d), y=offset_4d)


def build_transition_coreml(
    params: Mapping[str, Mapping[str, Any]],
    prefix: str,
    spatial_shape: Tuple[int, int],
    compute_precision: Any = ct.precision.FLOAT16,
    compute_units: ct.ComputeUnit = ct.ComputeUnit.ALL,
    ane_4d_layout: bool = True,
) -> ct.models.MLModel:
  """Builds a Core ML MLProgram for AlphaFold's Evoformer Transition MLP."""
  ln_p = _get_subparams(params, prefix, "input_layer_norm")
  t1_p = _get_subparams(params, prefix, "transition1")
  t2_p = _get_subparams(params, prefix, "transition2")

  scale = _as_f32(ln_p["scale"])
  offset = _as_f32(ln_p["offset"])
  w1 = _as_f32(t1_p["weights"])  # [C, 4C]
  b1 = _as_f32(t1_p["bias"])     # [4C]
  w2 = _as_f32(t2_p["weights"])  # [4C, C]
  b2 = _as_f32(t2_p["bias"])     # [C]

  c_in, _ = w1.shape
  h, w = spatial_shape

  if ane_4d_layout:
    w1_conv = np.ascontiguousarray(w1.T[:, :, None, None])  # [4C, C, 1, 1]
    w2_conv = np.ascontiguousarray(w2.T[:, :, None, None])  # [C, 4C, 1, 1]
    scale_4d = scale.reshape(1, c_in, 1, 1)
    offset_4d = offset.reshape(1, c_in, 1, 1)

    @mb.program(input_specs=[mb.TensorSpec(shape=(1, c_in, h, w), dtype=types.fp32)])
    def prog(x):
      x_norm = _layer_norm_nchw(x, scale_4d, offset_4d)
      h1 = mb.conv(x=x_norm, weight=w1_conv, bias=b1)
      h1 = mb.relu(x=h1)
      out = mb.conv(x=h1, weight=w2_conv, bias=b2, name="out")
      return out
  else:
    w1_t = np.ascontiguousarray(w1.T)  # [4C, C]
    w2_t = np.ascontiguousarray(w2.T)  # [C, 4C]

    @mb.program(input_specs=[mb.TensorSpec(shape=(h, w, c_in), dtype=types.fp32)])
    def prog(x):
      x_norm = mb.layer_norm(
          x=x,
          axes=[-1],
          gamma=scale,
          beta=offset,
          epsilon=np.float32(LAYER_NORM_EPS),
      )
      h1 = mb.linear(x=x_norm, weight=w1_t, bias=b1)
      h1 = mb.relu(x=h1)
      out = mb.linear(x=h1, weight=w2_t, bias=b2, name="out")
      return out

  return ct.convert(
      prog,
      convert_to="mlprogram",
      minimum_deployment_target=ct.target.macOS15,
      compute_precision=compute_precision,
      compute_units=compute_units,
  )


def build_triangle_mult_coreml(
    params: Mapping[str, Mapping[str, Any]],
    prefix: str,
    num_res: int,
    equation: str = "ikc,jkc->ijc",
    compute_precision: Any = ct.precision.FLOAT16,
    compute_units: ct.ComputeUnit = ct.ComputeUnit.ALL,
) -> ct.models.MLModel:
  """Builds a Core ML MLProgram for AlphaFold's TriangleMultiplication module.

  Supports both outgoing (`ikc,jkc->ijc`) and incoming (`kjc,kic->ijc`).
  """
  if equation not in ("ikc,jkc->ijc", "kjc,kic->ijc"):
    raise ValueError(f"Unsupported triangle multiplication equation: {equation}")

  ln_in = _get_subparams(params, prefix, "layer_norm_input")
  lp = _get_subparams(params, prefix, "left_projection")
  rp = _get_subparams(params, prefix, "right_projection")
  lg = _get_subparams(params, prefix, "left_gate")
  rg = _get_subparams(params, prefix, "right_gate")
  ln_c = _get_subparams(params, prefix, "center_layer_norm")
  op = _get_subparams(params, prefix, "output_projection")
  gl = _get_subparams(params, prefix, "gating_linear")

  c_z = _as_f32(ln_in["scale"]).shape[0]
  c_mid = _as_f32(lp["weights"]).shape[1]

  scale_in = _as_f32(ln_in["scale"]).reshape(1, c_z, 1, 1)
  offset_in = _as_f32(ln_in["offset"]).reshape(1, c_z, 1, 1)

  lp_w = np.ascontiguousarray(_as_f32(lp["weights"]).T[:, :, None, None])
  lp_b = _as_f32(lp["bias"])
  rp_w = np.ascontiguousarray(_as_f32(rp["weights"]).T[:, :, None, None])
  rp_b = _as_f32(rp["bias"])
  lg_w = np.ascontiguousarray(_as_f32(lg["weights"]).T[:, :, None, None])
  lg_b = _as_f32(lg["bias"])
  rg_w = np.ascontiguousarray(_as_f32(rg["weights"]).T[:, :, None, None])
  rg_b = _as_f32(rg["bias"])

  scale_c = _as_f32(ln_c["scale"]).reshape(1, c_mid, 1, 1)
  offset_c = _as_f32(ln_c["offset"]).reshape(1, c_mid, 1, 1)

  op_w = np.ascontiguousarray(_as_f32(op["weights"]).T[:, :, None, None])
  op_b = _as_f32(op["bias"])
  gl_w = np.ascontiguousarray(_as_f32(gl["weights"]).T[:, :, None, None])
  gl_b = _as_f32(gl["bias"])

  is_outgoing = equation == "ikc,jkc->ijc"

  # Inputs: pair_act [1, C_z, N, N], pair_mask [1, 1, N, N]
  @mb.program(
      input_specs=[
          mb.TensorSpec(shape=(1, c_z, num_res, num_res), dtype=types.fp32),
          mb.TensorSpec(shape=(1, 1, num_res, num_res), dtype=types.fp32),
      ]
  )
  def prog(pair_act, pair_mask):
    act = _layer_norm_nchw(pair_act, scale_in, offset_in)
    input_act = act

    a = mb.mul(
        x=mb.mul(x=mb.conv(x=act, weight=lp_w, bias=lp_b), y=pair_mask),
        y=mb.sigmoid(x=mb.conv(x=act, weight=lg_w, bias=lg_b)),
    )
    b = mb.mul(
        x=mb.mul(x=mb.conv(x=act, weight=rp_w, bias=rp_b), y=pair_mask),
        y=mb.sigmoid(x=mb.conv(x=act, weight=rg_w, bias=rg_b)),
    )

    # a, b have shape [1, C_mid, N, N]
    # Outgoing 'ikc,jkc->ijc': for each c, a[i,k] @ b[j,k]^T -> matmul(a, b, transpose_y=True)
    # Incoming 'kjc,kic->ijc': for each c, b[k,i]^T @ a[k,j] -> matmul(b, a, transpose_x=True)
    if is_outgoing:
      tri = mb.matmul(x=a, y=b, transpose_x=False, transpose_y=True)
    else:
      tri = mb.matmul(x=b, y=a, transpose_x=True, transpose_y=False)

    tri_norm = _layer_norm_nchw(tri, scale_c, offset_c)
    proj = mb.conv(x=tri_norm, weight=op_w, bias=op_b)
    gate = mb.sigmoid(x=mb.conv(x=input_act, weight=gl_w, bias=gl_b))
    out = mb.mul(x=proj, y=gate, name="out")
    return out

  return ct.convert(
      prog,
      convert_to="mlprogram",
      minimum_deployment_target=ct.target.macOS15,
      compute_precision=compute_precision,
      compute_units=compute_units,
  )


def build_msa_row_attention_coreml(
    params: Mapping[str, Mapping[str, Any]],
    prefix: str,
    num_seq: int,
    num_res: int,
    compute_precision: Any = ct.precision.FLOAT16,
    compute_units: ct.ComputeUnit = ct.ComputeUnit.ALL,
    ane_4d_layout: bool = True,
) -> ct.models.MLModel:
  """Builds a Core ML MLProgram for MSARowAttentionWithPairBias.

  When `ane_4d_layout=True`, uses 4D NCHW tensors with 1x1 convolutions and
  per-head 4D [1, N_seq, N_res, d] matmuls so Apple Neural Engine can compile
  and execute the subgraph. Input/output shapes in 4D mode:
    - msa_act:  [1, c_m, N_seq, N_res]
    - msa_mask: [1, 1, N_seq, N_res]
    - pair_act: [1, c_z, N_res, N_res]
    - out:      [1, c_m, N_seq, N_res]
  """
  q_norm = _get_subparams(params, prefix, "query_norm")
  p_norm = _get_subparams(params, prefix, "feat_2d_norm")
  root_p = params[prefix]
  attn_p = _get_subparams(params, prefix, "attention")

  q_scale = _as_f32(q_norm["scale"])
  q_offset = _as_f32(q_norm["offset"])
  p_scale = _as_f32(p_norm["scale"])
  p_offset = _as_f32(p_norm["offset"])
  feat_2d_w = _as_f32(root_p["feat_2d_weights"])  # [c_z, H]

  q_w = _as_f32(attn_p["query_w"])   # [c_m, H, d]
  k_w = _as_f32(attn_p["key_w"])     # [c_m, H, d]
  v_w = _as_f32(attn_p["value_w"])   # [c_m, H, d]
  g_w = _as_f32(attn_p["gating_w"])  # [c_m, H, d]
  g_b = _as_f32(attn_p["gating_b"])  # [H, d]
  o_w = _as_f32(attn_p["output_w"])  # [H, d, c_m]
  o_b = _as_f32(attn_p["output_b"])  # [c_m]

  c_m, num_head, head_dim = q_w.shape
  c_z = feat_2d_w.shape[0]
  total_hd = num_head * head_dim

  q_w_mat = np.ascontiguousarray(
      (q_w * (head_dim ** -0.5)).reshape(c_m, total_hd).T
  )
  k_w_mat = np.ascontiguousarray(k_w.reshape(c_m, total_hd).T)
  v_w_mat = np.ascontiguousarray(v_w.reshape(c_m, total_hd).T)
  g_w_mat = np.ascontiguousarray(g_w.reshape(c_m, total_hd).T)
  g_b_vec = np.ascontiguousarray(g_b.reshape(total_hd))
  o_w_mat = np.ascontiguousarray(o_w.reshape(total_hd, c_m).T)
  feat_2d_w_t = np.ascontiguousarray(feat_2d_w.T)  # [H, c_z]

  if ane_4d_layout:
    q_scale_4d = q_scale.reshape(1, c_m, 1, 1)
    q_offset_4d = q_offset.reshape(1, c_m, 1, 1)
    p_scale_4d = p_scale.reshape(1, c_z, 1, 1)
    p_offset_4d = p_offset.reshape(1, c_z, 1, 1)

    q_w_4d = np.ascontiguousarray(q_w_mat[:, :, None, None])
    k_w_4d = np.ascontiguousarray(k_w_mat[:, :, None, None])
    v_w_4d = np.ascontiguousarray(v_w_mat[:, :, None, None])
    g_w_4d = np.ascontiguousarray(g_w_mat[:, :, None, None])
    o_w_4d = np.ascontiguousarray(o_w_mat[:, :, None, None])
    feat_2d_w_4d = np.ascontiguousarray(feat_2d_w_t[:, :, None, None])

    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(1, c_m, num_seq, num_res), dtype=types.fp32),
            mb.TensorSpec(shape=(1, 1, num_seq, num_res), dtype=types.fp32),
            mb.TensorSpec(shape=(1, c_z, num_res, num_res), dtype=types.fp32),
        ]
    )
    def prog(msa_act, msa_mask, pair_act):
      msa_norm = _layer_norm_nchw(msa_act, q_scale_4d, q_offset_4d)
      pair_norm = _layer_norm_nchw(pair_act, p_scale_4d, p_offset_4d)

      # Pair bias: [1, H, N_res, N_res]
      pair_bias = mb.conv(x=pair_norm, weight=feat_2d_w_4d)
      bias_heads = mb.split(x=pair_bias, num_splits=num_head, axis=1)

      # Q, K, V: [1, H*d, N_seq, N_res] -> split into num_head x [1, d, N_seq, N_res]
      q_heads = mb.split(x=mb.conv(x=msa_norm, weight=q_w_4d), num_splits=num_head, axis=1)
      k_heads = mb.split(x=mb.conv(x=msa_norm, weight=k_w_4d), num_splits=num_head, axis=1)
      v_heads = mb.split(x=mb.conv(x=msa_norm, weight=v_w_4d), num_splits=num_head, axis=1)

      # Mask: [1, 1, N_seq, N_res] -> [1, N_seq, 1, N_res]
      mask_b = mb.transpose(x=msa_mask, perm=[0, 2, 1, 3])
      neg_mask = mb.mul(
          x=mb.sub(x=np.float32(1.0), y=mask_b),
          y=np.float32(SOFTMAX_MASK_VALUE),
      )

      head_outs = []
      for h_idx in range(num_head):
        # [1, d, N_seq, N_res] -> [1, N_seq, N_res, d]
        q_h = mb.transpose(x=q_heads[h_idx], perm=[0, 2, 3, 1])
        k_h = mb.transpose(x=k_heads[h_idx], perm=[0, 2, 3, 1])
        v_h = mb.transpose(x=v_heads[h_idx], perm=[0, 2, 3, 1])

        # [1, N_seq, N_res, N_res]
        logits_h = mb.matmul(x=q_h, y=k_h, transpose_x=False, transpose_y=True)
        logits_h = mb.add(x=logits_h, y=bias_heads[h_idx])
        logits_h = mb.add(x=logits_h, y=neg_mask)
        weights_h = mb.softmax(x=logits_h, axis=-1)

        # [1, N_seq, N_res, d] -> [1, d, N_seq, N_res]
        ctx_h = mb.matmul(x=weights_h, y=v_h)
        ctx_h = mb.transpose(x=ctx_h, perm=[0, 3, 1, 2])
        head_outs.append(ctx_h)

      weighted = mb.concat(values=head_outs, axis=1)
      gate = mb.sigmoid(x=mb.conv(x=msa_norm, weight=g_w_4d, bias=g_b_vec))
      weighted = mb.mul(x=weighted, y=gate)
      out = mb.conv(x=weighted, weight=o_w_4d, bias=o_b, name="out")
      return out
  else:
    @mb.program(
        input_specs=[
            mb.TensorSpec(shape=(num_seq, num_res, c_m), dtype=types.fp32),
            mb.TensorSpec(shape=(num_seq, num_res), dtype=types.fp32),
            mb.TensorSpec(shape=(num_res, num_res, c_z), dtype=types.fp32),
        ]
    )
    def prog(msa_act, msa_mask, pair_act):
      msa_norm = mb.layer_norm(
          x=msa_act,
          axes=[-1],
          gamma=q_scale,
          beta=q_offset,
          epsilon=np.float32(LAYER_NORM_EPS),
      )
      pair_norm = mb.layer_norm(
          x=pair_act,
          axes=[-1],
          gamma=p_scale,
          beta=p_offset,
          epsilon=np.float32(LAYER_NORM_EPS),
      )
      bias_rrh = mb.linear(x=pair_norm, weight=feat_2d_w_t)
      bias_hrr = mb.transpose(x=bias_rrh, perm=[2, 0, 1])
      bias_1hrr = mb.expand_dims(x=bias_hrr, axes=[0])

      q = mb.transpose(
          x=mb.reshape(x=mb.linear(x=msa_norm, weight=q_w_mat), shape=[num_seq, num_res, num_head, head_dim]),
          perm=[0, 2, 1, 3],
      )
      k = mb.transpose(
          x=mb.reshape(x=mb.linear(x=msa_norm, weight=k_w_mat), shape=[num_seq, num_res, num_head, head_dim]),
          perm=[0, 2, 1, 3],
      )
      v = mb.transpose(
          x=mb.reshape(x=mb.linear(x=msa_norm, weight=v_w_mat), shape=[num_seq, num_res, num_head, head_dim]),
          perm=[0, 2, 1, 3],
      )

      logits = mb.matmul(x=q, y=k, transpose_x=False, transpose_y=True)
      logits = mb.add(x=logits, y=bias_1hrr)

      mask_4d = mb.reshape(x=msa_mask, shape=[num_seq, 1, 1, num_res])
      neg_mask = mb.mul(
          x=mb.sub(x=np.float32(1.0), y=mask_4d),
          y=np.float32(SOFTMAX_MASK_VALUE),
      )
      logits = mb.add(x=logits, y=neg_mask)
      weights = mb.softmax(x=logits, axis=-1)

      weighted = mb.matmul(x=weights, y=v)
      weighted = mb.transpose(x=weighted, perm=[0, 2, 1, 3])
      weighted = mb.reshape(x=weighted, shape=[num_seq, num_res, total_hd])

      gate = mb.sigmoid(x=mb.linear(x=msa_norm, weight=g_w_mat, bias=g_b_vec))
      weighted = mb.mul(x=weighted, y=gate)

      out = mb.linear(x=weighted, weight=o_w_mat, bias=o_b, name="out")
      return out

  return ct.convert(
      prog,
      convert_to="mlprogram",
      minimum_deployment_target=ct.target.macOS15,
      compute_precision=compute_precision,
      compute_units=compute_units,
  )


def build_triangle_attention_coreml(
    params: Mapping[str, Mapping[str, Any]],
    prefix: str,
    num_res: int,
    orientation: str = "per_row",
    compute_precision: Any = ct.precision.FLOAT16,
    compute_units: ct.ComputeUnit = ct.ComputeUnit.ALL,
) -> ct.models.MLModel:
  """Builds an ANE-friendly 4D NCHW Core ML MLProgram for TriangleAttention.

  Input/output shapes:
    - pair_act:  [1, c_z, N_res, N_res]
    - pair_mask: [1, 1, N_res, N_res]
    - out:       [1, c_z, N_res, N_res]
  """
  if orientation not in ("per_row", "per_column"):
    raise ValueError(f"Unsupported TriangleAttention orientation: {orientation}")

  q_norm = _get_subparams(params, prefix, "query_norm")
  root_p = params[prefix]
  attn_p = _get_subparams(params, prefix, "attention")

  q_scale = _as_f32(q_norm["scale"])
  q_offset = _as_f32(q_norm["offset"])
  feat_2d_w = _as_f32(root_p["feat_2d_weights"])  # [c_z, H]

  q_w = _as_f32(attn_p["query_w"])   # [c_z, H, d]
  k_w = _as_f32(attn_p["key_w"])     # [c_z, H, d]
  v_w = _as_f32(attn_p["value_w"])   # [c_z, H, d]
  g_w = _as_f32(attn_p["gating_w"])  # [c_z, H, d]
  g_b = _as_f32(attn_p["gating_b"])  # [H, d]
  o_w = _as_f32(attn_p["output_w"])  # [H, d, c_z]
  o_b = _as_f32(attn_p["output_b"])  # [c_z]

  c_z, num_head, head_dim = q_w.shape
  total_hd = num_head * head_dim

  q_scale_4d = q_scale.reshape(1, c_z, 1, 1)
  q_offset_4d = q_offset.reshape(1, c_z, 1, 1)
  q_w_4d = np.ascontiguousarray(
      (q_w * (head_dim ** -0.5)).reshape(c_z, total_hd).T[:, :, None, None]
  )
  k_w_4d = np.ascontiguousarray(k_w.reshape(c_z, total_hd).T[:, :, None, None])
  v_w_4d = np.ascontiguousarray(v_w.reshape(c_z, total_hd).T[:, :, None, None])
  g_w_4d = np.ascontiguousarray(g_w.reshape(c_z, total_hd).T[:, :, None, None])
  g_b_vec = np.ascontiguousarray(g_b.reshape(total_hd))
  o_w_4d = np.ascontiguousarray(o_w.reshape(total_hd, c_z).T[:, :, None, None])
  feat_2d_w_4d = np.ascontiguousarray(feat_2d_w.T[:, :, None, None])  # [H, c_z, 1, 1]

  is_col = orientation == "per_column"

  @mb.program(
      input_specs=[
          mb.TensorSpec(shape=(1, c_z, num_res, num_res), dtype=types.fp32),
          mb.TensorSpec(shape=(1, 1, num_res, num_res), dtype=types.fp32),
      ]
  )
  def prog(pair_act, pair_mask):
    act = mb.transpose(x=pair_act, perm=[0, 1, 3, 2]) if is_col else pair_act
    mask = mb.transpose(x=pair_mask, perm=[0, 1, 3, 2]) if is_col else pair_mask

    act_norm = _layer_norm_nchw(act, q_scale_4d, q_offset_4d)
    pair_bias = mb.conv(x=act_norm, weight=feat_2d_w_4d)
    bias_heads = mb.split(x=pair_bias, num_splits=num_head, axis=1)

    q_heads = mb.split(x=mb.conv(x=act_norm, weight=q_w_4d), num_splits=num_head, axis=1)
    k_heads = mb.split(x=mb.conv(x=act_norm, weight=k_w_4d), num_splits=num_head, axis=1)
    v_heads = mb.split(x=mb.conv(x=act_norm, weight=v_w_4d), num_splits=num_head, axis=1)

    mask_b = mb.transpose(x=mask, perm=[0, 2, 1, 3])
    neg_mask = mb.mul(
        x=mb.sub(x=np.float32(1.0), y=mask_b),
        y=np.float32(SOFTMAX_MASK_VALUE),
    )

    head_outs = []
    for h_idx in range(num_head):
      q_h = mb.transpose(x=q_heads[h_idx], perm=[0, 2, 3, 1])
      k_h = mb.transpose(x=k_heads[h_idx], perm=[0, 2, 3, 1])
      v_h = mb.transpose(x=v_heads[h_idx], perm=[0, 2, 3, 1])

      logits_h = mb.matmul(x=q_h, y=k_h, transpose_x=False, transpose_y=True)
      logits_h = mb.add(x=logits_h, y=bias_heads[h_idx])
      logits_h = mb.add(x=logits_h, y=neg_mask)
      weights_h = mb.softmax(x=logits_h, axis=-1)

      ctx_h = mb.matmul(x=weights_h, y=v_h)
      ctx_h = mb.transpose(x=ctx_h, perm=[0, 3, 1, 2])
      head_outs.append(ctx_h)

    weighted = mb.concat(values=head_outs, axis=1)
    gate = mb.sigmoid(x=mb.conv(x=act_norm, weight=g_w_4d, bias=g_b_vec))
    weighted = mb.mul(x=weighted, y=gate)
    out = mb.conv(x=weighted, weight=o_w_4d, bias=o_b)
    if is_col:
      out = mb.transpose(x=out, perm=[0, 1, 3, 2], name="out")
    else:
      out = mb.identity(x=out, name="out")
    return out

  return ct.convert(
      prog,
      convert_to="mlprogram",
      minimum_deployment_target=ct.target.macOS15,
      compute_precision=compute_precision,
      compute_units=compute_units,
  )


def build_structure_transition_coreml(
    params: Mapping[str, Mapping[str, Any]],
    prefix: str,
    num_res: int,
    num_layers: int = 3,
    compute_precision: Any = ct.precision.FLOAT16,
    compute_units: ct.ComputeUnit = ct.ComputeUnit.ALL,
) -> ct.models.MLModel:
  """Builds an ANE-friendly 4D NCHW Core ML MLProgram for StructureModule Transition MLP.

  Matches FoldIteration lines 356-371:
    input_act = act
    for i in range(num_layer_in_transition):
      act = Linear(c.num_channel, name='transition')(act)
      if i < num_layer_in_transition - 1: act = relu(act)
    act = LayerNorm(name='transition_layer_norm')(act + input_act)

  Input/output shape: [1, c_s, 1, num_res].
  """
  layer_names = ["transition"] + [f"transition_{i}" for i in range(1, num_layers)]
  weights_4d = []
  biases = []
  for lname in layer_names:
    p = _get_subparams(params, prefix, lname)
    w = _as_f32(p["weights"])
    b = _as_f32(p["bias"])
    weights_4d.append(np.ascontiguousarray(w.T[:, :, None, None]))
    biases.append(b)

  ln_p = _get_subparams(params, prefix, "transition_layer_norm")
  c_s = _as_f32(ln_p["scale"]).shape[0]
  scale_4d = _as_f32(ln_p["scale"]).reshape(1, c_s, 1, 1)
  offset_4d = _as_f32(ln_p["offset"]).reshape(1, c_s, 1, 1)

  @mb.program(input_specs=[mb.TensorSpec(shape=(1, c_s, 1, num_res), dtype=types.fp32)])
  def prog(x):
    h = x
    for idx, (w_4d, b_vec) in enumerate(zip(weights_4d, biases)):
      h = mb.conv(x=h, weight=w_4d, bias=b_vec)
      if idx < len(weights_4d) - 1:
        h = mb.relu(x=h)
    h = mb.add(x=h, y=x)
    out = _layer_norm_nchw(h, scale_4d, offset_4d)
    return mb.identity(x=out, name="out")

  return ct.convert(
      prog,
      convert_to="mlprogram",
      minimum_deployment_target=ct.target.macOS15,
      compute_precision=compute_precision,
      compute_units=compute_units,
  )


def build_ipa_projections_coreml(
    params: Mapping[str, Mapping[str, Any]],
    prefix: str,
    num_res: int,
    compute_precision: Any = ct.precision.FLOAT16,
    compute_units: ct.ComputeUnit = ct.ComputeUnit.ALL,
) -> ct.models.MLModel:
  """Builds an ANE-friendly 4D NCHW Core ML MLProgram for IPA linear projections.

  Fuses the 4 1D linear projections (`q_scalar`, `kv_scalar`, `q_point_local`,
  `kv_point_local`) on `inputs_1d` [1, c_s, 1, N_res] and `attention_2d` on
  `inputs_2d` [1, c_z, N_res, N_res].
  """
  q_s = _get_subparams(params, prefix, "q_scalar")
  kv_s = _get_subparams(params, prefix, "kv_scalar")
  q_p = _get_subparams(params, prefix, "q_point_local")
  kv_p = _get_subparams(params, prefix, "kv_point_local")
  a_2d = _get_subparams(params, prefix, "attention_2d")

  c_s = _as_f32(q_s["weights"]).shape[0]
  c_z = _as_f32(a_2d["weights"]).shape[0]

  # Concatenate the 4 1D projections into a single 1x1 conv for maximum ANE efficiency.
  w_1d_cat = np.concatenate(
      [
          _as_f32(q_s["weights"]),
          _as_f32(kv_s["weights"]),
          _as_f32(q_p["weights"]),
          _as_f32(kv_p["weights"]),
      ],
      axis=1,
  )
  b_1d_cat = np.concatenate(
      [
          _as_f32(q_s["bias"]),
          _as_f32(kv_s["bias"]),
          _as_f32(q_p["bias"]),
          _as_f32(kv_p["bias"]),
      ],
      axis=0,
  )
  w_1d_4d = np.ascontiguousarray(w_1d_cat.T[:, :, None, None])
  w_2d_4d = np.ascontiguousarray(_as_f32(a_2d["weights"]).T[:, :, None, None])
  b_2d = _as_f32(a_2d["bias"])

  @mb.program(
      input_specs=[
          mb.TensorSpec(shape=(1, c_s, 1, num_res), dtype=types.fp32),
          mb.TensorSpec(shape=(1, c_z, num_res, num_res), dtype=types.fp32),
      ]
  )
  def prog(inputs_1d, inputs_2d):
    proj_1d = mb.conv(x=inputs_1d, weight=w_1d_4d, bias=b_1d_cat, name="proj_1d")
    attn_2d = mb.conv(x=inputs_2d, weight=w_2d_4d, bias=b_2d, name="attn_2d")
    return proj_1d, attn_2d

  return ct.convert(
      prog,
      convert_to="mlprogram",
      minimum_deployment_target=ct.target.macOS15,
      compute_precision=compute_precision,
      compute_units=compute_units,
  )


def _disk_free_bytes(work_dir):
  paths = {'root': pathlib.Path('/'), 'work': work_dir}
  return {name: shutil.disk_usage(path).free for name, path in paths.items()}


class _DiskBackedCoreMLModel:
  """Owns a compiled graph on disk and a separately evictable loaded model."""

  def __init__(self, builder, options, root, history):
    self.builder = builder
    self.options = options
    self.root = root
    self.history = history
    self.package = None
    self.compiled = None
    self.model = None

  def build(self):
    if self.compiled is not None:
      return
    self.root.mkdir(parents=True, exist_ok=True)
    # Every attempt owns a fresh directory. Failed products stay available
    # for diagnostics and cannot be mistaken for a completed compilation.
    directory = pathlib.Path(tempfile.mkdtemp(prefix=f'{self.builder.__name__}-',
                                             dir=self.root))
    package = directory / 'model.mlpackage'
    phase = {'event': 'compile', 'package': str(package),
             'disk_free_before': _disk_free_bytes(directory)}
    self.history.append(phase)
    start = time.perf_counter()
    try:
      graph = self.builder(**self.options, skip_model_load=True)
      graph.save(str(package))
      del graph
      apple_path = ct.models.utils.compile_model(str(package))
      phase['apple_managed_compiled_path'] = str(apple_path)
      compiled = shutil.move(apple_path, directory / 'model.mlmodelc')
      self.package = str(package)
      self.compiled = str(compiled)
      phase['compiled'] = self.compiled
    finally:
      phase.update(wall_s=time.perf_counter() - start,
                   disk_free_after=_disk_free_bytes(directory))

  def predict(self, inputs):
    self.build()
    if self.model is None:
      phase = {'event': 'load', 'compiled': self.compiled,
               'disk_free_before': _disk_free_bytes(self.root)}
      self.history.append(phase)
      start = time.perf_counter()
      try:
        self.model = ct.models.CompiledMLModel(
            self.compiled, compute_units=self.options['compute_units'])
      finally:
        phase.update(wall_s=time.perf_counter() - start,
                     disk_free_after=_disk_free_bytes(self.root))
    return self.model.predict(inputs)

  def evict(self, *, collect=True):
    if self.model is None:
      return False
    self.model = None
    if collect:
      gc.collect()
    return True


def inspect_compute_plan(
    mlmodel: ct.models.MLModel,
    work_dir: str | pathlib.Path,
    name: str,
    compute_units: ct.ComputeUnit = ct.ComputeUnit.ALL,
) -> Dict[str, Any]:
  """Saves, compiles, and queries Apple MLComputePlan for actual device placement."""
  if isinstance(mlmodel, _DiskBackedCoreMLModel):
    if mlmodel.compiled is None:
      return {'status': 'DEFERRED_UNTIL_FALLBACK_USE'}
    compiled_path = mlmodel.compiled
    pkg_path = mlmodel.package
    if not pkg_path or not pathlib.Path(pkg_path).is_dir():
      raise ValueError(f'Compiled Core ML model lacks package provenance: {compiled_path}')
  else:
    work_path = pathlib.Path(work_dir)
    work_path.mkdir(parents=True, exist_ok=True)
    pkg_path = work_path / f"{name}.mlpackage"
    mlmodel.save(str(pkg_path))
    compiled_path = mlmodel.get_compiled_model_path()
  plan = MLComputePlan.load_from_path(compiled_path, compute_units=compute_units)

  device_op_counts: Dict[str, int] = {}
  device_cost_sums: Dict[str, float] = {}
  op_details = []

  program = plan.model_structure.program
  if program is not None and "main" in program.functions:
    block = program.functions["main"].block
    for op in block.operations:
      usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
      cost = plan.get_estimated_cost_for_mlprogram_operation(op)
      pref = type(usage.preferred_compute_device).__name__ if usage else "Unknown"
      supported = (
          [type(d).__name__ for d in usage.supported_compute_devices]
          if usage
          else []
      )
      weight = float(cost.weight) if cost is not None else 0.0
      device_op_counts[pref] = device_op_counts.get(pref, 0) + 1
      device_cost_sums[pref] = device_cost_sums.get(pref, 0.0) + weight
      op_details.append({
          "op": op.operator_name,
          "preferred_device": pref,
          "supported_devices": supported,
          "cost_weight": round(weight, 6),
      })

  return {
      "name": name,
      "compute_units": str(compute_units),
      "mlpackage_path": str(pkg_path),
      "compiled_path": str(compiled_path),
      "total_ops": len(op_details),
      "device_op_counts": device_op_counts,
      "device_cost_share": {k: round(v, 4) for k, v in device_cost_sums.items()},
      "ops": op_details,
  }


def _resolve_compute_units(name: str) -> ct.ComputeUnit:
  mapping = {
      "ALL": ct.ComputeUnit.ALL,
      "CPU_AND_NE": ct.ComputeUnit.CPU_AND_NE,
      "CPU_AND_GPU": ct.ComputeUnit.CPU_AND_GPU,
      "CPU_ONLY": ct.ComputeUnit.CPU_ONLY,
  }
  key = name.upper()
  if key not in mapping:
    raise ValueError(f"Unknown Core ML compute_units '{name}'; expected one of {sorted(mapping)}")
  return mapping[key]


def _resolve_precision(name: str) -> Any:
  key = name.lower()
  if key in ("fp16", "float16"):
    return ct.precision.FLOAT16
  if key in ("fp32", "float32"):
    return ct.precision.FLOAT32
  raise ValueError(f"Unknown Core ML precision '{name}'; expected fp16 or fp32")


class CoreMLHybridRuntime:
  """Manages compiled Core ML subgraphs for hybrid JAX+CoreML AlphaFold inference.

  Preserves exact Haiku parameter layout (no weight format changes) and falls back
  transparently to JAX CPU if any subgraph is unavailable or raises at runtime.
  """

  DEFAULT_SUBGRAPHS = (
      "evoformer_block_fused",
      "extra_msa_block_fused",
      "extra_msa_pair_stack",
  )

  LEGACY_PER_OP_SUBGRAPHS = (
      "pair_transition",
      "triangle_multiplication_outgoing",
      "triangle_multiplication_incoming",
      "structure_transition",
  )

  def __init__(
      self,
      precision: str = "fp16",
      compute_units: str = "CPU_AND_GPU",
      enabled_subgraphs: Sequence[str] = DEFAULT_SUBGRAPHS,
      work_dir: Optional[str | pathlib.Path] = None,
      inspect_first_layer_plan: bool = True,
      compact_main_msa: bool = False,
      experimental_ane_main_stack: bool = False,
      experimental_native_main: bool = False,
  ):
    self.precision_name = precision
    self.compute_units_name = compute_units
    self.compute_precision = _resolve_precision(precision)
    self.compute_units = _resolve_compute_units(compute_units)
    self.enabled_subgraphs = tuple(enabled_subgraphs)
    self.inspect_first_layer_plan = inspect_first_layer_plan
    self.compact_main_msa = bool(compact_main_msa)
    if experimental_ane_main_stack and compute_units != 'CPU_AND_GPU':
      raise ValueError('Experimental ANE Main stack requires the GPU base runtime')
    self.experimental_ane_main_stack = bool(experimental_ane_main_stack)
    if experimental_native_main and not experimental_ane_main_stack:
      raise ValueError('Native Main requires experimental ANE Main stack')
    self.experimental_native_main = bool(experimental_native_main)
    self.release_main_stack_after_call = self.experimental_native_main
    self.surgical_main_stack = None
    self.compaction_counts = {}
    self._compact_msa_models = {}
    self._compact_msa_failed = set()
    self._msa_model_options = None
    if work_dir is None:
      base = os.environ.get("LOOP_BUILD_ROOT") or os.environ.get("TMPDIR") or "."
      work_dir = pathlib.Path(base) / "coreml_hybrid_cache"
    self.work_dir = pathlib.Path(work_dir)
    self.work_dir.mkdir(parents=True, exist_ok=True)

    self._models: Dict[Tuple[str, int], ct.models.MLModel] = {}
    self._fused_pair_model: Optional[ct.models.MLModel] = None
    self._fused_msa_opm_model: Optional[ct.models.MLModel] = None
    self._fused_extra_row_model: Optional[ct.models.MLModel] = None
    self._fused_extra_col_model: Optional[ct.models.MLModel] = None
    self._fused_extra_trans_opm_model: Optional[ct.models.MLModel] = None
    self._fused_extra_trans_lr_model: Optional[ct.models.MLModel] = None
    self._fused_extra_opm_tile_model: Optional[ct.models.MLModel] = None
    self._protected_extra_pair_model: Optional[ct.models.MLModel] = None
    self._extra_shape_options = None
    self._extra_shape_models = {}
    self._extra_msa_depth = 0
    self._use_disk_models = False
    self._disk_models = {}
    self._disk_model_history = []
    self._extra_opm_s_contract: int = 0
    self._extra_opm_tile_i: int = 0
    self._pair_weights: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
    self._msa_opm_weights: Dict[Tuple[str, int], Dict[str, np.ndarray]] = {}
    self._extra_msa_weights: Dict[Tuple[str, int], Dict[str, Any]] = {}
    self._fused_pair_shape: Optional[Tuple[int, int, int]] = None
    self._fused_msa_shape: Optional[Tuple[int, int, int]] = None
    self._fused_extra_msa_shape: Optional[Tuple[int, int, int]] = None
    self._extra_msa_chunk_seq: int = 0
    self._extra_msa_chunk_res: int = 0
    self._compiled_shapes: Optional[Tuple[int, int, int]] = None
    self._preparation_key = None
    self.preparation_generation = 0
    self.compute_plans: Dict[str, Dict[str, Any]] = {}
    self.compile_stats: Dict[str, Any] = {}
    self.call_counts: Dict[str, int] = {}
    self.fallback_counts: Dict[str, int] = {}
    self.stage_timings: Dict[str, Any] = {}
    self.progress_hook: Optional[Any] = None
    self.last_runtime_error: Optional[BaseException] = None

  def _emit_progress(self, event: str, **fields: Any) -> None:
    hook = self.progress_hook
    if hook is not None:
      try:
        hook(event, **fields)
      except Exception:
        pass

  def _add_timing(self, key: str, seconds: float) -> None:
    self.stage_timings[key] = float(self.stage_timings.get(key, 0.0)) + float(seconds)

  def _build_model(self, builder, *, defer=False, **options):
    if not getattr(self, '_use_disk_models', False):
      return builder(**options)
    key = (builder, tuple(sorted(options.items())))
    if key not in self._disk_models:
      root = self.work_dir / 'disk_models' / f'gen_{self.preparation_generation}'
      self._disk_models[key] = _DiskBackedCoreMLModel(
          builder, options, root, self._disk_model_history)
    model = self._disk_models[key]
    if not defer:
      model.build()
    return model

  def prepare(
      self,
      params: Mapping[str, Mapping[str, Any]],
      num_res: int,
      num_seq: int = 0,
      num_extra_seq: int = 0,
      evoformer_prefix: str = "alphafold/alphafold_iteration/evoformer/evoformer_iteration",
      extra_msa_prefix: str = "alphafold/alphafold_iteration/evoformer/extra_msa_stack",
      structure_prefix: str = "alphafold/alphafold_iteration/structure_module/fold_iteration",
      num_evoformer_blocks: Optional[int] = None,
      extra_msa_chunk_seq: int = 512,
      extra_msa_chunk_res: int = 64,
      templates_enabled: bool = False,
      expected_main_seq: Optional[int] = None,
      compact_extra_msa: bool = False,
  ) -> Dict[str, Any]:
    """Compiles Core ML subgraphs for the given Haiku params and sequence length."""
    compact_extra_msa = (compact_extra_msa and self.precision_name == "fp16"
                         and self.compute_units_name == "CPU_AND_GPU")
    # Shape alone cannot identify either constant-weight models or the extracted
    # runtime weights. Hash contents rather than object identity: callers may
    # replace same-shaped tensors, or mutate NumPy parameters in place.
    digest = hashlib.sha256()
    for module_name in sorted(params):
      for name in sorted(params[module_name]):
        value = np.ascontiguousarray(params[module_name][name])
        metadata = (module_name, name, value.dtype.str, value.shape)
        digest.update(repr(metadata).encode())
        digest.update(memoryview(value).cast('B'))
    preparation_key = (
        digest.hexdigest(), num_res, num_seq, num_extra_seq,
        evoformer_prefix, extra_msa_prefix, structure_prefix,
        num_evoformer_blocks, extra_msa_chunk_seq, extra_msa_chunk_res,
        tuple(self.enabled_subgraphs), self.compute_precision, self.compute_units,
        self.inspect_first_layer_plan, str(self.work_dir),
        self.experimental_ane_main_stack, self.experimental_native_main, templates_enabled,
        getattr(self,'main_stack_architecture_unsupported',None),
        expected_main_seq, compact_extra_msa,
    )
    if self._preparation_key == (*preparation_key, repr(getattr(self, 'main_stack_heads', None))):
      return self.compile_stats

    self.close()
    self.compute_plans.clear()
    self.preparation_generation += 1
    self._use_disk_models = bool(
        self.experimental_ane_main_stack and not templates_enabled
        and not getattr(self, 'main_stack_architecture_unsupported', None))
    self._disk_model_history = []
    t0 = time.perf_counter()
    compiled_count = 0
    failed_subgraphs: List[str] = []

    def reject_allocation_failure(exc, stage):
      from alphafold.model.macos_coreml_resources import resource_failure
      failure = resource_failure(exc,
          shape=(num_seq, num_res, num_extra_seq), stage=stage)
      if failure is not None:
        self.last_runtime_error = failure
        raise failure from exc

    # Detect number of stacked Evoformer blocks from Haiku params.
    if num_evoformer_blocks is None:
      probe_key = f"{evoformer_prefix}/pair_transition/input_layer_norm"
      if probe_key in params and "scale" in params[probe_key]:
        arr = params[probe_key]["scale"]
        num_evoformer_blocks = int(arr.shape[0]) if arr.ndim == 2 else 1
      else:
        num_evoformer_blocks = 0

    # Observe estimates before graph construction, without vetoing an actual run.
    admission=None
    if self.experimental_ane_main_stack and not templates_enabled and num_evoformer_blocks:
      from alphafold.model.macos_coreml_shapes import allocation_estimate, admit
      probe=f'{evoformer_prefix}/msa_row_attention_with_pair_bias/attention'
      if probe in params:
        lp=_slice_layer_params(params,evoformer_prefix,0)
        row=lp[probe]['query_w']
        col=lp[f'{evoformer_prefix}/msa_column_attention/attention']['query_w']
        ts=lp[f'{evoformer_prefix}/triangle_attention_starting_node/attention']['query_w']
        te=lp[f'{evoformer_prefix}/triangle_attention_ending_node/attention']['query_w']
        cz=lp[f'{evoformer_prefix}/pair_transition/input_layer_norm']['scale'].shape[-1]
        outer=lp[f'{evoformer_prefix}/outer_product_mean']['output_w'].shape[0]
        heads=dict(row=int(row.shape[1]),col=int(col.shape[1]),
                   tri_start=int(ts.shape[1]),tri_end=int(te.shape[1]))
        self.main_stack_heads=heads
        size=sum(np.asarray(v).nbytes for module in params.values() for v in module.values())
        depth=num_seq if expected_main_seq is None else int(expected_main_seq)
        if not 1<=depth<=num_seq:
          raise ValueError('Invalid expected Main MSA depth')
        admission=admit(allocation_estimate((depth,num_res,row.shape[0],cz,num_evoformer_blocks),
            heads=heads,outer_channels=outer,weight_bytes=size,
            itemsize=2 if self.experimental_native_main else 4,
            backings=getattr(self,'main_stack_backings',True)))

    # 1. Shared runtime-parameterized fused Evoformer Pair Stack + MSA/OPM Stack.
    want_fused_evo = "evoformer_block_fused" in self.enabled_subgraphs
    want_fused_extra = "extra_msa_block_fused" in self.enabled_subgraphs
    want_fused_pair = (
        want_fused_evo
        or want_fused_extra
        or ("extra_msa_pair_stack" in self.enabled_subgraphs)
        or ("pair_stack_fused" in self.enabled_subgraphs)
    )
    pair_options = None

    if want_fused_pair and num_evoformer_blocks > 0:
      try:
        l0 = _slice_layer_params(params, evoformer_prefix, 0)
        c_z = int(l0[f"{evoformer_prefix}/pair_transition/input_layer_norm"]["scale"].shape[-1])
        c_trans = int(l0[f"{evoformer_prefix}/pair_transition/transition1"]["weights"].shape[-1])
        c_tri_mul = int(l0[f"{evoformer_prefix}/triangle_multiplication_outgoing/left_projection"]["weights"].shape[-1])
        ta_qw = l0[f"{evoformer_prefix}/triangle_attention_starting_node/attention"]["query_w"]
        ta_heads, ta_dim = int(ta_qw.shape[1]), int(ta_qw.shape[2])

        self._emit_progress("compile_start", subgraph="evoformer_pair_stack_fused", shape=[num_res, num_res, c_z])
        t_stage = time.perf_counter()
        pair_options = dict(
            num_res=num_res,
            c_z=c_z,
            c_hidden_tri_mul=c_tri_mul,
            c_hidden_tri_att=ta_dim,
            num_head=ta_heads,
            c_hidden_trans=c_trans,
            compute_precision=self.compute_precision,
            compute_units=self.compute_units,
        )
        defer_pair = self._use_disk_models and compact_extra_msa
        self._fused_pair_model = self._build_model(
            build_parameterized_pair_stack_coreml, defer=defer_pair, **pair_options)
        self._add_timing("compile_fused_pair_s", time.perf_counter() - t_stage)
        self._emit_progress("compile_done", subgraph="evoformer_pair_stack_fused", elapsed_s=time.perf_counter() - t_stage)
        self._fused_pair_shape = (num_res, num_res, c_z)
        compiled_count += int(not defer_pair)
        if self.inspect_first_layer_plan:
          self.compute_plans["evoformer_pair_stack_fused"] = inspect_compute_plan(
              self._fused_pair_model,
              self.work_dir,
              f"hybrid_fused_pair_stack_n{num_res}_{self.precision_name}",
              self.compute_units,
          )
        for layer_idx in range(num_evoformer_blocks):
          lp = _slice_layer_params(params, evoformer_prefix, layer_idx)
          self._pair_weights[(evoformer_prefix, layer_idx)] = extract_pair_stack_weights(lp, evoformer_prefix)
        if want_fused_extra or ("extra_msa_pair_stack" in self.enabled_subgraphs):
          extra_probe = f"{extra_msa_prefix}/pair_transition/input_layer_norm"
          if extra_probe in params and "scale" in params[extra_probe]:
            num_extra = int(params[extra_probe]["scale"].shape[0])
            for layer_idx in range(num_extra):
              lp = _slice_layer_params(params, extra_msa_prefix, layer_idx)
              self._pair_weights[(extra_msa_prefix, layer_idx)] = extract_pair_stack_weights(lp, extra_msa_prefix)
      except Exception as exc:
        reject_allocation_failure(exc, 'pair_graph_preparation')
        self._fused_pair_model = None
        self._fused_pair_shape = None
        self._pair_weights.clear()
        failed_subgraphs.append(f"evoformer_pair_stack_fused: {exc!r}")

    if want_fused_evo and num_evoformer_blocks > 0 and num_seq > 0 and self._fused_pair_model is not None:
      try:
        l0 = _slice_layer_params(params, evoformer_prefix, 0)
        att_r = l0[f"{evoformer_prefix}/msa_row_attention_with_pair_bias/attention"]
        c_m = int(att_r["query_w"].shape[0])
        num_head = int(att_r["query_w"].shape[1])
        c_head = int(att_r["query_w"].shape[2])
        c_z = int(l0[f"{evoformer_prefix}/msa_row_attention_with_pair_bias/feat_2d_norm"]["scale"].shape[-1])
        c_trans = int(l0[f"{evoformer_prefix}/msa_transition/transition1"]["weights"].shape[-1])
        c_outer = int(l0[f"{evoformer_prefix}/outer_product_mean"]["output_w"].shape[0])

        self._emit_progress("compile_start", subgraph="evoformer_msa_opm_fused", shape=[num_seq, num_res, c_m, c_z])
        t_stage = time.perf_counter()
        self._fused_msa_opm_model = self._build_model(
            build_parameterized_msa_opm_coreml, defer=self._use_disk_models,
            num_seq=num_seq,
            num_res=num_res,
            c_m=c_m,
            c_z=c_z,
            num_head=num_head,
            c_head=c_head,
            c_trans=c_trans,
            c_outer=c_outer,
            compute_precision=self.compute_precision,
            compute_units=self.compute_units,
        )
        self._add_timing("compile_fused_msa_opm_s", time.perf_counter() - t_stage)
        self._emit_progress("compile_done", subgraph="evoformer_msa_opm_fused", elapsed_s=time.perf_counter() - t_stage)
        self._fused_msa_shape = (num_seq, num_res, c_m)
        self._msa_model_options = dict(num_res=num_res, c_m=c_m, c_z=c_z,
            num_head=num_head, c_head=c_head, c_trans=c_trans, c_outer=c_outer,
            compute_precision=self.compute_precision, compute_units=self.compute_units)
        compiled_count += int(not self._use_disk_models)
        if self.inspect_first_layer_plan:
          self.compute_plans["evoformer_msa_opm_fused"] = inspect_compute_plan(
              self._fused_msa_opm_model,
              self.work_dir,
              f"hybrid_fused_msa_opm_s{num_seq}_n{num_res}_{self.precision_name}",
              self.compute_units,
          )
        for layer_idx in range(num_evoformer_blocks):
          lp = _slice_layer_params(params, evoformer_prefix, layer_idx)
          self._msa_opm_weights[(evoformer_prefix, layer_idx)] = extract_msa_opm_weights(lp, evoformer_prefix)
      except Exception as exc:
        reject_allocation_failure(exc, 'msa_graph_preparation')
        self._fused_msa_opm_model = None
        self._fused_msa_shape = None
        self._msa_opm_weights.clear()
        failed_subgraphs.append(f"evoformer_msa_opm_fused: {exc!r}")

    # 1b. Shared runtime-parameterized Core ML GPU offload for extra_msa_stack.
    extra_probe = f"{extra_msa_prefix}/msa_row_attention_with_pair_bias/attention"
    if (
        want_fused_extra
        and num_extra_seq > 0
        and self._fused_pair_model is not None
        and extra_probe in params
        and f"{extra_msa_prefix}/msa_column_global_attention/attention" in params
    ):
      try:
        num_extra_blocks = int(params[extra_probe]["query_w"].shape[0])
        el0 = _slice_layer_params(params, extra_msa_prefix, 0)
        att_r = el0[f"{extra_msa_prefix}/msa_row_attention_with_pair_bias/attention"]
        att_c = el0[f"{extra_msa_prefix}/msa_column_global_attention/attention"]
        if "gating_w" not in att_c:
          raise ValueError("extra_msa_stack GlobalAttention without gating is not supported in fused Core ML")
        ec_m = int(att_r["query_w"].shape[0])
        er_heads = int(att_r["query_w"].shape[1])
        er_head_dim = int(att_r["query_w"].shape[2])
        ec_heads = int(att_c["query_w"].shape[1])
        ec_head_dim = int(att_c["query_w"].shape[2])
        ec_z = int(el0[f"{extra_msa_prefix}/msa_row_attention_with_pair_bias/feat_2d_norm"]["scale"].shape[-1])
        ec_trans = int(el0[f"{extra_msa_prefix}/msa_transition/transition1"]["weights"].shape[-1])
        ec_outer = int(el0[f"{extra_msa_prefix}/outer_product_mean"]["output_w"].shape[0])

        chunk_s = min(int(num_extra_seq), max(1, int(extra_msa_chunk_seq)))
        chunk_r = min(int(num_res), max(1, int(extra_msa_chunk_res)))

        self._emit_progress("compile_start", subgraph="extra_msa_block_fused", shape=[num_extra_seq, num_res, ec_m, ec_z], chunk_seq=chunk_s, chunk_res=chunk_r)
        t_stage = time.perf_counter()
        safeguard = {"protect_layer_norms": True} if compact_extra_msa else {}
        self._fused_extra_row_model = self._build_model(
            build_parameterized_extra_msa_row_attn_coreml,
            chunk_seq=chunk_s,
            num_res=num_res,
            c_m=ec_m,
            num_head=er_heads,
            c_head=er_head_dim,
            compute_precision=self.compute_precision,
            compute_units=self.compute_units,
            **safeguard,
        )
        compiled_count += 1
        column_options = dict(
            chunk_res=chunk_r,
            c_m=ec_m,
            num_head=ec_heads,
            c_head=ec_head_dim,
            compute_precision=self.compute_precision,
            compute_units=self.compute_units,
            **safeguard,
        )
        if not compact_extra_msa:
          self._fused_extra_col_model = self._build_model(
              build_parameterized_extra_msa_col_global_attn_coreml,
              num_seq=num_extra_seq, **column_options)
          compiled_count += 1
        self._fused_extra_trans_lr_model = self._build_model(
            build_parameterized_extra_msa_trans_lr_coreml,
            chunk_seq=chunk_s,
            num_res=num_res,
            c_m=ec_m,
            c_trans=ec_trans,
            c_outer=ec_outer,
            compute_precision=self.compute_precision,
            compute_units=self.compute_units,
            **safeguard,
        )
        compiled_count += 1
        opm_tile_i = min(int(num_res), max(1, min(64, default_opm_tile_size(num_res, ec_outer))))
        lr_bytes_full = 2 * int(num_extra_seq) * int(num_res) * int(ec_outer) * 4
        if lr_bytes_full <= 768 * 1024 * 1024:
          opm_s_contract = int(num_extra_seq)
        else:
          opm_s_contract = min(int(num_extra_seq), max(int(chunk_s), 1024))
        opm_options = dict(
            tile_i=opm_tile_i,
            num_res=num_res,
            c_outer=ec_outer,
            c_z=ec_z,
            compute_precision=self.compute_precision,
            compute_units=self.compute_units,
        )
        if compact_extra_msa:
          self._protected_extra_pair_model = self._build_model(
              build_parameterized_pair_stack_coreml,
              **pair_options, **safeguard)
          self._extra_shape_options = column_options, opm_options
        else:
          self._fused_extra_opm_tile_model = self._build_model(
              build_parameterized_opm_tile_proj_coreml,
              s_contract=opm_s_contract, **opm_options)
        compiled_count += 1
        self._fused_extra_trans_opm_model = self._fused_extra_trans_lr_model
        self._extra_opm_s_contract = opm_s_contract
        self._extra_opm_tile_i = opm_tile_i
        self._add_timing("compile_fused_extra_s", time.perf_counter() - t_stage)
        self._emit_progress("compile_done", subgraph="extra_msa_block_fused", elapsed_s=time.perf_counter() - t_stage)

        self._fused_extra_msa_shape = (num_extra_seq, num_res, ec_m)
        self._extra_msa_depth = num_extra_blocks
        self._extra_msa_chunk_seq = chunk_s
        self._extra_msa_chunk_res = chunk_r

        if self.inspect_first_layer_plan:
          self.compute_plans["extra_msa_row_attn_fused"] = inspect_compute_plan(
              self._fused_extra_row_model,
              self.work_dir,
              f"hybrid_extra_row_cs{chunk_s}_n{num_res}_{self.precision_name}",
              self.compute_units,
          )
          self.compute_plans["extra_msa_trans_lr_fused"] = inspect_compute_plan(
              self._fused_extra_trans_lr_model,
              self.work_dir,
              f"hybrid_extra_trans_lr_cs{chunk_s}_n{num_res}_{self.precision_name}",
              self.compute_units,
          )
          if compact_extra_msa:
            self.compute_plans["extra_msa_pair_stack_fused"] = inspect_compute_plan(
                self._protected_extra_pair_model, self.work_dir,
                f"hybrid_extra_pair_n{num_res}_{self.precision_name}", self.compute_units)
          else:
            self.compute_plans["extra_msa_col_global_attn_fused"] = inspect_compute_plan(
                self._fused_extra_col_model, self.work_dir,
                f"hybrid_extra_col_s{num_extra_seq}_cr{chunk_r}_{self.precision_name}",
                self.compute_units)
            self.compute_plans["extra_msa_opm_tile_fused"] = inspect_compute_plan(
                self._fused_extra_opm_tile_model, self.work_dir,
                f"hybrid_extra_opm_tile_s{opm_s_contract}_ti{opm_tile_i}_n{num_res}_{self.precision_name}",
                self.compute_units)
        for layer_idx in range(num_extra_blocks):
          lp = _slice_layer_params(params, extra_msa_prefix, layer_idx)
          self._extra_msa_weights[(extra_msa_prefix, layer_idx)] = extract_extra_msa_weights(lp, extra_msa_prefix)
      except Exception as exc:
        reject_allocation_failure(exc, 'extra_graph_preparation')
        self._fused_extra_row_model = None
        self._fused_extra_col_model = None
        self._fused_extra_trans_opm_model = None
        self._fused_extra_trans_lr_model = None
        self._fused_extra_opm_tile_model = None
        self._protected_extra_pair_model = None
        self._extra_shape_options = None
        self._extra_opm_s_contract = 0
        self._extra_opm_tile_i = 0
        self._fused_extra_msa_shape = None
        self._extra_msa_depth = 0
        self._extra_msa_weights.clear()
        failed_subgraphs.append(f"extra_msa_block_fused: {exc!r}")

    # 2. Optional legacy per-layer subgraphs (only compiled if explicitly requested in enabled_subgraphs).
    legacy_evo_tags = (
        "pair_transition",
        "triangle_multiplication_outgoing",
        "triangle_multiplication_incoming",
        "msa_row_attention_with_pair_bias",
    )
    if any(tag in self.enabled_subgraphs for tag in legacy_evo_tags):
      for layer_idx in range(num_evoformer_blocks):
        layer_params = _slice_layer_params(params, evoformer_prefix, layer_idx)

        if "pair_transition" in self.enabled_subgraphs:
          mod_path = f"{evoformer_prefix}/pair_transition"
          try:
            mlm = build_transition_coreml(
                layer_params,
                mod_path,
                (num_res, num_res),
                compute_precision=self.compute_precision,
                compute_units=self.compute_units,
                ane_4d_layout=True,
            )
            self._models[(mod_path, layer_idx)] = mlm
            compiled_count += 1
            if self.inspect_first_layer_plan and layer_idx == 0:
              self.compute_plans["pair_transition"] = inspect_compute_plan(
                  mlm, self.work_dir, f"hybrid_pair_transition_n{num_res}", self.compute_units
              )
          except Exception as exc:
            reject_allocation_failure(exc, mod_path)
            failed_subgraphs.append(f"{mod_path}[{layer_idx}]: {exc!r}")

        for tri_name, eq in (
            ("triangle_multiplication_outgoing", "ikc,jkc->ijc"),
            ("triangle_multiplication_incoming", "kjc,kic->ijc"),
        ):
          if tri_name in self.enabled_subgraphs:
            mod_path = f"{evoformer_prefix}/{tri_name}"
            try:
              mlm = build_triangle_mult_coreml(
                  layer_params,
                  mod_path,
                  num_res,
                  equation=eq,
                  compute_precision=self.compute_precision,
                  compute_units=self.compute_units,
              )
              self._models[(mod_path, layer_idx)] = mlm
              compiled_count += 1
              if self.inspect_first_layer_plan and layer_idx == 0:
                self.compute_plans[tri_name] = inspect_compute_plan(
                    mlm, self.work_dir, f"hybrid_{tri_name}_n{num_res}", self.compute_units
                )
            except Exception as exc:
              reject_allocation_failure(exc, mod_path)
              failed_subgraphs.append(f"{mod_path}[{layer_idx}]: {exc!r}")

        if "msa_row_attention_with_pair_bias" in self.enabled_subgraphs and num_seq > 0:
          mod_path = f"{evoformer_prefix}/msa_row_attention_with_pair_bias"
          try:
            mlm = build_msa_row_attention_coreml(
                layer_params,
                mod_path,
                num_seq,
                num_res,
                compute_precision=self.compute_precision,
                compute_units=self.compute_units,
                ane_4d_layout=True,
            )
            self._models[(mod_path, layer_idx)] = mlm
            compiled_count += 1
            if self.inspect_first_layer_plan and layer_idx == 0:
              self.compute_plans["msa_row_attention_with_pair_bias"] = inspect_compute_plan(
                  mlm, self.work_dir, f"hybrid_msa_row_attn_n{num_res}_s{num_seq}", self.compute_units
              )
          except Exception as exc:
            reject_allocation_failure(exc, mod_path)
            failed_subgraphs.append(f"{mod_path}[{layer_idx}]: {exc!r}")

    # StructureModule FoldIteration Transition MLP (weights shared across all 8 iterations!).
    if "structure_transition" in self.enabled_subgraphs:
      if f"{structure_prefix}/transition_layer_norm" in params:
        try:
          mlm = build_structure_transition_coreml(
              params,
              structure_prefix,
              num_res,
              num_layers=3,
              compute_precision=self.compute_precision,
              compute_units=self.compute_units,
          )
          self._models[(f"{structure_prefix}/transition", -1)] = mlm
          compiled_count += 1
          if self.inspect_first_layer_plan:
            self.compute_plans["structure_transition"] = inspect_compute_plan(
                mlm, self.work_dir, f"hybrid_structure_transition_n{num_res}", self.compute_units
            )
        except Exception as exc:
          reject_allocation_failure(exc, 'structure_transition')
          failed_subgraphs.append(f"{structure_prefix}/transition: {exc!r}")

    self._compiled_shapes = (num_res, num_seq, num_extra_seq)
    self.compile_stats = {
        "parameter_sha256": digest.hexdigest(),
        "preparation_generation": self.preparation_generation,
        "num_res": num_res,
        "num_seq": num_seq,
        "num_extra_seq": num_extra_seq,
        "extra_msa_chunk_seq": self._extra_msa_chunk_seq,
        "extra_msa_chunk_res": self._extra_msa_chunk_res,
        "compact_extra_msa": self._extra_shape_options is not None,
        "num_evoformer_blocks": num_evoformer_blocks,
        "compiled_models": compiled_count,
        "compile_seconds": round(time.perf_counter() - t0, 3),
        "precision": self.precision_name,
        "compute_units": self.compute_units_name,
        "enabled_subgraphs": list(self.enabled_subgraphs),
        "work_dir": str(self.work_dir),
        "failed_subgraphs": failed_subgraphs,
        "disk_model_events": self._disk_model_history,
    }
    if self.experimental_ane_main_stack:
      self.compile_stats['main_stack_prepare_admission']=admission
      if admission is not None:
        self.compile_stats['main_stack_prepare_note']='diagnostic_only; actual allocation attempted'
      if templates_enabled or getattr(self,'main_stack_architecture_unsupported',None):
        self.compact_main_msa = False
        self.compile_stats['experimental_main_stack_unavailable'] = 'unsupported_templates_or_architecture'
      else:
        try:
          from alphafold.model.macos_coreml_stack_builder import build_stack
          self.surgical_main_stack = build_stack(self, layers=num_evoformer_blocks)
        except Exception as exc:
          reject_allocation_failure(exc, 'main_stack_preparation')
          self.surgical_main_stack = None
          self.compact_main_msa = False
          failed_subgraphs.append(f"experimental_main_stack: {exc!r}")
          self.fallback_counts['experimental_main_stack_prepare'] = self.fallback_counts.get(
              'experimental_main_stack_prepare', 0) + 1
          self.compile_stats['experimental_main_stack_error'] = repr(exc)
    # A partial failure must remain retryable, including at the same shape.
    if not failed_subgraphs:
      # Admission can infer head counts from the weights on the first call.
      self._preparation_key = (*preparation_key, repr(getattr(self, 'main_stack_heads', None)))
    return self.compile_stats

  def _shape_matches(
      self,
      actual: Optional[Sequence[int]],
      expected: Optional[Tuple[int, ...]],
      tag: str,
  ) -> bool:
    if actual is None:
      return True
    actual_t = tuple(int(d) for d in actual)
    if expected is None or actual_t != expected:
      self.fallback_counts[tag] = self.fallback_counts.get(tag, 0) + 1
      return False
    return True

  def has_fused_evoformer_block(
      self,
      module_path: str,
      msa_shape: Optional[Sequence[int]] = None,
      pair_shape: Optional[Sequence[int]] = None,
  ) -> bool:
    if not (
        self._fused_msa_opm_model is not None
        and self._fused_pair_model is not None
        and (module_path, 0) in self._msa_opm_weights
        and (module_path, 0) in self._pair_weights
    ):
      return False
    return (
        self._shape_matches(msa_shape, self._fused_msa_shape, f"{module_path}/msa_shape_mismatch")
        and self._shape_matches(pair_shape, self._fused_pair_shape, f"{module_path}/pair_shape_mismatch")
    )

  def has_fused_extra_msa_block(
      self,
      module_path: str,
      msa_shape: Optional[Sequence[int]] = None,
      pair_shape: Optional[Sequence[int]] = None,
  ) -> bool:
    if not (
        self._fused_extra_row_model is not None
        and (self._fused_extra_col_model is not None or self._extra_shape_options is not None)
        and self._fused_extra_trans_lr_model is not None
        and (self._fused_extra_opm_tile_model is not None or self._extra_shape_options is not None)
        and self._fused_pair_model is not None
        and (module_path, 0) in self._extra_msa_weights
        and (module_path, 0) in self._pair_weights
    ):
      return False
    return (
        self._shape_matches(msa_shape, self._fused_extra_msa_shape, f"{module_path}/extra_msa_shape_mismatch")
        and self._shape_matches(pair_shape, self._fused_pair_shape, f"{module_path}/pair_shape_mismatch")
    )

  def has_fused_pair_stack(
      self,
      module_path: str,
      pair_shape: Optional[Sequence[int]] = None,
  ) -> bool:
    if not (
        self._fused_pair_model is not None
        and (module_path, 0) in self._pair_weights
    ):
      return False
    return self._shape_matches(
        pair_shape, self._fused_pair_shape, f"{module_path}/pair_shape_mismatch"
    )

  def run_evoformer_block_fused(
      self,
      module_path: str,
      layer_idx: int,
      msa_act: np.ndarray,
      msa_mask: np.ndarray,
      pair_act: np.ndarray,
      pair_mask: np.ndarray,
  ) -> Tuple[np.ndarray, np.ndarray]:
    """Runs full Evoformer block (MSA stack + OPM + Pair stack) via 2 shared Core ML models."""
    idx = int(layer_idx)
    msa_model = self._fused_msa_opm_model
    inverse = None
    original_msa, original_mask = msa_act, msa_mask
    if self.compact_main_msa:
      from alphafold.model.msa_compaction import main_msa_plan
      plan, reason = main_msa_plan(msa_act, msa_mask)
      if plan is not None and self._msa_model_options is not None:
        kept, candidate_inverse = plan
        rows = len(kept)
        if rows not in self._compact_msa_failed:
          try:
            if rows not in self._compact_msa_models:
              if len(self._compact_msa_models) >= 4:
                raise RuntimeError('Main MSA compact model cache limit (4 shapes)')
              compact_start = time.perf_counter()
              self._compact_msa_models[rows] = build_parameterized_msa_opm_coreml(
                  num_seq=rows, **self._msa_model_options)
              self.compile_stats.setdefault('compact_prepare_s', {})[str(rows)] = (
                  time.perf_counter() - compact_start)
              try:
                path = self._compact_msa_models[rows].get_compiled_model_path()
                self.compile_stats.setdefault('compact_compiled_paths', {})[str(rows)] = path
              except Exception as exc:
                self.compile_stats.setdefault('compact_path_unavailable', {})[str(rows)] = repr(exc)
            msa_model = self._compact_msa_models[rows]
            msa_act, msa_mask = msa_act[kept], msa_mask[kept]
            inverse = candidate_inverse
          except Exception as exc:
            from alphafold.model.macos_coreml_resources import resource_failure
            failure=resource_failure(exc,shape=(*msa_act.shape,pair_act.shape[-1]),stage='gpu_compact_preparation')
            if failure is not None:
              self.last_runtime_error=failure
              raise failure from exc
            self._compact_msa_failed.add(rows)
            self.fallback_counts['compact_main_msa_compile'] = self.fallback_counts.get(
                'compact_main_msa_compile', 0) + 1
            self.compile_stats.setdefault('compaction_failures', []).append(repr(exc))
            reason = 'compile_fallback'
        else:
          reason = 'failed_bucket_fallback'
      self.compaction_counts[reason] = self.compaction_counts.get(reason, 0) + 1
    t_copy0 = time.perf_counter()
    feed_msa = {
        "msa_act": _as_c_f32(msa_act),
        "msa_mask": _as_c_f32(msa_mask),
        "pair_act": _as_c_f32(pair_act),
    }
    feed_msa.update(self._msa_opm_weights[(module_path, idx)])
    self._add_timing("main_gpu_copy_s", time.perf_counter() - t_copy0)
    t_msa0 = time.perf_counter()
    try:
      out_msa = msa_model.predict(feed_msa)
    except Exception as exc:
      from alphafold.model.macos_coreml_resources import resource_failure
      failure=resource_failure(exc,shape=(*msa_act.shape,pair_act.shape[-1]),stage='gpu_msa_inference')
      if failure is not None:
        self.last_runtime_error=failure
        raise failure from exc
      if inverse is None:
        raise
      self._compact_msa_failed.add(len(msa_act))
      self.fallback_counts['compact_main_msa_runtime'] = self.fallback_counts.get(
          'compact_main_msa_runtime', 0) + 1
      self.compile_stats.setdefault('compaction_failures', []).append(repr(exc))
      msa_act, msa_mask, inverse = original_msa, original_mask, None
      feed_msa.update(msa_act=_as_c_f32(msa_act), msa_mask=_as_c_f32(msa_mask))
      out_msa = self._fused_msa_opm_model.predict(feed_msa)
    self._add_timing("main_gpu_msa_opm_s", time.perf_counter() - t_msa0)
    t_copy1 = time.perf_counter()
    if inverse is not None:
      out_msa['msa_out'] = out_msa['msa_out'][inverse]
      self.compaction_counts['executed'] = self.compaction_counts.get('executed', 0) + 1

    feed_pair = {
        "pair_act": _as_c_f32(out_msa["pair_out"]),
        "pair_mask": _as_c_f32(pair_mask),
    }
    feed_pair.update(self._pair_weights[(module_path, idx)])
    self._add_timing("main_gpu_copy_s", time.perf_counter() - t_copy1)
    t_pair0 = time.perf_counter()
    out_pair = self._fused_pair_model.predict(feed_pair)
    self._add_timing("main_gpu_pair_s", time.perf_counter() - t_pair0)

    self.call_counts[f"{module_path}/fused_block"] = (
        self.call_counts.get(f"{module_path}/fused_block", 0) + 1
    )
    t_copy2 = time.perf_counter()
    res = (
        np.array(out_msa["msa_out"], dtype=msa_act.dtype, copy=True, order="C"),
        np.array(out_pair["out"], dtype=pair_act.dtype, copy=True, order="C"),
    )
    self._add_timing("main_gpu_copy_s", time.perf_counter() - t_copy2)
    return res

  def _extra_models_for_depth(self, rows):
    """Compile column attention and OPM together for a compact row count."""
    contract_rows = int(self._extra_opm_s_contract)
    if self._extra_shape_options is None:
      return self._fused_extra_col_model, self._fused_extra_opm_tile_model, contract_rows
    contract_rows = min(rows, contract_rows)
    if rows not in self._extra_shape_models:
      started = time.perf_counter()
      column_options, opm_options = self._extra_shape_options
      self._emit_progress("compile_start", subgraph="extra_msa_compact_shape", rows=rows)
      try:
        column = CoreMLHybridRuntime._build_model(
            self, build_parameterized_extra_msa_col_global_attn_coreml,
            num_seq=rows, **column_options)
        opm = CoreMLHybridRuntime._build_model(
            self, build_parameterized_opm_tile_proj_coreml,
            s_contract=contract_rows, **opm_options)
      except Exception as exc:
        from alphafold.model.macos_coreml_resources import resource_failure
        failure = resource_failure(
            exc, shape=(rows, opm_options["num_res"], column_options["c_m"]),
            stage="extra_msa_compact_preparation")
        if failure is not None:
          raise failure from exc
        raise
      if self.inspect_first_layer_plan:
        for label, model in ((f"extra_col_s{rows}", column),
                             (f"extra_opm_s{contract_rows}_k{rows}", opm)):
          try:
            self.compute_plans[label] = inspect_compute_plan(
                model, self.work_dir, f"hybrid_{label}_{self.precision_name}", self.compute_units)
          except Exception as exc:
            self.compute_plans[label] = {"error": repr(exc)}
      self._extra_shape_models[rows] = column, opm
      elapsed = time.perf_counter() - started
      self._add_timing("extra_compile_shape_s", elapsed)
      self._emit_progress("compile_done", subgraph="extra_msa_compact_shape",
                          rows=rows, elapsed_s=elapsed)
    return (*self._extra_shape_models[rows], contract_rows)

  def has_compact_extra_msa_stack(self, module_path, msa_shape, pair_shape, depth):
    return (
        self._extra_shape_options is not None and
        self.has_fused_extra_msa_block(module_path, msa_shape, pair_shape) and
        all((module_path, index) in self._extra_msa_weights and
            (module_path, index) in self._pair_weights for index in range(depth))
    )

  def has_raw_extra_msa_stack(self, module_path, msa_shape, pair_shape, depth, batch):
    if not self._use_disk_models or depth < 1:
      return False
    import jax.numpy as jnp
    from alphafold.model.msa_compaction import RAW_EXTRA_KEYS

    return (
        all(batch[key].ndim == 2 and batch[key].shape == msa_shape[:2]
            for key in RAW_EXTRA_KEYS)
        and batch['target_feat'].dtype == jnp.float32
        and jnp.issubdtype(batch['extra_msa'].dtype, jnp.integer)
        and jnp.result_type(batch['extra_has_deletion'], batch['extra_deletion_value'],
                            jnp.float32) == jnp.float32
        and self.has_fused_extra_msa_block(module_path, msa_shape, pair_shape)
        and all((module_path, index) in self._extra_msa_weights
                and (module_path, index) in self._pair_weights for index in range(depth))
    )

  def evict_extra_msa_models(self):
    extra_models = (
        self._fused_extra_row_model, self._fused_extra_col_model,
        self._fused_extra_trans_lr_model, self._fused_extra_opm_tile_model,
        self._protected_extra_pair_model or self._fused_pair_model,
    )
    self._evict_disk_models((*extra_models, *(model for models in
                            self._extra_shape_models.values() for model in models)))

  def finish_extra_msa_block(self, index):
    """Release Extra models after the last dense block or a callback failure."""
    if index + 1 == self._extra_msa_depth or self.last_runtime_error is not None:
      self.evict_extra_msa_models()

  @staticmethod
  def _evict_disk_models(models):
    released = False
    for model in models:
      if isinstance(model, _DiskBackedCoreMLModel) and model.evict(collect=False):
        released = True
    if released:
      gc.collect()

  def run_raw_extra_msa_stack(self, module_path, depth, project, msa, has_deletion,
                              deletion_value, mask, pair, pair_mask, weights, bias):
    """Project raw Extra features into owned staging and return only Pair."""
    from alphafold.model.msa_compaction import project_extra_msa, raw_extra_msa_plan

    if self.last_runtime_error is not None:
      return np.zeros(pair.shape, dtype=pair.dtype)
    owned = owned_mask = None
    try:
      msa, has_deletion, deletion_value, mask, pair, pair_mask, weights, bias = map(
          np.asarray, (msa, has_deletion, deletion_value, mask, pair,
                       pair_mask, weights, bias))
      if self._extra_shape_options is None:
        keep, reason = None, 'dense_specialization'
      else:
        keep, reason = raw_extra_msa_plan(
            msa, has_deletion, deletion_value, mask, weights, bias)
      owned = project_extra_msa(project, (msa, has_deletion, deletion_value),
                                weights, bias, keep)
      owned_mask = (_as_c_f32(mask) if keep is None
                    else np.ascontiguousarray(mask[keep], dtype=np.float32))
      counter = f'extra_msa/{reason}'
      self.compaction_counts[counter] = self.compaction_counts.get(counter, 0) + 1
      for index in range(depth):
        owned, pair = self.run_extra_msa_block_fused(
            module_path, index, owned, owned_mask, pair, pair_mask, owned_msa=True)
    except Exception as exc:
      traceback.clear_frames(exc.__traceback__)
      self.last_runtime_error = exc
    finally:
      del owned, owned_mask
      self.evict_extra_msa_models()
    if self.last_runtime_error is None:
      return pair
    return np.zeros(pair.shape, dtype=pair.dtype)

  def run_compact_extra_msa_stack(self, module_path, depth, msa, mask, pair, pair_mask):
    """Use one writable staging buffer and return only the Pair activation."""
    from alphafold.model.msa_compaction import extra_msa_plan

    start = time.perf_counter()
    msa, mask, pair, pair_mask = map(np.asarray, (msa, mask, pair, pair_mask))
    keep, reason = extra_msa_plan(msa, mask)
    if keep is not None:
      # Advanced indexing already owns the selected rows.
      msa, mask = msa[keep], mask[keep]
      msa = np.ascontiguousarray(msa, dtype=np.float32)
      mask = np.ascontiguousarray(mask, dtype=np.float32)
    else:
      msa, mask = _as_c_f32(msa), _as_c_f32(mask)
    counter = f"extra_msa/{reason}"
    self.compaction_counts[counter] = self.compaction_counts.get(counter, 0) + 1
    self._add_timing("extra_copy_s", time.perf_counter() - start)
    try:
      for index in range(depth):
        msa, pair = self.run_extra_msa_block_fused(
            module_path, index, msa, mask, pair, pair_mask, owned_msa=True)
      return pair
    except Exception as exc:
      traceback.clear_frames(exc.__traceback__)
      raise
    finally:
      del msa, mask
      evict = getattr(self, 'evict_extra_msa_models', None)
      if evict is not None:
        evict()

  def run_extra_msa_block_fused(
      self,
      module_path: str,
      layer_idx: int,
      msa_act: np.ndarray,
      msa_mask: np.ndarray,
      pair_act: np.ndarray,
      pair_mask: np.ndarray,
      *,
      owned_msa: bool = False,
  ) -> Tuple[np.ndarray, np.ndarray]:
    """Runs full Extra-MSA block (RowAttn + ColGlobalAttn + Trans + OPM + PairStack) via Core ML."""
    t_extra_total = time.perf_counter()
    idx = int(layer_idx)
    w = self._extra_msa_weights[(module_path, idx)]
    s_total, n_res, c_m = msa_act.shape
    cs = self._extra_msa_chunk_seq
    cr = self._extra_msa_chunk_res
    column_model, opm_model, s_contract = self._extra_models_for_depth(s_total)

    t_c = time.perf_counter()
    if owned_msa:
      if msa_act.dtype != np.float32 or not msa_act.flags.c_contiguous or not msa_act.flags.writeable:
        raise TypeError("Owned Extra MSA staging must be writable contiguous FP32")
      msa_f32 = msa_act
      mask_f32 = np.ascontiguousarray(msa_mask, dtype=np.float32)
      pair_f32 = np.ascontiguousarray(pair_act, dtype=np.float32)
    else:
      msa_f32 = _as_c_f32(msa_act)
      mask_f32 = _as_c_f32(msa_mask)
      pair_f32 = _as_c_f32(pair_act)
    self._add_timing("extra_copy_s", time.perf_counter() - t_c)

    # 1. Precompute pair bias [1, H, N, N] once per layer (tiny fp32 op on CPU).
    t_pb = time.perf_counter()
    pb_w = w["pair_bias"]
    p_mean = pair_f32.mean(axis=-1, keepdims=True)
    p_var = np.mean((pair_f32 - p_mean) ** 2, axis=-1, keepdims=True)
    p_norm = (pair_f32 - p_mean) / np.sqrt(p_var + LAYER_NORM_EPS) * pb_w["mr_fn_s"] + pb_w["mr_fn_b"]
    pair_bias = np.ascontiguousarray(
        np.einsum("ijc,ch->hij", p_norm, pb_w["mr_fb_w"], optimize=True)[None, ...],
        dtype=np.float32,
    )
    self._add_timing("extra_pair_bias_s", time.perf_counter() - t_pb)

    # 2. Chunked MSARowAttentionWithPairBias along S_extra (in-place buffer reuse).
    t_row = time.perf_counter()
    msa_buf = msa_f32
    row_w = w["row"]
    for s0 in range(0, s_total, cs):
      s1 = min(s0 + cs, s_total)
      valid = s1 - s0
      if valid == cs:
        m_chunk = np.ascontiguousarray(msa_buf[s0:s1])
        mk_chunk = np.ascontiguousarray(mask_f32[s0:s1])
      else:
        m_chunk = np.zeros((cs, n_res, c_m), dtype=np.float32)
        mk_chunk = np.zeros((cs, n_res), dtype=np.float32)
        m_chunk[:valid] = msa_buf[s0:s1]
        mk_chunk[:valid] = mask_f32[s0:s1]
      feed_row = {
          "msa_act": m_chunk,
          "msa_mask": mk_chunk,
          "pair_bias": pair_bias,
      }
      feed_row.update(row_w)
      out_row = self._fused_extra_row_model.predict(feed_row)["msa_out"]
      msa_buf[s0:s1] = out_row[:valid]
    self._add_timing("extra_row_s", time.perf_counter() - t_row)

    # 3. Chunked MSAColumnGlobalAttention along N_res (in-place buffer reuse).
    t_col = time.perf_counter()
    col_w = w["col"]
    for r0 in range(0, n_res, cr):
      r1 = min(r0 + cr, n_res)
      valid = r1 - r0
      m_t = np.transpose(msa_buf[:, r0:r1, :], (1, 0, 2))
      mk_t = np.transpose(mask_f32[:, r0:r1], (1, 0))[:, :, None]
      if valid == cr:
        m_chunk = np.ascontiguousarray(m_t)
        mk_chunk = np.ascontiguousarray(mk_t)
      else:
        m_chunk = np.zeros((cr, s_total, c_m), dtype=np.float32)
        mk_chunk = np.zeros((cr, s_total, 1), dtype=np.float32)
        m_chunk[:valid] = m_t
        mk_chunk[:valid] = mk_t
      feed_col = {
          "msa_act_t": m_chunk,
          "msa_mask_t": mk_chunk,
      }
      feed_col.update(col_w)
      out_col = column_model.predict(feed_col)["msa_out_t"]
      msa_buf[:, r0:r1, :] = np.transpose(out_col[:valid], (1, 0, 2))
    self._add_timing("extra_col_s", time.perf_counter() - t_col)

    # 4. Chunked MSATransition + exact Streaming OPM (projected once per S-block over active rows).
    t_to = time.perf_counter()
    opm_sum = np.zeros_like(pair_f32, dtype=np.float32)
    to_w = w["trans_opm"]
    lr_w = {k: v for k, v in to_w.items() if k != "op_ow"}
    op_ow = to_w["op_ow"]
    c_outer = int(lr_w["op_lp_w"].shape[-1])
    tile_i = int(self._extra_opm_tile_i)
    left_buf: Optional[np.ndarray] = None
    right_buf: Optional[np.ndarray] = None
    buf_count = 0

    def _flush_opm_buf() -> None:
      nonlocal buf_count
      if buf_count == 0 or left_buf is None or right_buf is None:
        return
      if buf_count < s_contract:
        left_buf[buf_count:s_contract] = 0.0
        right_buf[buf_count:s_contract] = 0.0
      right_mat = np.ascontiguousarray(right_buf.reshape(s_contract, n_res * c_outer))
      for i0 in range(0, n_res, tile_i):
        i1 = min(i0 + tile_i, n_res)
        v = i1 - i0
        lt = np.transpose(left_buf[:, i0:i1, :], (1, 2, 0)).reshape(v * c_outer, s_contract)
        if v < tile_i:
          lm = np.zeros((tile_i * c_outer, s_contract), dtype=np.float32)
          lm[:v * c_outer] = lt
        else:
          lm = np.ascontiguousarray(lt)
        pt = opm_model.predict({
            "left_mat": lm,
            "right_mat": right_mat,
            "op_ow": op_ow,
        })["opm_tile_proj"]
        opm_sum[i0:i1] += np.asarray(pt[:v], dtype=np.float32)
      buf_count = 0

    for s0 in range(0, s_total, cs):
      s1 = min(s0 + cs, s_total)
      valid = s1 - s0
      if valid == cs:
        m_chunk = np.ascontiguousarray(msa_buf[s0:s1])
        mk_chunk = np.ascontiguousarray(mask_f32[s0:s1])
      else:
        m_chunk = np.zeros((cs, n_res, c_m), dtype=np.float32)
        mk_chunk = np.zeros((cs, n_res), dtype=np.float32)
        m_chunk[:valid] = msa_buf[s0:s1]
        mk_chunk[:valid] = mask_f32[s0:s1]
      feed_lr = {
          "msa_act": m_chunk,
          "msa_mask": mk_chunk,
      }
      feed_lr.update(lr_w)
      out_lr = self._fused_extra_trans_lr_model.predict(feed_lr)
      msa_buf[s0:s1] = out_lr["msa_out"][:valid]

      active_idx = np.flatnonzero(np.any(mk_chunk[:valid] != 0.0, axis=1))
      if active_idx.size == 0:
        continue
      if left_buf is None:
        left_buf = np.empty((s_contract, n_res, c_outer), dtype=np.float32)
        right_buf = np.empty((s_contract, n_res, c_outer), dtype=np.float32)
      l_act = np.asarray(out_lr["left"], dtype=np.float32)[active_idx]
      r_act = np.asarray(out_lr["right"], dtype=np.float32)[active_idx]
      pos = 0
      while pos < active_idx.size:
        take = min(s_contract - buf_count, active_idx.size - pos)
        left_buf[buf_count:buf_count + take] = l_act[pos:pos + take]
        right_buf[buf_count:buf_count + take] = r_act[pos:pos + take]
        buf_count += take
        pos += take
        if buf_count == s_contract:
          _flush_opm_buf()
    _flush_opm_buf()
    del left_buf, right_buf

    norm = (mask_f32.T @ mask_f32)[:, :, None] + np.float32(1e-3)
    pair_after_opm = pair_f32 + (opm_sum + w["op_ob"]) / norm
    self._add_timing("extra_trans_opm_s", time.perf_counter() - t_to)

    # 5. Fused 5-op Pair Stack via shared parameterized Core ML model.
    t_ep = time.perf_counter()
    feed_pair = {
        "pair_act": _as_c_f32(pair_after_opm),
        "pair_mask": _as_c_f32(pair_mask),
    }
    feed_pair.update(self._pair_weights[(module_path, idx)])
    pair_model = self._protected_extra_pair_model or self._fused_pair_model
    out_pair = pair_model.predict(feed_pair)
    self._add_timing("extra_pair_s", time.perf_counter() - t_ep)

    self.call_counts[f"{module_path}/fused_extra_block"] = (
        self.call_counts.get(f"{module_path}/fused_extra_block", 0) + 1
    )
    t_c2 = time.perf_counter()
    res = (
        msa_buf if msa_buf.dtype == msa_act.dtype else np.array(msa_buf, dtype=msa_act.dtype, copy=True, order="C"),
        np.array(out_pair["out"], dtype=pair_act.dtype, copy=True, order="C"),
    )
    self._add_timing("extra_copy_s", time.perf_counter() - t_c2)
    self._add_timing("extra_block_total_s", time.perf_counter() - t_extra_total)
    return res

  def run_pair_stack_fused(
      self,
      module_path: str,
      layer_idx: int,
      pair_act: np.ndarray,
      pair_mask: np.ndarray,
  ) -> np.ndarray:
    """Runs fused 5-op Pair Stack via shared parameterized Core ML model."""
    idx = int(layer_idx)
    feed_pair = {
        "pair_act": _as_c_f32(pair_act),
        "pair_mask": _as_c_f32(pair_mask),
    }
    feed_pair.update(self._pair_weights[(module_path, idx)])
    out_pair = self._fused_pair_model.predict(feed_pair)
    self.call_counts[f"{module_path}/fused_pair_stack"] = (
        self.call_counts.get(f"{module_path}/fused_pair_stack", 0) + 1
    )
    return np.array(out_pair["out"], dtype=pair_act.dtype, copy=True, order="C")

  def has_subgraph(self, module_path: str, layer_idx: Optional[int] = None) -> bool:
    if layer_idx is None:
      return (module_path, -1) in self._models or (module_path, 0) in self._models
    return (module_path, int(layer_idx)) in self._models

  def run_transition_2d(self, module_path: str, layer_idx: int, x: np.ndarray) -> np.ndarray:
    """Runs 2D Transition [H, W, C] via 4D NCHW Core ML."""
    mlm = self._models[(module_path, int(layer_idx))]
    x_4d = np.array(np.transpose(x, (2, 0, 1))[None, ...], dtype=np.float32, copy=True, order="C")
    out_4d = mlm.predict({"x": x_4d})["out"]
    self.call_counts[module_path] = self.call_counts.get(module_path, 0) + 1
    return np.array(np.transpose(out_4d[0], (1, 2, 0)), dtype=x.dtype, copy=True, order="C")

  def run_triangle_mult(
      self,
      module_path: str,
      layer_idx: int,
      pair_act: np.ndarray,
      pair_mask: np.ndarray,
  ) -> np.ndarray:
    """Runs TriangleMultiplication [N, N, C] via 4D NCHW Core ML."""
    mlm = self._models[(module_path, int(layer_idx))]
    x_4d = np.array(np.transpose(pair_act, (2, 0, 1))[None, ...], dtype=np.float32, copy=True, order="C")
    m_4d = np.array(pair_mask[None, None, :, :], dtype=np.float32, copy=True, order="C")
    out_4d = mlm.predict({"pair_act": x_4d, "pair_mask": m_4d})["out"]
    self.call_counts[module_path] = self.call_counts.get(module_path, 0) + 1
    return np.array(np.transpose(out_4d[0], (1, 2, 0)), dtype=pair_act.dtype, copy=True, order="C")

  def run_structure_transition(self, module_path: str, act: np.ndarray) -> np.ndarray:
    """Runs StructureModule FoldIteration Transition [N, C_s] via 4D NCHW Core ML."""
    mlm = self._models[(module_path, -1)]
    x_4d = np.array(act.T[None, :, None, :], dtype=np.float32, copy=True, order="C")
    out_4d = mlm.predict({"x": x_4d})["out"]
    self.call_counts[module_path] = self.call_counts.get(module_path, 0) + 1
    return np.array(out_4d[0, :, 0, :].T, dtype=act.dtype, copy=True, order="C")

  def run_msa_row_attention(
      self,
      module_path: str,
      layer_idx: int,
      msa_act: np.ndarray,
      msa_mask: np.ndarray,
      pair_act: np.ndarray,
  ) -> np.ndarray:
    """Runs MSARowAttentionWithPairBias via 4D NCHW Core ML."""
    mlm = self._models[(module_path, int(layer_idx))]
    m_4d = np.array(np.transpose(msa_act, (2, 0, 1))[None, ...], dtype=np.float32, copy=True, order="C")
    mm_4d = np.array(msa_mask[None, None, :, :], dtype=np.float32, copy=True, order="C")
    p_4d = np.array(np.transpose(pair_act, (2, 0, 1))[None, ...], dtype=np.float32, copy=True, order="C")
    out_4d = mlm.predict({"msa_act": m_4d, "msa_mask": mm_4d, "pair_act": p_4d})["out"]
    self.call_counts[module_path] = self.call_counts.get(module_path, 0) + 1
    return np.array(np.transpose(out_4d[0], (1, 2, 0)), dtype=msa_act.dtype, copy=True, order="C")

  def close(self) -> None:
    """Releases compiled Core ML model references to free unified memory."""
    if self.surgical_main_stack is not None:
      self.surgical_main_stack.close()
    self.surgical_main_stack = None
    self._models.clear()
    self._compact_msa_models.clear()
    self._compact_msa_failed.clear()
    self._msa_model_options = None
    self._fused_pair_model = None
    self._fused_msa_opm_model = None
    self._fused_extra_row_model = None
    self._fused_extra_col_model = None
    self._fused_extra_trans_opm_model = None
    self._fused_extra_trans_lr_model = None
    self._fused_extra_opm_tile_model = None
    self._protected_extra_pair_model = None
    self._extra_shape_options = None
    self._extra_shape_models.clear()
    self._extra_msa_depth = 0
    self._evict_disk_models(self._disk_models.values())
    self._disk_models.clear()
    self._extra_opm_s_contract = 0
    self._extra_opm_tile_i = 0
    self._pair_weights.clear()
    self._msa_opm_weights.clear()
    self._extra_msa_weights.clear()
    self._fused_pair_shape = None
    self._fused_msa_shape = None
    self._fused_extra_msa_shape = None
    self._extra_msa_chunk_seq = 0
    self._extra_msa_chunk_res = 0
    self._compiled_shapes = None
    self._preparation_key = None


@contextlib.contextmanager
def active_coreml_runtime(
    runtime: Optional[CoreMLHybridRuntime],
) -> Iterator[Optional[CoreMLHybridRuntime]]:
  token = _ACTIVE_RUNTIME.set(runtime)
  try:
    yield runtime
  finally:
    _ACTIVE_RUNTIME.reset(token)


def get_active_coreml_runtime() -> Optional[CoreMLHybridRuntime]:
  return _ACTIVE_RUNTIME.get()
