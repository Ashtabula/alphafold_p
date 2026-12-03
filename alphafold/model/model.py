# Copyright 2021 DeepMind Technologies Limited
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

"""Code for constructing the model."""

import copy
import sys
import time
from typing import Any, Mapping, Optional, Sequence

from absl import logging
from alphafold.common import confidence
from alphafold.model import features
from alphafold.model import modules
from alphafold.model import modules_multimer
import haiku as hk
import jax
from jax import tree
import ml_collections
import numpy as np

if sys.platform == 'darwin':
  try:
    from alphafold.model import macos_coreml as _macos_coreml
  except Exception:  # pylint: disable=broad-except
    _macos_coreml = None
else:
  _macos_coreml = None


def get_confidence_metrics(
    prediction_result: Mapping[str, Any], multimer_mode: bool
) -> Mapping[str, Any]:
  """Post processes prediction_result to get confidence metrics."""
  confidence_metrics = {}
  confidence_metrics['plddt'] = confidence.compute_plddt(
      prediction_result['predicted_lddt']['logits']
  )
  if 'predicted_aligned_error' in prediction_result:
    confidence_metrics.update(
        confidence.compute_predicted_aligned_error(
            logits=prediction_result['predicted_aligned_error']['logits'],
            breaks=prediction_result['predicted_aligned_error']['breaks'],
        )
    )
    confidence_metrics['ptm'] = confidence.predicted_tm_score(
        logits=prediction_result['predicted_aligned_error']['logits'],
        breaks=prediction_result['predicted_aligned_error']['breaks'],
        asym_id=None,
    )
    if multimer_mode:
      # Compute the ipTM only for the multimer model.
      confidence_metrics['iptm'] = confidence.predicted_tm_score(
          logits=prediction_result['predicted_aligned_error']['logits'],
          breaks=prediction_result['predicted_aligned_error']['breaks'],
          asym_id=prediction_result['predicted_aligned_error']['asym_id'],
          interface=True,
      )
      confidence_metrics['ranking_confidence'] = (
          0.8 * confidence_metrics['iptm'] + 0.2 * confidence_metrics['ptm']
      )

  if not multimer_mode:
    # Monomer models use mean pLDDT for model ranking.
    confidence_metrics['ranking_confidence'] = np.mean(
        confidence_metrics['plddt']
    )

  return confidence_metrics


class RunModel:
  """Container for JAX model."""

  def __init__(
      self,
      config: ml_collections.ConfigDict,
      params: Optional[Mapping[str, Mapping[str, jax.Array]]] = None,
      subbatch_size: Optional[int] = None,
      use_coreml: bool = False,
      coreml_precision: str = 'fp16',
      coreml_compute_units: str = 'CPU_AND_GPU',
      coreml_subgraphs: Optional[Sequence[str]] = None,
      coreml_work_dir: Optional[str] = None,
      coreml_compact_main_msa: bool = False,
      coreml_experimental_ane_main_stack: bool = False,
      coreml_experimental_native_main: bool = False,
  ):
    self.config = copy.deepcopy(config)
    if coreml_experimental_native_main and not coreml_experimental_ane_main_stack:
      raise ValueError('Native Main requires experimental ANE Main stack')
    if coreml_experimental_ane_main_stack and not use_coreml:
      raise ValueError('Experimental ANE Main stack requires use_coreml')
    if coreml_experimental_ane_main_stack and self.config.model.global_config.multimer_mode:
      raise ValueError('Experimental ANE Main stack supports monomer architecture only')
    if subbatch_size is not None:
      self.config.model.global_config.subbatch_size = int(subbatch_size)
    self.params = params
    self.multimer_mode = self.config.model.global_config.multimer_mode
    self.use_coreml = bool(use_coreml)
    self._coreml_runtime = None
    if self.use_coreml and not self.multimer_mode:
      if _macos_coreml is not None:
        subgraphs = (
            tuple(coreml_subgraphs)
            if coreml_subgraphs is not None
            else _macos_coreml.CoreMLHybridRuntime.DEFAULT_SUBGRAPHS
        )
        self._coreml_runtime = _macos_coreml.CoreMLHybridRuntime(
            precision=coreml_precision,
            compute_units=coreml_compute_units,
            enabled_subgraphs=subgraphs,
            work_dir=coreml_work_dir,
            compact_main_msa=coreml_compact_main_msa,
            experimental_ane_main_stack=coreml_experimental_ane_main_stack,
            experimental_native_main=coreml_experimental_native_main,
        )
      else:
        logging.warning(
            'use_coreml=True requested, but macos_coreml is unavailable on '
            'this platform; falling back to JAX CPU.'
        )

    if self.multimer_mode:

      def _forward_fn(batch):
        model = modules_multimer.AlphaFold(self.config.model)
        return model(batch, is_training=False)

    else:

      def _forward_fn(batch):
        model = modules.AlphaFold(self.config.model)
        return model(
            batch,
            is_training=False,
            compute_loss=False,
            ensemble_representations=True,
        )

    transformed = hk.transform(_forward_fn)

    def _apply_jax_fn(params, rng, batch):
      return transformed.apply(params, rng, batch)

    def _apply_coreml_fn(params, rng, batch, preparation_generation):
      del preparation_generation
      return transformed.apply(params, rng, batch)

    self._apply_jax = jax.jit(_apply_jax_fn)
    self._apply_coreml = (
        jax.jit(_apply_coreml_fn, static_argnums=(3,))
        if self._coreml_runtime is not None else None
    )
    self.apply = self._apply_jax
    self.init = jax.jit(transformed.init)

  def close(self) -> None:
    """Releases Core ML models and parameter references to free memory."""
    if self._coreml_runtime is not None:
      self._coreml_runtime.close()
    self.params = None

  def init_params(self, feat: features.FeatureDict, random_seed: int = 0):
    """Initializes the model parameters.

    If none were provided when this class was instantiated then the parameters
    are randomly initialized.

    Args:
      feat: A dictionary of NumPy feature arrays as output by
        RunModel.process_features.
      random_seed: A random seed to use to initialize the parameters if none
        were set when this class was initialized.
    """
    if not self.params:
      # Init params randomly.
      rng = jax.random.PRNGKey(random_seed)
      self.params = hk.data_structures.to_mutable_dict(self.init(rng, feat))
      logging.warning('Initialized parameters randomly')

  def process_features(
      self,
      raw_features: features.FeatureDict,
      random_seed: int,
  ) -> features.FeatureDict:
    """Processes features to prepare for feeding them into the model.

    Args:
      raw_features: The output of the data pipeline as a dict of NumPy arrays.
      random_seed: The random seed to use when processing the features.

    Returns:
      A dict of NumPy feature arrays suitable for feeding into the model.
    """
    if self.multimer_mode:
      return raw_features
    else:
      return features.np_example_to_features(
          np_example=raw_features, config=self.config, random_seed=random_seed
      )

  def eval_shape(self, feat: features.FeatureDict) -> jax.ShapeDtypeStruct:
    self.init_params(feat)
    logging.info(
        'Running eval_shape with shape(feat) = %s',
        tree.map(lambda x: x.shape, feat),
    )
    shape = jax.eval_shape(self.apply, self.params, jax.random.PRNGKey(0), feat)
    logging.info('Output shape was %s', shape)
    return shape

  def predict(
      self,
      feat: features.FeatureDict,
      random_seed: int,
  ) -> Mapping[str, Any]:
    """Makes a prediction by inferencing the model on the provided features.

    Args:
      feat: A dictionary of NumPy feature arrays as output by
        RunModel.process_features.
      random_seed: The random seed to use when running the model. In the
        multimer model this controls the MSA sampling.

    Returns:
      A dictionary of model outputs.
    """
    self.init_params(feat)
    logging.info(
        'Running predict with shape(feat) = %s',
        tree.map(lambda x: x.shape, feat),
    )
    self.last_coreml_prepare_s = None
    if (
        self._coreml_runtime is not None
        and self._apply_coreml is not None
        and _macos_coreml is not None
    ):
      result = None
      # Callback failures belong to this prediction, including preparation.
      self._coreml_runtime.last_runtime_error = None
      try:
        evo_cfg = self.config.model.embeddings_and_evoformer
        seq_mask = feat.get('seq_mask')
        msa_feat = feat.get('msa_feat')
        extra_msa = feat.get('extra_msa')
        num_res = int(seq_mask.shape[-1]) if seq_mask is not None else 0
        num_seq = (
            int(msa_feat.shape[-3])
            if (msa_feat is not None and msa_feat.ndim >= 3)
            else 0
        )
        if evo_cfg.template.enabled and evo_cfg.template.embed_torsion_angles:
          template_aatype = feat.get('template_aatype')
          if template_aatype is not None and template_aatype.ndim >= 2:
            num_seq += int(template_aatype.shape[-2])
        num_extra_seq = (
            int(extra_msa.shape[-2])
            if (extra_msa is not None and extra_msa.ndim >= 2)
            else 0
        )
        if num_res > 0:
          preparation_start = time.perf_counter()
          expected_main_seq=num_seq
          if (getattr(self._coreml_runtime,'compact_main_msa',False) and
              not evo_cfg.template.enabled and 'msa_mask' in feat):
            masks=np.asarray(feat['msa_mask']).reshape((-1,num_seq,num_res))
            depths=[]
            for mask in masks:
              active=np.any(mask!=0,axis=-1)
              eligible=(active[0] and np.all(np.any(mask!=0,axis=0)) and np.all(np.isin(mask,(0,1))))
              depths.append(min(num_seq,int(active.sum())+1) if eligible else num_seq)
            expected_main_seq=max(depths)
          ec=evo_cfg.evoformer
          self._coreml_runtime.main_stack_heads=dict(
              row=int(ec.msa_row_attention_with_pair_bias.num_head),
              col=int(ec.msa_column_attention.num_head),
              tri_start=int(ec.triangle_attention_starting_node.num_head),
              tri_end=int(ec.triangle_attention_ending_node.num_head))
          self._coreml_runtime.main_stack_architecture_unsupported=(
              'outer_product_mean.first' if ec.outer_product_mean.first else None)
          from alphafold.model.msa_compaction import extra_msa_padding_possible
          use_extra_compaction = (
              not ec.outer_product_mean.first and
              extra_msa_padding_possible(feat.get('extra_msa_mask')))
          try:
            self._coreml_runtime.prepare(
                self.params,
                num_res=num_res,
                num_seq=num_seq,
                num_extra_seq=num_extra_seq,
                num_evoformer_blocks=int(evo_cfg.evoformer_num_block),
                templates_enabled=bool(evo_cfg.template.enabled),
                expected_main_seq=expected_main_seq,
                compact_extra_msa=use_extra_compaction,
            )
          finally:
            self.last_coreml_prepare_s = time.perf_counter() - preparation_start
        generation = self._coreml_runtime.preparation_generation
        # Dispatch availability is selected while tracing. Include preparation
        # generation in the static JIT key instead of destroying executables
        # (and their native callback lifetimes) via clear_cache during recovery.
        self._coreml_runtime.last_runtime_error = None
        with _macos_coreml.active_coreml_runtime(self._coreml_runtime):
          result = self._apply_coreml(
              self.params, jax.random.PRNGKey(random_seed), feat, generation
          )
          tree.map(lambda x: x.block_until_ready(), result)
        if self._coreml_runtime.last_runtime_error is not None:
          err = self._coreml_runtime.last_runtime_error
          self._coreml_runtime.last_runtime_error = None
          raise err
      except Exception as exc:  # pylint: disable=broad-except
        from alphafold.model.macos_coreml_numerics import CoreMLNumericalRangeError
        numerical_error=getattr(self._coreml_runtime,'last_runtime_error',None)
        if isinstance(exc,CoreMLNumericalRangeError) or isinstance(numerical_error,CoreMLNumericalRangeError):
          self._coreml_runtime.last_runtime_error=None
          try:
            jax.effects_barrier()
          except Exception:
            pass
          if isinstance(exc,CoreMLNumericalRangeError):
            raise
          raise numerical_error from exc
        from alphafold.model.macos_coreml_resources import CoreMLResourceError, resource_failure
        failure = resource_failure(exc,
            shape=(locals().get('num_seq'), locals().get('num_res'), locals().get('num_extra_seq')),
            stage='hybrid_prediction')
        if failure is not None:
          self._coreml_runtime.last_runtime_error = failure
        resource_error = getattr(self._coreml_runtime, 'last_runtime_error', None)
        if resource_error is not None and not isinstance(resource_error, CoreMLResourceError):
          resource_error = resource_failure(resource_error,
              shape=(locals().get('num_seq'),locals().get('num_res'),locals().get('num_extra_seq')),
              stage='hybrid_callback')
        if isinstance(exc, CoreMLResourceError) or isinstance(resource_error, CoreMLResourceError):
          self._coreml_runtime.last_runtime_error = None
          if result is not None:
            try:
              jax.effects_barrier()
            except Exception:  # pylint: disable=broad-except
              pass
          if isinstance(exc, CoreMLResourceError):
            raise
          raise resource_error from exc
        if result is not None:
          for leaf in tree.leaves(result):
            try:
              leaf.block_until_ready()
            except Exception:  # pylint: disable=broad-except
              pass
          result = None
        try:
          jax.effects_barrier()
        except Exception:  # pylint: disable=broad-except
          pass
        logging.warning(
            'Core ML hybrid execution failed (%r); falling back to JAX CPU.',
            exc,
        )
        self._coreml_runtime.fallback_counts['predict_runtime_fallback'] = (
            self._coreml_runtime.fallback_counts.get(
                'predict_runtime_fallback', 0
            )
            + 1
        )
        self._coreml_runtime.close()
        with _macos_coreml.active_coreml_runtime(None):
          result = self._apply_jax(
              self.params, jax.random.PRNGKey(random_seed), feat
          )
    else:
      result = self._apply_jax(
          self.params, jax.random.PRNGKey(random_seed), feat
      )

    # This block is to ensure benchmark timings are accurate. Some blocking is
    # already happening when computing get_confidence_metrics, and this ensures
    # all outputs are blocked on.
    tree.map(lambda x: x.block_until_ready(), result)
    result.update(
        get_confidence_metrics(result, multimer_mode=self.multimer_mode)
    )
    logging.info('Output shape was %s', tree.map(lambda x: x.shape, result))
    return result
