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

"""Functions for building the input features for the AlphaFold model."""

import os
from typing import Any, Mapping, MutableMapping, Optional, Sequence, Union

from absl import logging
from alphafold.common import residue_constants
from alphafold.data import msa_identifiers
from alphafold.data import parsers
from alphafold.data import templates
from alphafold.data.tools import hhblits
from alphafold.data.tools import hhsearch
from alphafold.data.tools import hmmsearch
from alphafold.data.tools import jackhmmer
import numpy as np

# Internal import (7716).

FeatureDict = MutableMapping[str, np.ndarray]
TemplateSearcher = Union[hhsearch.HHSearch, hmmsearch.Hmmsearch]


def make_sequence_features(
    sequence: str, description: str, num_res: int
) -> FeatureDict:
  """Constructs a feature dict of sequence features."""
  features = {}
  features['aatype'] = residue_constants.sequence_to_onehot(
      sequence=sequence,
      mapping=residue_constants.restype_order_with_x,
      map_unknown_to_x=True,
  )
  features['between_segment_residues'] = np.zeros((num_res,), dtype=np.int32)
  features['domain_name'] = np.array(
      [description.encode('utf-8')], dtype=np.object_
  )
  features['residue_index'] = np.array(range(num_res), dtype=np.int32)
  features['seq_length'] = np.array([num_res] * num_res, dtype=np.int32)
  features['sequence'] = np.array([sequence.encode('utf-8')], dtype=np.object_)
  return features


def make_msa_features(msas: Sequence[parsers.Msa]) -> FeatureDict:
  """Constructs a feature dict of MSA features."""
  if not msas:
    raise ValueError('At least one MSA must be provided.')

  int_msa = []
  deletion_matrix = []
  species_ids = []
  seen_sequences = set()
  for msa_index, msa in enumerate(msas):
    if not msa:
      raise ValueError(f'MSA {msa_index} must contain at least one sequence.')
    for sequence_index, sequence in enumerate(msa.sequences):
      if sequence in seen_sequences:
        continue
      seen_sequences.add(sequence)
      int_msa.append(
          [residue_constants.HHBLITS_AA_TO_ID[res] for res in sequence]
      )
      deletion_matrix.append(msa.deletion_matrix[sequence_index])
      identifiers = msa_identifiers.get_identifiers(
          msa.descriptions[sequence_index]
      )
      species_ids.append(identifiers.species_id.encode('utf-8'))

  num_res = len(msas[0].sequences[0])
  num_alignments = len(int_msa)
  features = {}
  features['deletion_matrix_int'] = np.array(deletion_matrix, dtype=np.int32)
  features['msa'] = np.array(int_msa, dtype=np.int32)
  features['num_alignments'] = np.array(
      [num_alignments] * num_res, dtype=np.int32
  )
  features['msa_species_identifiers'] = np.array(species_ids, dtype=np.object_)
  return features


def make_empty_template_features(num_res: int) -> FeatureDict:
  """Constructs valid empty template features for template-free inference."""
  return {
      'template_aatype': np.zeros(
          (0, num_res, len(residue_constants.restypes_with_x_and_gap)),
          dtype=np.float32,
      ),
      'template_all_atom_masks': np.zeros(
          (0, num_res, residue_constants.atom_type_num), dtype=np.float32
      ),
      'template_all_atom_positions': np.zeros(
          (0, num_res, residue_constants.atom_type_num, 3), dtype=np.float32
      ),
      'template_domain_names': np.zeros((0,), dtype=object),
      'template_sequence': np.zeros((0,), dtype=object),
      'template_sum_probs': np.zeros((0, 1), dtype=np.float32),
  }


def run_msa_tool(
    msa_runner,
    input_fasta_path: str,
    msa_out_path: str,
    msa_format: str,
    use_precomputed_msas: bool,
    max_sto_sequences: Optional[int] = None,
) -> Mapping[str, Any]:
  """Runs an MSA tool, checking if output already exists first."""
  if not use_precomputed_msas or not os.path.exists(msa_out_path):
    if msa_runner is None:
      raise FileNotFoundError(
          f'Precomputed MSA file not found at {msa_out_path} and no local '
          'MSA tool/database was configured.'
      )
    if msa_format == 'sto' and max_sto_sequences is not None:
      result = msa_runner.query(input_fasta_path, max_sto_sequences)[0]  # pytype: disable=wrong-arg-count
    else:
      result = msa_runner.query(input_fasta_path)[0]
    with open(msa_out_path, 'w') as f:
      f.write(result[msa_format])
  else:
    logging.warning('Reading MSA from file %s', msa_out_path)
    if msa_format == 'sto' and max_sto_sequences is not None:
      precomputed_msa = parsers.truncate_stockholm_msa(
          msa_out_path, max_sto_sequences
      )
      result = {'sto': precomputed_msa}
    else:
      with open(msa_out_path, 'r') as f:
        result = {msa_format: f.read()}
  return result


class DataPipeline:
  """Runs the alignment tools and assembles the input features."""

  def __init__(
      self,
      *,
      jackhmmer_binary_path: Optional[str] = None,
      hhblits_binary_path: Optional[str] = None,
      uniref90_database_path: Optional[str] = None,
      mgnify_database_path: Optional[str] = None,
      bfd_database_path: Optional[str] = None,
      uniref30_database_path: Optional[str] = None,
      small_bfd_database_path: Optional[str] = None,
      template_searcher: Optional[TemplateSearcher] = None,
      template_featurizer: Optional[templates.TemplateHitFeaturizer] = None,
      use_small_bfd: bool = False,
      mgnify_max_hits: int = 501,
      uniref_max_hits: int = 10000,
      use_precomputed_msas: bool = False,
      msa_tools_n_cpu: int = 8,
  ):
    """Initializes the data pipeline."""
    self._use_small_bfd = use_small_bfd
    self.jackhmmer_uniref90_runner = (
        jackhmmer.Jackhmmer(
            binary_path=jackhmmer_binary_path,
            database_path=uniref90_database_path,
            n_cpu=msa_tools_n_cpu,
        )
        if (jackhmmer_binary_path and uniref90_database_path)
        else None
    )
    self.jackhmmer_small_bfd_runner = None
    self.hhblits_bfd_uniref_runner = None
    if use_small_bfd:
      if jackhmmer_binary_path and small_bfd_database_path:
        self.jackhmmer_small_bfd_runner = jackhmmer.Jackhmmer(
            binary_path=jackhmmer_binary_path,
            database_path=small_bfd_database_path,
            n_cpu=msa_tools_n_cpu,
        )
    else:
      if hhblits_binary_path and bfd_database_path and uniref30_database_path:
        self.hhblits_bfd_uniref_runner = hhblits.HHBlits(
            binary_path=hhblits_binary_path,
            databases=[bfd_database_path, uniref30_database_path],
            n_cpu=msa_tools_n_cpu,
        )
    self.jackhmmer_mgnify_runner = (
        jackhmmer.Jackhmmer(
            binary_path=jackhmmer_binary_path,
            database_path=mgnify_database_path,
            n_cpu=msa_tools_n_cpu,
        )
        if (jackhmmer_binary_path and mgnify_database_path)
        else None
    )
    self.template_searcher = template_searcher
    self.template_featurizer = template_featurizer
    self.mgnify_max_hits = mgnify_max_hits
    self.uniref_max_hits = uniref_max_hits
    self.use_precomputed_msas = use_precomputed_msas

  def process(self, input_fasta_path: str, msa_output_dir: str) -> FeatureDict:
    """Runs alignment tools on the input sequence and creates features."""
    with open(input_fasta_path) as f:
      input_fasta_str = f.read()
    input_seqs, input_descs = parsers.parse_fasta(input_fasta_str)
    if len(input_seqs) != 1:
      raise ValueError(
          f'More than one input sequence found in {input_fasta_path}.'
      )
    input_sequence = input_seqs[0]
    input_description = input_descs[0]
    num_res = len(input_sequence)

    uniref90_out_path = os.path.join(msa_output_dir, 'uniref90_hits.sto')
    mgnify_out_path = os.path.join(msa_output_dir, 'mgnify_hits.sto')
    single_a3m_path = os.path.join(msa_output_dir, 'msa.a3m')

    msas_list = []
    jackhmmer_uniref90_result = None
    uniref90_msa = None
    mgnify_msa = None
    bfd_msa = None

    # Precomputed single-file A3M shortcut (e.g., ColabFold/MMseqs2 msa.a3m)
    # when standard 3-database outputs are not all present and no local DBs exist.
    if (
        self.use_precomputed_msas
        and os.path.exists(single_a3m_path)
        and not os.path.exists(uniref90_out_path)
        and self.jackhmmer_uniref90_runner is None
    ):
      logging.info('Reading single precomputed A3M MSA from %s', single_a3m_path)
      with open(single_a3m_path, 'r') as f:
        single_msa = parsers.parse_a3m(f.read())
      msas_list.append(single_msa)
    else:
      if os.path.exists(uniref90_out_path) or self.jackhmmer_uniref90_runner is not None:
        jackhmmer_uniref90_result = run_msa_tool(
            msa_runner=self.jackhmmer_uniref90_runner,
            input_fasta_path=input_fasta_path,
            msa_out_path=uniref90_out_path,
            msa_format='sto',
            use_precomputed_msas=self.use_precomputed_msas,
            max_sto_sequences=self.uniref_max_hits,
        )
        uniref90_msa = parsers.parse_stockholm(jackhmmer_uniref90_result['sto'])
        msas_list.append(uniref90_msa)

      if os.path.exists(mgnify_out_path) or self.jackhmmer_mgnify_runner is not None:
        jackhmmer_mgnify_result = run_msa_tool(
            msa_runner=self.jackhmmer_mgnify_runner,
            input_fasta_path=input_fasta_path,
            msa_out_path=mgnify_out_path,
            msa_format='sto',
            use_precomputed_msas=self.use_precomputed_msas,
            max_sto_sequences=self.mgnify_max_hits,
        )
        mgnify_msa = parsers.parse_stockholm(jackhmmer_mgnify_result['sto'])
        msas_list.append(mgnify_msa)

      if self._use_small_bfd:
        bfd_out_path = os.path.join(msa_output_dir, 'small_bfd_hits.sto')
        if os.path.exists(bfd_out_path) or self.jackhmmer_small_bfd_runner is not None:
          jackhmmer_small_bfd_result = run_msa_tool(
              msa_runner=self.jackhmmer_small_bfd_runner,
              input_fasta_path=input_fasta_path,
              msa_out_path=bfd_out_path,
              msa_format='sto',
              use_precomputed_msas=self.use_precomputed_msas,
          )
          bfd_msa = parsers.parse_stockholm(jackhmmer_small_bfd_result['sto'])
          msas_list.append(bfd_msa)
      else:
        bfd_out_path = os.path.join(msa_output_dir, 'bfd_uniref_hits.a3m')
        if os.path.exists(bfd_out_path) or self.hhblits_bfd_uniref_runner is not None:
          hhblits_bfd_uniref_result = run_msa_tool(
              msa_runner=self.hhblits_bfd_uniref_runner,
              input_fasta_path=input_fasta_path,
              msa_out_path=bfd_out_path,
              msa_format='a3m',
              use_precomputed_msas=self.use_precomputed_msas,
          )
          bfd_msa = parsers.parse_a3m(hhblits_bfd_uniref_result['a3m'])
          msas_list.append(bfd_msa)

    if not msas_list:
      raise FileNotFoundError(
          f'No precomputed MSA files found in {msa_output_dir} (checked '
          'msa.a3m, uniref90_hits.sto, mgnify_hits.sto, small_bfd_hits.sto, '
          'bfd_uniref_hits.a3m) and no local MSA databases configured.'
      )

    # Template search & featurization (optional when template_searcher/featurizer is None).
    if self.template_searcher is not None and self.template_featurizer is not None:
      pdb_hits_out_path = os.path.join(
          msa_output_dir, f'pdb_hits.{self.template_searcher.output_format}'
      )
      if self.use_precomputed_msas and os.path.exists(pdb_hits_out_path):
        logging.warning('Reading precomputed template hits from %s', pdb_hits_out_path)
        with open(pdb_hits_out_path, 'r') as f:
          pdb_templates_result = f.read()
      else:
        if jackhmmer_uniref90_result is None:
          raise ValueError(
              'Template search requires uniref90_hits.sto when '
              'pdb_hits is not precomputed.'
          )
        msa_for_templates = jackhmmer_uniref90_result['sto']
        msa_for_templates = parsers.deduplicate_stockholm_msa(msa_for_templates)
        msa_for_templates = parsers.remove_empty_columns_from_stockholm_msa(
            msa_for_templates
        )
        if self.template_searcher.input_format == 'sto':
          pdb_templates_result = self.template_searcher.query(msa_for_templates)
        elif self.template_searcher.input_format == 'a3m':
          uniref90_msa_as_a3m = parsers.convert_stockholm_to_a3m(msa_for_templates)
          pdb_templates_result = self.template_searcher.query(uniref90_msa_as_a3m)
        else:
          raise ValueError(
              'Unrecognized template input format: '
              f'{self.template_searcher.input_format}'
          )
        with open(pdb_hits_out_path, 'w') as f:
          f.write(pdb_templates_result)

      pdb_template_hits = self.template_searcher.get_template_hits(
          output_string=pdb_templates_result, input_sequence=input_sequence
      )
      templates_features = self.template_featurizer.get_templates(
          query_sequence=input_sequence, hits=pdb_template_hits
      ).features
    else:
      logging.info('Template search disabled or unconfigured; using empty template features.')
      templates_features = make_empty_template_features(num_res)

    sequence_features = make_sequence_features(
        sequence=input_sequence, description=input_description, num_res=num_res
    )

    msa_features = make_msa_features(tuple(msas_list))

    if uniref90_msa is not None:
      logging.info('Uniref90 MSA size: %d sequences.', len(uniref90_msa))
    if bfd_msa is not None:
      logging.info('BFD MSA size: %d sequences.', len(bfd_msa))
    if mgnify_msa is not None:
      logging.info('MGnify MSA size: %d sequences.', len(mgnify_msa))
    logging.info(
        'Final (deduplicated) MSA size: %d sequences.',
        msa_features['num_alignments'][0],
    )
    logging.info(
        'Total number of templates (NB: this can include bad '
        'templates and is later filtered to top 4): %d.',
        templates_features['template_domain_names'].shape[0],
    )

    return {**sequence_features, **msa_features, **templates_features}
