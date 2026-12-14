Tensor Fox
==========

.. container:: tfx-hero

   .. image:: images/cpd.svg
      :alt: A three-dimensional tensor represented as a sum of rank-one outer products.
      :class: tfx-hero-figure

   **Multilinear algebra and low-rank tensor approximation in Python.**

   Tensor Fox is a scientific computing library centered on the canonical
   polyadic decomposition (CPD), also known as CANDECOMP/PARAFAC. It combines
   tensor compression, nonlinear least squares and specialized numerical
   kernels to work with dense, sparse and disk-backed sparse tensors.

   .. code-block:: bash

      pip install TensorFox

   :doc:`tutorials/index` · :doc:`quickstart` · :doc:`installation` · :doc:`API reference <api/modules>` · `GitHub <https://github.com/felipebottega/Tensor-Fox>`_

What can you do with Tensor Fox?
--------------------------------

.. container:: tfx-feature-grid

   .. container:: tfx-feature

      **Compute low-rank decompositions**

      Use damped Gauss-Newton, alternating least squares or the CPD-TTD
      approach. Start with the :doc:`quickstart`.

   .. container:: tfx-feature

      **Work beyond dense storage**

      Use sparse coordinates, memory-mapped arrays and disk-backed MLSVD.
      See :doc:`sparse` and :doc:`out_of_core`.

   .. container:: tfx-feature

      **Understand approximation quality**

      Explore rank, compression, stopping criteria, condition numbers and
      error bounds in :doc:`diagnostics`.

   .. container:: tfx-feature

      **Build applications**

      Learn tensor algebra, image approximation and classification through
      :doc:`examples` and :doc:`learning`.

Documentation
-------------

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   quickstart

.. toctree::
   :maxdepth: 1
   :titlesonly:
   :caption: Tutorials

   1. First things first <tutorials/1-first_steps>
   2. Basic options <tutorials/2-basic_options>
   3. Intermediate options <tutorials/3-intermediate_options>
   4. Advanced options <tutorials/4-advanced_options>
   5. Outputs <tutorials/5-outputs>
   6. Statistics and rank estimation <tutorials/6-statistics_and_rank_estimation>
   7. First problem <tutorials/7-first_problem>
   8. Controlling the MLSVD truncation <tutorials/8-controlling_the_mlsvd_truncation>
   9. Convenience Tools <tutorials/9-convenience_tools>
   10. Condition number for tensors <tutorials/10-condition_number>
   11. Sparse tensors <tutorials/11-sparse_tensors>
   12. Sparse tensors on disk <tutorials/12-sparse_tensors_on_disk>

.. toctree::
   :maxdepth: 2
   :caption: User guide

   mathematics
   algorithms
   options
   compression
   sparse
   out_of_core
   diagnostics
   learning

.. toctree::
   :maxdepth: 2
   :caption: Examples & performance

   examples
   benchmarks
   troubleshooting

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api_guide
   API reference <api/modules>
   references

About the project
-----------------

Tensor Fox is developed by Felipe Bottega Diniz and originated in his 2019
PhD research at the Federal University of Rio de Janeiro (UFRJ). The library
is distributed under the GNU General Public License v3.0.

`Source code <https://github.com/felipebottega/Tensor-Fox>`_ ·
`PyPI <https://pypi.org/project/TensorFox/>`_ ·
`Report an issue <https://github.com/felipebottega/Tensor-Fox/issues>`_
