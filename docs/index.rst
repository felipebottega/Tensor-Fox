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

   :doc:`quickstart` · :doc:`installation` · :doc:`API reference <api/modules>` · `GitHub <https://github.com/felipebottega/Tensor-Fox>`_

What can you do with Tensor Fox?
--------------------------------

.. container:: tfx-feature-grid

   .. container:: tfx-feature

      **Compute low-rank decompositions**

      Use damped Gauss–Newton, alternating least squares or a Tensor Train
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

.. note::

   CPD is a nonconvex numerical problem. A small reconstruction error is not
   by itself proof of the tensor's rank or of unique factor recovery.
   The compressed core and factor matrices must fit in RAM, even when the
   sparse input is stored on disk.

Documentation
-------------

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   installation
   quickstart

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
