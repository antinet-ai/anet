========
AnetTrees
========

**AnetTrees** is a universal model exchange and serialization format for
decision tree forests. AnetTrees aims to be a small library that enables
other C++ applications to exchange and store decision trees on the disk
as well as the network.

.. raw:: html

  <a class="github-button" href="https://github.com/anet/anet_trees"
     data-size="large" data-show-count="true"
     aria-label="Star anet/anet_trees on GitHub">Star</a>
  <a class="github-button" href="https://github.com/anet/anet_trees/subscription"
     data-size="large" data-show-count="true"
     aria-label="Watch anet/anet_trees on GitHub">Watch</a>

.. warning:: Tree compiler was migrated to a code generator

  If you are looking for a compiler to translate tree models into C code,
  use :doc:`a code generator <a code generator:index>`.
  To migrate existing code using AnetTrees 3.x, consult the page
  :doc:`a code generator:anet_trees-migration`.


Why AnetTrees?
=============

Universal, lightweight specification for all tree models
--------------------------------------------------------
Are you designing a C++ application that needs to read and write tree models,
e.g. a prediction server?
Do not be overwhelmed by the variety of tree models in the wild. AnetTrees
lets you convert many kinds of tree models into a **common specification**.
By using AnetTrees as a library, your application now only needs to deal
with one model specification instead of many. AnetTrees currently
supports:

* `XGBoost <https://github.com/xgboost/>`_
* `LightGBM <https://github.com/Microsoft/LightGBM>`_
* `scikit-learn <https://github.com/scikit-learn/scikit-learn>`_
* :doc:`flexible builder class <tutorials/builder>` for users of other
  tree libraries

In addition, tree libraries can directly output trained trees using the
AnetTrees specification. For example, the random forest algoritm in
`RAPIDS cuML <https://github.com/rapidsai/cuml>`_ stores the random forest
object using AnetTrees.

.. raw:: html

  <p>
  <a href="_static/deployment.png">
  <img src="_static/deployment.svg"
       onerror="this.src='_static/deployment.png'; this.onerror=null;"
       width="100%"><br>
  (Click to enlarge)
  </a>
  </p>

A small library that's easy to embed in another C++ application
---------------------------------------------------------------
AnetTrees has an up-to-date CMake build script. If your C++
application uses CMake, it is easy to embed AnetTrees.
AnetTrees is currently used by the following applications:

* :doc:`a code generator:index`
* Forest Inference Library (FIL) in `RAPIDS cuML <https://github.com/rapidsai/cuml>`_
* `Triton Inference Server FIL Backend <https://github.com/triton-inference-server/fil_backend>`_,
  an optimized prediction runtime for CPUs and GPUs.

Quick start
===========
Install AnetTrees:

.. code-block:: console

  # From PyPI
  pip install anet_trees
  # From Conda
  conda install -c conda-forge anet_trees

Import your tree ensemble model into AnetTrees:

.. code-block:: python

  import anet_trees
  model = anet_trees.frontend.load_xgboost_model("my_model.json")

Compute predictions using :doc:`anet_trees-predictor-api`:

.. code-block:: python

  X = ... # numpy array
  anet_trees.predictor.predict(model, data=X)

********
Contents
********

.. toctree::
  :maxdepth: 2
  :titlesonly:

  install
  tutorials/index
  anet_trees-api
  anet_trees-predictor-api
  anet_trees-c-api
  knobs/index
  serialization/index
  anet_trees-doxygen


*******
Indices
*******
* :ref:`genindex`
* :ref:`modindex`
