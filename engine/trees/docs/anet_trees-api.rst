============
AnetTrees API
============

API of AnetTrees Python package.

.. contents::
  :local:

Model loaders
-------------

.. automodule:: anet_trees.frontend
   :members:
   :member-order: bysource

Scikit-learn importer
---------------------

.. automodule:: anet_trees.sklearn
   :members:
   :member-order: bysource

Model builder
-------------

.. automodule:: anet_trees.model_builder
    :members:
    :member-order: bysource

Model class
-----------

.. autoclass:: anet_trees.Model
   :members:
   :member-order: bysource
   :exclude-members: load, from_xgboost, from_xgboost_json, from_lightgbm


.. _field_accessors:

Field accessors (Advanced)
--------------------------
Using field accessors, users can query and modify the value of fields in a :py:class:`~anet_trees.Model` object.
See :doc:`/tutorials/edit` for more details.

.. note:: Modifying a field is an unsafe operation

  AnetTrees does not prevent users from assigning an invalid value to a field. Setting an invalid value may
  cause undefined behavior. Always consult :doc:`the model spec </serialization/v4>` to carefully examine
  model invariants and constraints on fields. For example, most tree fields must have an array of length ``num_nodes``.

.. autoclass:: anet_trees.model.HeaderAccessor
   :members:

.. autoclass:: anet_trees.model.TreeAccessor
   :members:
