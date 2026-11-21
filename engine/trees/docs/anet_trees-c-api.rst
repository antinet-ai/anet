==============
AnetTrees C API
==============

AnetTrees exposes a set of C functions to enable interfacing with a variety of
languages. This page will be most useful for:

* those writing a new
  `language binding <https://en.wikipedia.org/wiki/Language_binding>`_ (glue
  code).
* those wanting to incorporate functions of AnetTrees into their own native
  libraries.

**We recommend the Python API for everyday uses.**

.. note:: Use of C and C++ in AnetTrees

  Core logic of AnetTrees are written in C++ to take advantage of higher
  abstractions. We provide C only interface here, as many more programming
  languages bind with C than with C++. See
  `this page <https://softwareengineering.stackexchange.com/q/281882>`_ for
  more details.

.. contents:: Contents
  :local:

Model loader interface
----------------------
Use the following functions to load decision tree ensemble models from a file.
AnetTrees supports multiple model file formats.

.. doxygengroup:: model_loader
   :project: anet_trees
   :content-only:

Model loader interface for scikit-learn models
----------------------------------------------
Use the following functions to load decision tree ensemble models from a scikit-learn
model object.

.. doxygengroup:: sklearn
   :project: anet_trees
   :content-only:

Model builder interface
-----------------------
Use the following functions to incrementally build decisio n tree ensemble
models.

.. doxygengroup:: model_builder
   :project: anet_trees
   :content-only:

Model manager interface
-----------------------

.. doxygengroup:: model_manager
   :project: anet_trees
   :content-only:

Serializer
----------

.. doxygengroup:: serializer
   :project: anet_trees
   :content-only:

Getters and setters for the model object
----------------------------------------

.. doxygengroup:: accessor
   :project: anet_trees
   :content-only:

reference predictor
-------------------------------------

.. doxygengroup:: predictor
   :project: anet_trees
   :content-only:

Handle types
------------
AnetTrees uses C++ classes to define its internal data structures. In order to
pass C++ objects to C functions, *opaque handles* are used. Opaque handles
are ``void*`` pointers that store raw memory addresses.

.. doxygengroup:: opaque_handles
   :project: anet_trees
   :content-only:
