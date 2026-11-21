============
Installation
============

You may choose one of two methods to install AnetTrees on your system:

.. contents::
  :local:
  :depth: 1

Download binary releases from PyPI (Recommended)
================================================
This is probably the most convenient method. Simply type

.. code-block:: console

  pip install anet_trees

to install the AnetTrees package. The command will locate the binary release that is compatible with
your current platform. Check the installation by running

.. code-block:: python

  import anet_trees

in an interactive Python session. This method is available for only Windows, MacOS, and Linux.
For other operating systems, see the next section.

.. note:: Windows users need to install Visual C++ Redistributable

  AnetTrees requires DLLs from `Visual C++ Redistributable
  <https://learn.microsoft.com/en-us/cpp/windows/latest-supported-vc-redist?view=msvc-170#visual-studio-2015-2017-2019-and-2022>`_
  in order to function, so make sure to install it. Exception: If
  you have Visual Studio installed, you already have access to
  necessary libraries and thus don't need to install Visual C++
  Redistributable.

.. note:: Installing OpenMP runtime on MacOS

  AnetTrees requires the presence of OpenMP runtime. To install OpenMP runtime on a MacOS system,
  run the following command:

  .. code-block:: bash

    brew install libomp


Download binary releases from Conda
===================================
AnetTrees is also available on Conda.

.. code-block:: console

  conda install -c conda-forge anet_trees

to install the AnetTrees package. See https://anaconda.org/conda-forge/anet_trees to check the
available platforms.

.. _install-source:

Compile AnetTrees from the source
================================
Installation consists of two steps:

1. Build the shared libraries from C++ code (See the note below for the list.)
2. Install the Python package.

.. note:: List of libraries created

   ================== =====================
   Operating System   Main library
   ================== =====================
   Windows            ``anet_trees.dll``
   MacOS              ``libanet_trees.dylib``
   Linux / other UNIX ``libanet_trees.so``
   ================== =====================

To get started, clone AnetTrees repo from GitHub.

.. code-block:: bash

  git clone https://github.com/anet/anet_trees.git
  cd anet_trees

The next step is to build the shared libraries.

1-1. Compiling shared libraries on Linux and MacOS
--------------------------------------------------
Here, we use CMake to generate a Makefile:

.. code-block:: bash

  mkdir build
  cd build
  cmake ..

Once CMake finished running, simply invoke GNU Make to obtain the shared
libraries.

.. code-block:: bash

  make

The compiled libraries will be under the ``build/`` directory.

.. note:: Compiling AnetTrees with multithreading on MacOS

  AnetTrees requires the presence of OpenMP runtime. To install OpenMP runtime on a Mac OSX system,
  run the following command:

  .. code-block:: bash

    brew install libomp

1-2. Compiling shared libraries on Windows
------------------------------------------
We can use CMake to generate a Visual Studio project. The following snippet assumes that Visual
Studio 2022 is installed. Adjust the version depending on the copy that's installed on your system.

.. code-block:: dosbatch

  mkdir build
  cd build
  cmake .. -G"Visual Studio 17 2022" -A x64

.. note:: Visual Studio 2019 or newer is required

  AnetTrees uses the C++17 standard. Ensure that you have Visual Studio version 2019 or newer.

Once CMake finished running, open the generated solution file (``anet_trees.sln``) in Visual Studio.
From the top menu, select **Build > Build Solution**.

2. Installing Python package
----------------------------
The Python package is located at the ``python`` subdirectory. Run Pip to install the Python
package. The Python package will re-use the native library built in Step 1.

.. code-block:: bash

  cd python
  pip install .  # will re-use libanet_trees.so

.. note:: Build backend

  The Python package is built with `scikit-build-core
  <https://scikit-build-core.readthedocs.io/>`_. When a prebuilt library is
  present in the ``build/`` directory from Step 1, it is bundled directly into
  the wheel; otherwise scikit-build-core compiles the C++ from sources.

.. note:: Using a system-provided libanet_trees

  If ``libanet_trees`` is already installed under your Python environment's
  prefix (``sys.base_prefix/lib``), you can install the Python package without
  bundling another copy of the library:

  .. code-block:: bash

    cd python
    pip install . --config-settings=cmake.define.USE_SYSTEM_LIBANET_TREES=ON
