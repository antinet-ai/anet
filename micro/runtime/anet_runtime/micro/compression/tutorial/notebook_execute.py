"""Runs a markdown notebook: notebook_execute.py SOURCE OUTPUT WORKDIR.

Runs in the environment from notebook_tool.py. Executes SOURCE in WORKDIR
and writes the result, with outputs, to OUTPUT.
"""

import os
import sys

import jupytext
import nbclient

CELL_TIMEOUT_SECONDS = 1800


def main():
  source, output, workdir = sys.argv[1:4]

  # Render plots off-screen.
  os.environ.setdefault("MPLBACKEND", "Agg")

  notebook = jupytext.read(source, fmt="md")
  client = nbclient.NotebookClient(
    notebook,
    timeout=CELL_TIMEOUT_SECONDS,
    kernel_name="python3",
    resources={"metadata": {"path": workdir}},
  )
  client.execute()

  jupytext.write(notebook, output, fmt="ipynb")
  print(f"Executed notebook written to {output}")


if __name__ == "__main__":
  main()
