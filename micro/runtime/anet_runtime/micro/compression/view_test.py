import sys
from anet_runtime_micro.anet_framework.lite.micro.compression import view

# The test simply makes sure the viewer runs without returning an error.

model_path = sys.argv[1]
view.print_model(model_path)
