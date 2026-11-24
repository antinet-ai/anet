# Rockchip community example model artifacts

This directory archives chip-specific RKNN binaries used by the public
AnetVision examples and CI. These artifacts are optional community examples;
they are not AnetVision commercial model deliverables and are not the source of
proprietary, independently developed model bundles.

Each target directory contains an `artifact-manifest.json` that freezes the
source model, model specification, converted binary, size, SHA-256, intended
usage scope, and applicable license. Platform resource overlays remain
generated under `output/platform-artifacts/`; shared algorithm and model
configuration templates are not copied per chip.

The bundled Ultralytics YOLOv8 example artifacts are distributed under
AGPL-3.0. Their license text is stored in `LICENSES/AGPL-3.0.txt`. A package
that includes these examples must preserve `resource/model-bundle.json` and
`resource/licenses/model-assets/AGPL-3.0.txt`. Commercial or proprietary model
bundles must provide their own independently reviewed manifest and must not be
represented as this community example bundle.
