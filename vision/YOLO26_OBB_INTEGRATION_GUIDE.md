# YOLO26 OBB Integration Guide

`yolo26_obb_det` adds oriented bounding box detection through a dedicated model adapter layer. The adapter interprets the model's column order and angle units; the framework works with the horizontal bounding box plus optional corner coordinates, and no longer makes the horizontal box double as the width and height of the rotated rectangle.

This document describes the interface contract, the integration points and how to verify them. The presence of a template or a successful build does not mean a given device, set of weights or converted artifact has passed acceptance; actual run results belong in the verification report of the corresponding task.

## Model Input and Output Contract

The adapter currently accepts one float32 output tensor of shape `[batch, N, 7]`. Each row contains, in order:

```text
cx, cy, width, height, confidence, class_id, angle
```

- The first four columns are the centre and side lengths of the rotated rectangle. They are neither a horizontal bounding box nor `x1,y1,x2,y2`.
- `coordinate_units` defaults to `pixels`, with coordinates relative to the network input image. For a model explicitly exported with normalized coordinates, set it to `normalized`; the adapter does not guess units from the magnitude of the values.
- `angle_units` supports only `radians`. Angles use the image coordinate system, with x pointing right and y pointing down; a zero angle is still a valid OBB.
- `input_size` is ordered `[height, width]` and must match the actual input tensor. For non-square inputs the two values must not be swapped.
- The current Sophon OBB integration requires an input width that is a multiple of 64 (such as 640 or 1024); a width such as 672 fails at initialization. The existing Sophon resize rounds the visible width up to the alignment, while normalize uses the model's original width, so this configuration is rejected until the low-level code separates stride alignment from the visible size. This limit does not apply to CPU input widths.
- The model must already perform end-to-end candidate filtering. A different raw detection head, column order or angle convention needs its own model adapter.
- The tensor shape check at import cannot prove the column semantics are correct; they still have to be checked against upstream inference results on a known input.

The model templates for the three platforms are at `data/resource/visionboxresource_{x86,bm1688,cv186x}/model_template/yolo26_obb_det.json`. The default parameters are:

```json
{
  "input_size": [1024, 1024],
  "gravity": 1,
  "coordinate_units": "pixels",
  "angle_units": "radians",
  "confidence_threshold": 0.25,
  "top_k": 300
}
```

`gravity` follows each backend's existing preprocessing: `0` stretches, `1` letterboxes centred with the aspect ratio kept; `2` pads at the top left on CPU/RKNN and centre-crops the source image on Sophon. The integer size of centred padding also differs: CPU truncates and Sophon rounds. `MakeObbResizeTransform` reverses the scaling, integer sizing, padding or crop offset of the actual backend before computing the horizontal bounding box. Do not clip the centre, width and height first, since that breaks the rotated geometry; after reversing a non-uniform stretch, keep the full quadrilateral.

## Framework Result Contract

```text
Model [cx,cy,w,h,score,class,angle]
    → YoloObbDecodeNode: validate and convert to corners in network input coordinates
    → Yolo26ObbPipeline: map back to the source image using the preprocessing transform
    → Common detection result: horizontal bounding box + optional corners
    → Tracking, business logic, drawing and result serialization
```

The decode node and the OBB pipeline share a dedicated internal representation: the eight coordinates of the four vertices, plus confidence and class. The ordinary detection parser does not infer OBB from "a seventh column exists", and the model's raw output does not need to change with this internal representation.

The `box` in the common result keeps its original meaning as a horizontal box, used by the existing tracking, cropping and region checks. The rotated geometry is stored separately; it must not be rebuilt from "horizontal bounding box + angle", and a non-zero angle must not be used to decide whether rotated geometry is present. Region logic still uses the horizontal box; this integration does not change region checks to rotated polygon intersection.

The optional API field is `orientedCorners`: four `{x, y}` floating-point coordinates connected in order, always in source image pixels. The `box` of image analysis targets and alarm targets is also in source image pixels; the `box` in overview and behaviour records keeps its original normalized coordinates, and the pixel box there is `visionBox`. Ordinary detection results do not output corners. For example, an image analysis target:

```json
{
  "box": {"x": 40, "y": 10, "width": 51, "height": 51},
  "orientedCorners": [
    {"x": 50.25, "y": 10.5},
    {"x": 90.25, "y": 50.5},
    {"x": 80.25, "y": 60.5},
    {"x": 40.25, "y": 20.5}
  ]
}
```

Alarm recording metadata keeps the original `xRatio/yRatio/wRatio/hRatio` in `rects`; each target may add `orientedCorners` in source image pixels, and each frame record adds `sourceWidth/sourceHeight`. Playback scales the corners to the video's actual display size and clips them to the video display area; older recordings and records without a valid source image size keep showing the original AABB.

The corners keep the measured geometry; visible segments at the image boundary are clipped at drawing time. Do not clamp vertices one by one and then treat the resulting polygon as the model's measurement.

### Tracking

The existing tracker still runs Kalman prediction and association on the horizontal box; it does not introduce rotated IoU or an angular motion model. Each input detection carries its source index within the frame, and after confidence grouping and matching, the adapter layer uses that index to fetch the matched detection's `targetId` and rotated corners. Do not look up the original detection by comparing floating-point horizontal box coordinates for equality.

A track with no matched detection in the current frame outputs only its predicted horizontal box and does not carry the previous frame's corners forward as a measurement for this frame. Once the target is matched again, its corners come from the current frame's detection. If the business logic needs rotated track prediction, extend the tracking model separately.

### Drawing and Front End

The backend builds OSD line segments from the same corners. The thumbnail and the full-size image on the image analysis page share `web/src/utils/targetGeometry.js`: when four valid vertices exist they are connected in order; otherwise the horizontal box is drawn as before. Both canvases have the same internal size as the source image and are scaled together with the image through CSS; the front end no longer reads the angle or recomputes the rotated rectangle.

## Integration Files

| Area | Entry point |
| --- | --- |
| Model decoding | `src/nn/node/yolo_obb_decode_node.h/.cc` |
| Pipeline and registration | `src/nn/pipeline/detection_pipeline.h/.cc` |
| Common result and detection adapter | `src/nn/utils/net_utils.h`, `src/infer/AiCommon.h`, `src/infer/AiDetectorUnify.cc` |
| Tracking source association | `src/infer/AiTrackerUnify.cc`, `src/nn/utils/tracker/` |
| Geometry drawing and API results | `src/util/GeometricPos.h/.cc`, the result DTOs and the alert output path |
| Front-end types and parameters | `web/src/views/gam/countManagement/atomicModel/index.vue`, `modelConfig/ParamsConfig.vue` |
| Front-end image drawing | `web/src/views/gam/imageAnalysis/index.vue`, `web/src/utils/targetGeometry.js` |
| Model and algorithm templates | `model_template/` and `algorithm_template/` in the resource directory of each of the three platforms |

Each platform keeps exactly one algorithm template with ID `38874`, named `38874_yolo26_obb_20260914170000.json`. Language dictionaries go in `i18n/` and must not be mixed into the algorithm template directory. The template is used for image detection orchestration; after importing a model for the matching platform, the model still has to be selected and its classes checked, since `object` in the template is a placeholder class.

This integration keeps the existing import and initialization flow of the model management page and adds no platform type checks, GPU dictionary requests or bulk update operations.

## Verification and Platform Boundaries

Development verification covers at least the following, with actual results recorded separately:

1. Known rotated boxes at 0 degrees, 90 degrees and a general angle; elongated boxes, boxes at the boundary, and invalid input such as non-finite values and illegal classes.
2. Square and non-square inputs; mapping back from centred and top-left padding, stretching and ROI coordinates; normalized models specify their coordinate units explicitly.
3. Ordinary detection results keep the horizontal box path; the OBB API outputs corners, and ordinary detection does not output that field.
4. Source association after tracking in video detection, including different detections with identical horizontal boxes, predictions for missed detections, and re-matching.
5. Backend annotated images match front-end corner drawing; the model management page initializes, lists models and shows the import entry.
6. The resource JSON of all three platforms parses, ID `38874` is unique on each platform, and the new file names can be checked out on Windows.

Native check entry points:

```bash
bash scripts/build_cpu_test.sh
./build_cpu/anet-vision-tests
scripts/format_check.sh
cd web
npm ci
npm test
npm run build
# npm test includes the target geometry checks; the build's prebuild step checks i18n
```

Documentation checks run `npm run docs:verify` from the repository root.

x86 loads `model.onnx` directly with the ONNX Runtime CPU backend. Sophon models need the `.bmodel` for the matching chip, wrapped into `model.nn` through the existing packaging flow; BM1688 and CV186X artifacts are not interchangeable. This document makes no claim that model conversion or device acceptance has succeeded. The RKNN end-to-end OBB output contract has not passed device verification with this adapter, and support must not be claimed just because the detection type appears in the front end.

Model conversion, remote execution and device verification follow the task admission and authorization process in `AGENTS.md`. Device acceptance needs the program, model and resource identities of this change pinned, and the image, video tracking and drawing results checked separately; local unit tests cannot stand in for those results.
