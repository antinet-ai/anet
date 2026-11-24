// Presentation metadata only: model identifiers, stored names, and labels stay intact.
// Match both the preset source and its original name so imported/customized models
// never inherit a built-in description merely because they reuse an identifier.
const entries = [
  ['1000001', 'FaceRGBDetection', 'Locates face regions in images.'],
  ['1000005', 'FaceRGBRecognition', 'Extracts face features for subsequent comparison.'],
  ['1000010', 'FaceMask', 'Classifies mask-wearing state in face images.'],
  ['1000012', 'FaceQuality', 'Classifies face orientation, completeness, and image blur.'],
  ['1000016', 'FaceLandmark', 'Locates landmarks in face images.'],
  ['1001001', 'HsDetection', 'Locates human head-and-shoulder regions in images.'],
  ['1001003', 'PedestrianDetection', 'Locates people in images.'],
  ['1001005', 'PedestrianAttribute', 'Classifies clothing, carried items, headwear, and other visible attributes.'],
  ['1001007', 'PedestrianRecognition', 'Extracts appearance features of people for subsequent comparison.'],
  ['1001008', 'PedestrianQuality', 'Classifies image quality for people; category meanings depend on model configuration.'],
  ['1001010', 'PedSleep', 'Classifies prone and lying postures in images of people.'],
  ['2000001', 'Vehicle', 'Locates people, motor vehicles, and non-motor vehicles in images.'],
  ['2000011', 'VehicleAttribute', 'Classifies vehicle type, color, and orientation.'],
  ['2000020', 'ElectricElevatorClassify', 'Classifies bicycle and electric-vehicle images, including an uncertain category.'],
  ['2001002', 'HsHelemet', 'Classifies safety helmets, helmets, ordinary hats, and no-headwear states from head-and-shoulder images.'],
  ['2001003', 'FireDetection', 'Locates fire and smoke regions in images.'],
  ['2001008', 'RubbishDumpDetection', 'Locates rubbish piles in images.'],
  ['2001036', 'PedHelemet', 'Classifies helmets, safety helmets, ordinary hats, and no-headwear states from images of people.'],
  ['2002008', 'PedFalldown', 'Classifies possible fallen postures in images of people.'],
  ['2002011', 'PhoneSmoking', 'Classifies smoking, phone-call, and phone-use states in images of people.'],
  ['2180145', 'Yolov8Detect', 'Locates objects in images; supported categories depend on the model labels.'],
  ['2248766', 'Yolov12', 'Locates objects in images; supported categories depend on the model labels.'],
  ['3000003', 'MouseDetection', 'Locates rodent regions in images.'],
  ['3612265', 'AnetVision-VL-Judge-0.8B', 'A vision-language model; its specific purpose depends on model configuration.'],
  ['6047042', 'YOLOV8n', 'A built-in example model for detecting people.'],
  ['7486163', 'helmet', 'Classifies safety-helmet wearing state.'],
  ['7792861', 'Yolo26', 'Locates objects in images; supported categories depend on the model labels.'],
  ['9183416', 'GrounddingDIno', 'Locates objects in images using text prompts.'],
  ['9233591', 'SAM2', 'Segments target regions in images using prompts.'],
  ['9909281', 'VehicleClasses', 'Locates people, bicycles, and electric bicycles in images.']
]

export const PRESET_MODEL_DISPLAY_CATALOG = Object.freeze(Object.fromEntries(
  entries.map(([code, originalName, description]) => [
    code,
    Object.freeze({ originalName, description })
  ])
))

/**
 * Resolve display text without changing the model DTO or its persisted name.
 * Both repository DTOs (modelCode/modelName) and selector DTOs
 * (atomicCode/atomicName) are accepted. Source must be explicitly preset.
 */
export const resolvePresetModelDisplay = (model) => {
  const name = model?.modelName ?? model?.atomicName
  const rawName = typeof name === 'string' ? name : ''
  const rawCode = model?.modelCode ?? model?.atomicCode
  const code = rawCode == null ? '' : String(rawCode).trim()
  const entry = Object.prototype.hasOwnProperty.call(PRESET_MODEL_DISPLAY_CATALOG, code)
    ? PRESET_MODEL_DISPLAY_CATALOG[code]
    : undefined
  const isPreset = model?.isExportable === false && entry?.originalName === rawName.trim()

  if (!isPreset) {
    return { title: rawName, description: '', searchText: [rawName, code].filter(Boolean).join(' ') }
  }

  return {
    title: rawName,
    description: entry.description,
    searchText: [rawName, code, entry.description].join(' ')
  }
}
