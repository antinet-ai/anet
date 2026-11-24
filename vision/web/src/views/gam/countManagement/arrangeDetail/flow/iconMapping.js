/**
 * Node icon map, shared by CustomFormNode and NodeDetailPanel
 *
 * key: the semantic icon id for FlowNodeIcon; nodes and the parameter panel both use neutral colours.
 */
export const ICON_KEY_MAP = {
  // === Video Decode ===
  'BA_00001': { key: 'video' },
  // === Tracking / association ===
  'AA_00003': { key: 'tracking' },
  'BA_00009': { key: 'tracking' },     // Mixed target association
  // === Classification ===
  'AA_00002': { key: 'grid' },       // Object Classification
  'AA_00009': { key: 'grid' },       // Sequence classification
  'AA_00011': { key: 'target' },     // License plate text recognition
  'AA_10002': { key: 'grid' },       // Associated target classification
  'AA_20002': { key: 'grid' },       // Specified region classification
  'AA_30002': { key: 'grid' },       // Target attributes
  'AA_40002': { key: 'grid' },       // Camera movement classification
  'PA_00002': { key: 'grid' },       // Object classification (image)
  // === Category Filter ===
  'BA_00002': { key: 'filter' },
  // === Sensitivity / timing ===
  'BA_00003': { key: 'timer' },      // Sensitivity (Timer)
  'BA_10003': { key: 'timer' },      // Sensitivity (Counter)
  'BA_20003': { key: 'timer' },      // Target behaviour filter
  // === Event report / output ===
  'BA_00004': { key: 'send' },        // Event Report
  'BA_00006': { key: 'send' },        // Target capture policy
  'BA_10004': { key: 'send' },        // Behaviour face feature report
  // === Evaluation ===
  'BA_00005': { key: 'judge' },      // Region Alarm
  'BA_00007': { key: 'judge' },      // Same-class target distance
  'BA_00008': { key: 'judge' },      // Filter state
  'BA_90001': { key: 'judge' },      // Target Eval
  'BA_90002': { key: 'judge' },      // Branch
  'PB_90001': { key: 'judge' },      // Target Eval (image)
}

/**
 * Get the icon info for an actionId
 * @param {string} actionId
 * @returns {{ key: string }}
 */
export const getIconInfo = (actionId) => {
  if (!actionId) return { key: 'default' }
  if (ICON_KEY_MAP[actionId]) return ICON_KEY_MAP[actionId]
  // regex fallback
  if (/^(AA|PA)_/.test(actionId)) return { key: 'target' }
  if (/^(DA|PDA)_/.test(actionId)) return { key: 'ai' }
  if (/^PB_/.test(actionId)) return { key: 'judge' }
  return { key: 'default' }
}
