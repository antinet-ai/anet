<template>
  <div class="main-container">
    <div class="left-config">
      <div class="btn-tools">
        <el-button @click="reloadImage" type="primary" size="small" class="ui-secondary-button">{{ t('action.reloadImage') }}</el-button>
        <el-button v-if="retroDirectParamIndex !== -1" :disabled="isDrawingLine" @click="changeRetroDirection"
          type="primary" size="small" class="ui-secondary-button">{{ t('action.adjustArrowDirection') }}</el-button>
      </div>
      <detection-canvas id="onboarding-detection-canvas" ref="canvasRef" :width="width" :height="height" :imageSrc="imgSrc" :allPoints="allPoints"
        :activeIndex="activeIndex" :shieldActiveIndex="shieldActiveIndex" :regionType="regionType"
        :isDrawingLine="isDrawingLine" :associatedAreaConfig="associatedAreaConfig"
        :retroDirectType="retroDirectType"></detection-canvas>
    </div>
    <div class="right-config">
      <!-- Detection lines -->
      <div v-if="regionType == 'cordon' || regionType == 'oneWayCordon'" class="area-content">
        <div class="area-top">
          <div>{{ t('glossary.detectionLineList') }}</div>
        </div>
        <div class="area-tools">
          <el-button @click="drawLine" :type="isDrawingLine ? 'success' : 'primary'" size="small">{{ isDrawingLine ?
            t('action.finishDrawing') : t('action.draw') }}</el-button>
          <el-button v-if="regionType === 'cordon'" :disabled="!isDrawingLine && activeIndex === null"
            @click="bidirectionalClick" type="primary" size="small" class="ui-secondary-button">{{ t('action.toggleDirectionMode') }}</el-button>
          <el-button @click="changeDirection" :disabled="!isDrawingLine && activeIndex === null" type="primary"
            size="small" class="ui-secondary-button">{{ t('action.switchDirection') }}</el-button>
          <el-button @click="deleteDrawingLine" :disabled="!isDrawingLine" type="primary" size="small" class="ui-action ui-action-delete">{{ t('action.delete') }}</el-button>
        </div>
        <el-table :data="props.config?.taskAreaRows || []" style="width: 100%" :key="`detection-table-${tableKey}`"
          @row-click="chooseRow($event, 'detection')" :row-class-name="setRowIndex" :row-style="hightlight">
          <el-table-column :label="t('field.name')" show-overflow-tooltip>
            <template #default="scope">
              <span :style="{ color: colors[scope.row.index] }">{{ scope.row.name }}</span>
            </template>
          </el-table-column>
          <el-table-column :label="t('field.actions')" min-width="90">
            <template #default="scope">
              <div class="tool-btns">
                <el-button link @click="handleEdit(scope.$index)" class="ui-action ui-action-edit">{{ t('action.edit') }}</el-button>
                <el-button class="delete-btn ui-action ui-action-delete" link @click="handleDelete(scope.$index)">{{ t('action.delete') }}</el-button>
              </div>
            </template>
          </el-table-column>
        </el-table>
      </div>

      <!-- Detection regions -->
      <div v-else-if="props.config?.taskAreaHeader && props.config.taskAreaHeader.length !== 0" class="area-content">
        <div class="area-top">
          <div>{{ t('glossary.detectionAreaList') }}</div>
          <el-button id="onboarding-add-area" @click="addArea('detection')" type="primary" size="small" class="ui-secondary-button">{{ t('glossary.addArea') }}</el-button>
        </div>
        <el-table :data="props.config?.taskAreaRows || []" style="width: 100%"
          @row-click="chooseRow($event, 'detection')" :row-class-name="setRowIndex" :row-style="hightlight">
          <el-table-column v-for="(item, index) in props.config?.taskAreaHeader || []" :key="index" :label="resolveHeaderName(item)"
            show-overflow-tooltip>
            <template #header="scope">{{ scope.column.label }}</template>
            <template #default="scope">
              <span :style="{ color: colors[scope.row.index] }">{{ scope.row[item.key] }}</span>
            </template>
          </el-table-column>
          <el-table-column :label="t('field.actions')" min-width="90">
            <template #default="scope">
              <div class="tool-btns">
                <el-button link @click="handleEdit(scope.$index, 'detection')" class="ui-action ui-action-edit">{{ t('action.edit') }}</el-button>
                <el-button class="delete-btn ui-action ui-action-delete" link
                  @click="handleDelete(scope.$index, 'detection')">{{ t('action.delete') }}</el-button>
              </div>
            </template>
          </el-table-column>
        </el-table>
      </div>

      <!-- Masked regions -->
      <div v-if="props.config?.shieldAreaHeader && props.config.shieldAreaHeader.length !== 0" class="area-content">
        <div class="area-top">
          <div>{{ t('glossary.shieldAreaList') }}</div>
          <el-button @click="addArea('shield')" type="primary" size="small" class="ui-secondary-button">{{ t('glossary.addArea') }}</el-button>
        </div>
        <el-table :data="props.config?.shieldAreaRows || []" style="width: 100%"
          @row-click="chooseRow($event, 'shield')" :row-class-name="setRowIndex" :row-style="shieldHightlight">
          <el-table-column v-for="(item, index) in props.config?.shieldAreaHeader || []" :key="index" :label="resolveHeaderName(item)"
            show-overflow-tooltip>
            <template #header="scope">{{ scope.column.label }}</template>
            <template #default="scope">
              <span>{{ scope.row[item.key] }}</span>
            </template>
          </el-table-column>
          <el-table-column :label="t('field.actions')" min-width="90">
            <template #default="scope">
              <div class="tool-btns">
                <el-button link @click="handleEdit(scope.$index, 'shield')" class="ui-action ui-action-edit">{{ t('action.edit') }}</el-button>
                <el-button class="delete-btn ui-action ui-action-delete" link @click="handleDelete(scope.$index, 'shield')">{{ t('action.delete') }}</el-button>
              </div>
            </template>
          </el-table-column>
        </el-table>
      </div>
    </div>

    <el-dialog id="onboarding-area-dialog" :title="dialogTitle" v-model="addDialogVisible" width="560px" center class="ui-admin-dialog">
      <dynamicform v-model="addAreaDialogConfig" :labelWidth="'200px'" :algorithmCode="props.algorithmCode" ref="submitFormRef" @update:modelValue="handleFormUpdate"></dynamicform>
      <VisualRoiEditor v-if="addDialogVisible && addAreaType !== 'shield' && areaDialogMode !== 'add-line' && props.config?.visualQuestionEditing" ref="roiEditor" :params="roiParams" :questions="visualQuestions" />
      <template #footer>
        <span class="dialog-footer">
          <el-button size="small" @click="cancelAddClick">{{ t('action.cancel') }}</el-button>
          <el-button type="primary" size="small" class="mv-el-button" @click="sureAddClick">{{ t('action.ok') }}</el-button>
        </span>
      </template>
    </el-dialog>
    <el-dialog :title="t('common.notice')" v-model="sureDeleteClick" center width="402px" class="ui-admin-dialog">
      <div style="text-align: center">{{ t('action.confirmDelete') }}</div>
      <template #footer>
        <span class="dialog-footer">
          <el-button size="small" @click="sureDeleteClick = false">{{ t('action.cancel') }}</el-button>
          <el-button type="primary" size="small" class="mv-el-button" @click="deleteArea">{{ t('action.ok') }}</el-button>
        </span>
      </template>
    </el-dialog>
  </div>
</template>

<script setup>
import { ref, computed, watch, onMounted, getCurrentInstance, nextTick } from 'vue'
import { t } from '@/i18n'
import { resolveResourceParamText } from '@/utils/i18nResource'
import DetectionCanvas from './DetectionCanvas.vue'
import dynamicform from './dynamicForm.vue'
import VisualRoiEditor from '@/components/VisualRoiEditor.vue'
import { questionsFromParams } from '@/utils/visualQuestions'
import { getDefaultPointsRatio } from './defaultConfig.js'
import { v4 } from 'uuid'
import CatchPhoto from '@/assets/CatchPhoto.png'

const { proxy } = getCurrentInstance()

const props = defineProps({
  config: {
    type: Object,
    default: () => ({
      taskAreaRows: [],
      shieldAreaRows: [],
      taskAreaHeader: [],
      shieldAreaHeader: [],
      taskParam: [],
      channelId: '',
      regionType: '',
      maxAreaCount: 4,
      defaultFullScreen: false,
      areasTitle: []
    })
  },
  algorithmCode: [String, Number]
})

const emit = defineEmits(['update:config'])
const resolveHeaderName = (item) =>
  resolveResourceParamText(item, props.algorithmCode, 'name')

const roiEditor = ref(null)
const roiParams = ref([])
const visualQuestions = computed(() => questionsFromParams([...(props.config?.visualQuestionParams || []), ...(props.config?.taskParam || [])]))
const width = ref(550)
const height = ref(550 / 1.8)
const imgSrc = ref('')
const isLoadingImage = ref(false) // Loading state
const lastChannelId = ref('') // Last channelId, cached
let imageLoadTimer = null // Debounce timer
const allPoints = ref([])
const activeIndex = ref(null)
const shieldActiveIndex = ref(null)
const colors = ['rgb(24,144,255)', 'rgb(255,115,24)', 'rgb(24,255,89)', 'rgb(255,239,24)']
const areaDialogMode = ref('add-area')
const dialogTitle = computed(() => {
  const map = {
    'add-area': t('glossary.addArea'),
    'edit-area': t('glossary.editArea'),
    'add-line': t('glossary.addDetectionLine')
  }
  return map[areaDialogMode.value] || t('glossary.addArea')
})
const addDialogVisible = ref(false)
const sureDeleteClick = ref(false)
const addAreaType = ref('detection')
const addAreaDialogConfig = ref([])
const regionType = ref('')
const retroDirectParamIndex = ref(null)
const retroDirectType = ref(null)
const isDrawingLine = ref(false)
const associatedAreaConfig = ref(null)
const currentAlgorithmCode = ref(props.algorithmCode)
const tableKey = ref(0) // Used to force the table to re-render

// Local reactive data so the table updates in real time
const localTaskAreaRows = ref([])

const canvasRef = ref(null)
const submitFormRef = ref(null)

// Name of the detection line currently being drawn
const currentDrawingLineName = ref('')

const handlePoints = () => {
  allPoints.value = []
  props.config?.taskAreaRows?.forEach((element, index) => {
    const area = {
      points: [],
      associatedAreas: [],
      shieldPoints: [],
      linePoints: [],
      directionType: element.directionType,
      index: index
    }
    element.points?.forEach((pointRatio) => {
      area.points.push(ratioToPoints(pointRatio))
    })
    element.associatedAreas?.forEach((pointRatio) => {
      area.associatedAreas.push(ratioToPoints(pointRatio))
    })
    element.linePoints?.forEach((pointRatio) => {
      area.linePoints.push(ratioToPoints(pointRatio))
    })
    allPoints.value.push(area)
  })

  props.config?.shieldAreaRows?.forEach((element, index) => {
    if (allPoints.value[index]) {
      allPoints.value[index].shieldPoints = []
      element.shieldPoints?.forEach((pointRatio) => {
        allPoints.value[index].shieldPoints.push(ratioToPoints(pointRatio))
      })
    } else {
      const area = {
        points: [],
        associatedAreas: [],
        shieldPoints: [],
        linePoints: [],
        directionType: element.directionType,
        index: index
      }
      element.shieldPoints?.forEach((pointRatio) => {
        area.shieldPoints.push(ratioToPoints(pointRatio))
      })
      allPoints.value.push(area)
    }
  })

  if (activeIndex.value === null && shieldActiveIndex.value === null && (props.config?.taskAreaRows?.length || 0) !== 0) {
    activeIndex.value = (props.config?.taskAreaRows?.length || 1) - 1
  }
  if (activeIndex.value !== null) return
  if (shieldActiveIndex.value === null && (props.config?.shieldAreaRows?.length || 0) !== 0) {
    shieldActiveIndex.value = (props.config?.shieldAreaRows?.length || 1) - 1
  }
}

const reloadImage = () => {
  getImage(true) // Pass true to force a refresh
}

const getImage = (forceRefresh = false) => {
  // Fetch the image only when channelId is set
  if (!props.config?.channelId) {
    imgSrc.value = CatchPhoto
    lastChannelId.value = ''
    return
  }
  
  // Return early if channelId is unchanged and this is not a forced refresh
  if (lastChannelId.value === props.config.channelId && imgSrc.value && !forceRefresh) {
    return
  }
  
  // Avoid a duplicate request while loading
  if (isLoadingImage.value) {
    return
  }
  
  // Clear the previous timer
  if (imageLoadTimer) {
    clearTimeout(imageLoadTimer)
  }
  
  // Debounce to avoid several calls in a short time
  imageLoadTimer = setTimeout(() => {
    isLoadingImage.value = true
    lastChannelId.value = props.config.channelId
    
    proxy.$API.boxRecaptureImage({ videoChannelId: props.config.channelId }).then((res) => {
      const { resData } = res
      imgSrc.value = resData.url
    }).catch(() => {
      imgSrc.value = CatchPhoto
    }).finally(() => {
      isLoadingImage.value = false
    })
  }, forceRefresh ? 0 : 100) // Run at once on a forced refresh, otherwise after 100 ms
}

const changeRetroDirection = () => {
  retroDirectType.value = retroDirectType.value == '0' ? '1' : '0'
  if (props.config?.taskParam && retroDirectParamIndex.value !== -1) {
    props.config.taskParam[retroDirectParamIndex.value].value = retroDirectType.value
  }
}

const ratioToPoints = (ratio) => {
  return [width.value * ratio.xRatio, height.value * ratio.yRatio]
}

const chooseRow = (row, type) => {
  if (isDrawingLine.value) return
  if (type == 'shield') {
    activeIndex.value = null
    shieldActiveIndex.value = row.index
  } else {
    shieldActiveIndex.value = null
    activeIndex.value = row.index
  }
}

const setRowIndex = ({ row, rowIndex }) => {
  row.index = rowIndex
}

const hightlight = ({ rowIndex }) => {
  if (activeIndex.value == rowIndex) {
    return { 'background-color': 'var(--theme-accent-soft, rgba(24,144,255,.2))' }
  }
}

const shieldHightlight = ({ rowIndex }) => {
  if (shieldActiveIndex.value == rowIndex) {
    return { 'background-color': 'var(--theme-accent-soft, rgba(24,144,255,.2))' }
  }
}

// Handle form data updates
const handleFormUpdate = (newData) => {
  console.log('Form data updated:', newData)
  if (newData && Array.isArray(newData)) {
    // Make sure the update is reactive
    addAreaDialogConfig.value = [...newData]
    
    // Log name field updates separately
    const nameItem = newData.find(item => item.key === 'name')
    if (nameItem) {
      console.log('Detection line/region name updated to:', nameItem.value)
      
      // In edit mode, update the display in real time
      if (areaDialogMode.value === 'edit-area' && activeIndex.value !== null) {
        console.log('Updating the name display in edit mode')
      }
    }
  }
}

const addArea = (type) => {
  roiParams.value = []
  addAreaType.value = type
  areaDialogMode.value = 'add-area'
  if (addAreaType.value == 'shield') {
    if ((props.config?.shieldAreaRows?.length || 0) >= (props.config?.maxAreaCount || 0)) {
      return proxy.$message.error(t('validate.areaLimitReached'))
    }
    addAreaDialogConfig.value = (props.config?.shieldAreaHeader || []).map((item) => ({
      ...item,
      value: item.defaultValue || '' // Make sure there is a default value
    }))
  } else {
    if ((props.config?.taskAreaRows?.length || 0) >= (props.config?.maxAreaCount || 0)) {
      return proxy.$message.error(t('validate.areaLimitReached'))
    }
    addAreaDialogConfig.value = (props.config?.taskAreaHeader || []).map((item) => ({
      ...item,
      value: item.defaultValue || '' // Make sure there is a default value
    }))
  }
  console.log('addAreaDialogConfig set to:', JSON.parse(JSON.stringify(addAreaDialogConfig.value)))
  
  // Wait for the next tick so the component has rendered
  nextTick(() => {
    addDialogVisible.value = true
  })
}

const handleEdit = (index, type = 'detection') => {
  roiParams.value = JSON.parse(JSON.stringify(props.config?.taskAreaRows?.[index]?.params || []))
  addAreaType.value = type
  if (isDrawingLine.value) return proxy.$message.warning(t('validate.completeDrawingFirst'))
  areaDialogMode.value = 'edit-area'

  if (type == 'shield') {
    shieldActiveIndex.value = index
    activeIndex.value = null
    addAreaDialogConfig.value = (props.config?.shieldAreaHeader || []).map((item) => {
      let obj = { ...item }
      obj.value = props.config?.shieldAreaRows?.[index]?.[item.key] || item.defaultValue || ''
      return obj
    })
  } else {
    activeIndex.value = index
    shieldActiveIndex.value = null
    
    // Check whether this is a detection line (by regionType)
    const isDetectionLine = props.config?.regionType === 'cordon' || props.config?.regionType === 'oneWayCordon'
    
    if (isDetectionLine) {
      // Build a dedicated edit config for the detection line
      const currentRow = props.config?.taskAreaRows?.[index]
      addAreaDialogConfig.value = [
        {
          key: 'name',
          name: t('field.name'),
          defaultValue: '',
          description: t('validate.areaNameDescription'),
          type: 'text',
          regexpr: '/^\\S{1,32}$/',
          failedTip: t('validate.areaNameMaxNoSpaces'),
          value: currentRow?.name || '',
          isColumn: true
        }
      ]
      console.log('Detection line edit config:', JSON.parse(JSON.stringify(addAreaDialogConfig.value)))
    } else {
      // Edit config for a normal detection region
      addAreaDialogConfig.value = (props.config?.taskAreaHeader || []).map((item) => {
        let obj = { ...item }
        obj.value = props.config?.taskAreaRows?.[index]?.[item.key] || item.defaultValue || ''
        return obj
      })
    }
  }
  console.log('addAreaDialogConfig set for editing to:', JSON.parse(JSON.stringify(addAreaDialogConfig.value)))
  
  // Wait for the next tick so the data has been set
  nextTick(() => {
    addDialogVisible.value = true
  })
}

const handleDelete = (index, type) => {
  if (isDrawingLine.value) return proxy.$message.warning(t('validate.completeDrawingFirst'))
  if (type === 'shield') {
    shieldActiveIndex.value = index
    activeIndex.value = null
  } else {
    activeIndex.value = index
    shieldActiveIndex.value = null
  }
  sureDeleteClick.value = true
}

const sureAddClick = async () => {
  const result = await submitFormRef.value?.validateAndCollect()
  if (!result?.valid) return
  addAreaDialogConfig.value = result.params
  const roi = roiEditor.value?.collect()
  if (roi && !roi.valid) return proxy.$message.error(t('visualQuestions.roiInvalid'))

  if (areaDialogMode.value === 'add-line') {
    console.log('Current addAreaDialogConfig:', JSON.parse(JSON.stringify(addAreaDialogConfig.value)))
    
    // Step two: get the detection line name and start drawing
    const lineName = addAreaDialogConfig.value.find(item => item.key === 'name')?.value || t('glossary.detectionLine')
    
    console.log('Detection line name:', lineName)
    
    if (!lineName.trim()) {
      return proxy.$message.error(t('validate.areaNameRequired'))
    }
    
    // Store the detection line name for use when drawing finishes
    currentDrawingLineName.value = lineName.trim()
    
    // Enter drawing mode
    isDrawingLine.value = true
    activeIndex.value = null
    shieldActiveIndex.value = null
    addDialogVisible.value = false
    
    // Set the canvas direction type and clear the previous drawing state
    await nextTick()
    if (canvasRef.value) {
      canvasRef.value.directionType = props.regionType == 'cordon' ? '1' : '0'
      // Clear the previous drawing points
      if (canvasRef.value.drawingLinePoints) {
        canvasRef.value.drawingLinePoints.length = 0 // Empty the array but keep the reference
        console.log('Cleared the previous drawing points')
      }
      // Clear the selected polygon
      canvasRef.value.selectedPolygon = null
      console.log('Drawing state initialised, direction type:', canvasRef.value.directionType)
    }
    
    console.log('Started drawing detection line, name:', lineName)
    return
  }

  // Handle adding or editing other region types
  savePointsBeforeChange()

  // Deep-copy config so the update is reactive
  const updatedConfig = { ...props.config }
  
  // Deep-copy the arrays too
  if (updatedConfig.taskAreaRows) {
    updatedConfig.taskAreaRows = updatedConfig.taskAreaRows.map(row => ({ ...row }))
  }
  if (updatedConfig.shieldAreaRows) {
    updatedConfig.shieldAreaRows = updatedConfig.shieldAreaRows.map(row => ({ ...row }))
  }

  const detection = addAreaType.value !== 'shield'
  const rowsKey = detection ? 'taskAreaRows' : 'shieldAreaRows'
  updatedConfig[rowsKey] ||= []
  const rows = updatedConfig[rowsKey]
  let row
  if (areaDialogMode.value === 'add-area') {
    row = { name: '', areaId: v4(), params: [] }
    if (detection) {
      row.points = getDefaultPointsRatio(width.value, height.value, updatedConfig.regionType, updatedConfig.defaultFullScreen)
      if (associatedAreaConfig.value) row.associatedAreas = getDefaultPointsRatio(width.value, height.value, associatedAreaConfig.value[1].regionType, false, 150)
    } else {
      const type = ['hexagon', 'quadrilateral'].includes(updatedConfig.regionType) ? updatedConfig.regionType : 'quadrilateral'
      row.shieldPoints = getDefaultPointsRatio(width.value, height.value, type, updatedConfig.defaultFullScreen)
    }
    rows.push(row)
    activeIndex.value = detection ? rows.length - 1 : null
    shieldActiveIndex.value = detection ? null : rows.length - 1
  } else {
    row = rows[detection ? activeIndex.value : shieldActiveIndex.value]
  }
  if (!row) return
  const fields = new Map((roi?.params || row.params || []).map(p => [p.key, p.value]))
  for (const item of addAreaDialogConfig.value) {
    row[item.key] = item.value
    fields.set(item.key, item.value)
  }
  row.params = [...fields].map(([key, value]) => ({ key, value }))

  // Emit an update event to the parent
  console.log('Emitting config update:', JSON.parse(JSON.stringify(updatedConfig)))
  emit('update:config', updatedConfig)
  
  // Force the table to re-render
  tableKey.value++
  
  // Force the table data display to update
  nextTick(() => {
    // Run handlePoints again to reprocess the data
    handlePoints()
  })
  
  // Close the dialog after a delay so the data update completes
  await nextTick()
  addDialogVisible.value = false
}

// Save the drawn detection line data
const saveDrawingLineData = () => {
  console.log('Saving drawing data...')
  
  if (!canvasRef.value) {
    console.error('canvasRef does not exist')
    proxy.$message.error(t('validate.canvasMissing'))
    return
  }
  
  if (!currentDrawingLineName.value) {
    console.error('Detection line name is empty')
    proxy.$message.error(t('validate.areaNameEmpty'))
    return
  }
  
  // Get the drawing data from the canvas
  let result
  try {
    result = canvasRef.value.submit()
    console.log('canvas.submit() returned:', JSON.parse(JSON.stringify(result)))
  } catch (e) {
    console.error('canvas.submit() failed:', e)
    proxy.$message.error(t('validate.drawingDataFailed'))
    return
  }
  
  if (!result || result.length === 0) {
    console.error('submit() returned no data')
    proxy.$message.error(t('validate.noDrawingData'))
    return
  }
  
  // Deep-copy config
  const updatedConfig = { ...props.config }
  if (updatedConfig.taskAreaRows) {
    updatedConfig.taskAreaRows = [...updatedConfig.taskAreaRows]
  } else {
    updatedConfig.taskAreaRows = []
  }
  
  // Find the most recently drawn line (usually the last one)
  const latestDrawing = result[result.length - 1]
  console.log('Latest drawing data:', latestDrawing)
  
  if (latestDrawing && latestDrawing.linePoints && latestDrawing.linePoints.length >= 2) {
    // Build the new detection line data
    const newLineArea = {
      name: currentDrawingLineName.value,
      areaId: v4(),
      points: [],
      linePoints: latestDrawing.linePoints,
      directionType: latestDrawing.directionType || (props.regionType == 'cordon' ? '1' : '0'),
      index: updatedConfig.taskAreaRows.length
    }
    
    // Add the associated region too, if one is configured
    if (latestDrawing.associatedAreas && latestDrawing.associatedAreas.length > 0) {
      newLineArea.associatedAreas = latestDrawing.associatedAreas
    }
    
    updatedConfig.taskAreaRows.push(newLineArea)
    
    console.log('Saving detection line data:', newLineArea)
    console.log('Updated taskAreaRows:', updatedConfig.taskAreaRows)
    
    // Emit the update event
    emit('update:config', updatedConfig)
    
    // Force the table to re-render
    tableKey.value++
    
    // Clear the name of the current drawing
    currentDrawingLineName.value = ''
    
    proxy.$message.success(t('common.detectionLineSaved', { name: newLineArea.name }))
  } else {
    console.error('Invalid linePoints data:', latestDrawing?.linePoints)
    proxy.$message.error(t('validate.invalidLinePoints'))
  }
}

const savePointsBeforeChange = () => {
  const result = canvasRef.value.submit()
  
  // Deep-copy config
  const updatedConfig = { ...props.config }
  if (updatedConfig.taskAreaRows) {
    updatedConfig.taskAreaRows = [...updatedConfig.taskAreaRows]
  }
  if (updatedConfig.shieldAreaRows) {
    updatedConfig.shieldAreaRows = [...updatedConfig.shieldAreaRows]
  }
  
  result.forEach((item, index) => {
    if (item.points.length > 0 || item.linePoints.length > 0) {
      if (updatedConfig?.taskAreaRows?.[index]) {
        updatedConfig.taskAreaRows[index] = {
          ...updatedConfig.taskAreaRows[index],
          points: item.points,
          associatedAreas: item.associatedAreas,
          linePoints: item.linePoints,
          directionType: item.directionType,
          index: index
        }
      } else {
        const newArea = {
          name: addAreaDialogConfig.value[0]?.value || '',
          areaId: v4(),
          points: item.points,
          shieldPoints: item.shieldPoints,
          associatedAreas: item.associatedAreas,
          linePoints: item.linePoints,
          directionType: item.directionType,
          index: index
        }
        if (!updatedConfig.taskAreaRows) {
          updatedConfig.taskAreaRows = []
        }
        updatedConfig.taskAreaRows.push(newArea)
      }
    }

    if (item.shieldPoints && item.shieldPoints.length > 0) {
      if (updatedConfig?.shieldAreaRows?.[index]) {
        updatedConfig.shieldAreaRows[index] = {
          ...updatedConfig.shieldAreaRows[index],
          shieldPoints: item.shieldPoints,
          index: index
        }
      } else {
        const newArea = {
          name: addAreaDialogConfig.value[0]?.value || '',
          areaId: v4(),
          shieldPoints: item.shieldPoints,
          index: index
        }
        if (!updatedConfig.shieldAreaRows) {
          updatedConfig.shieldAreaRows = []
        }
        updatedConfig.shieldAreaRows.push(newArea)
      }
    }
  })
  
  // Emit the update event
  emit('update:config', updatedConfig)
}

const cancelAddClick = () => {
  addDialogVisible.value = false
}

const deleteArea = () => {
  savePointsBeforeChange()
  sureDeleteClick.value = false
  
  // Deep-copy config
  const updatedConfig = { ...props.config }
  
  if (shieldActiveIndex.value !== null) {
    if (updatedConfig?.shieldAreaRows) {
      updatedConfig.shieldAreaRows = [...updatedConfig.shieldAreaRows]
      updatedConfig.shieldAreaRows.splice(shieldActiveIndex.value, 1)
    }
  } else {
    if (updatedConfig?.taskAreaRows) {
      updatedConfig.taskAreaRows = [...updatedConfig.taskAreaRows]
      updatedConfig.taskAreaRows.splice(activeIndex.value, 1)
    }
  }
  
  // Emit the update event
  console.log('Emitting config update after delete:', updatedConfig)
  emit('update:config', updatedConfig)
  
  // Force the table to re-render
  tableKey.value++
  
  activeIndex.value = null
  shieldActiveIndex.value = null
}

const drawLine = () => {
  if (!isDrawingLine.value) {
    // Start a new drawing
    if ((props.config?.taskAreaRows?.length || 0) >= (props.config?.maxAreaCount || 0)) {
      return proxy.$message.error(t('validate.areaLimitReached'))
    }
    areaDialogMode.value = 'add-line'
    
    // Build the form config
    const formConfig = {
      key: 'name',
      name: t('field.name'),
      defaultValue: '',
      description: t('validate.areaNameDescription'),
      type: 'text',
      regexpr: '/^\\S{1,32}$/',
      failedTip: t('validate.areaNameMaxNoSpaces'),
      value: '', // Start with an empty string
      isColumn: true
    }
    
    addAreaDialogConfig.value = [formConfig]
    console.log('drawLine set addAreaDialogConfig:', JSON.parse(JSON.stringify(addAreaDialogConfig.value)))
    
    // Wait for the next tick so the data has been set
    nextTick(() => {
      addDialogVisible.value = true
      activeIndex.value = null
    })
  } else {
    // Finish the current drawing
    console.log('Drawing finished, saving detection line data')
    
    // Check whether there is drawn line data
    if (!canvasRef.value) {
      return proxy.$message.error(t('validate.canvasMissing'))
    }
    
    const drawingPoints = canvasRef.value.drawingLinePoints
    console.log('Points drawn so far:', drawingPoints?.length)
    
    if (!drawingPoints || drawingPoints.length < 2) {
      return proxy.$message.warning(t('validate.drawAtLeastTwoPoints'))
    }
    
    // Save the current line data
    saveDrawingLineData()
    
    // Leave drawing mode
    isDrawingLine.value = false
    
    // Make the new detection line the active one
    nextTick(() => {
      if (activeIndex.value === null) {
        activeIndex.value = (props.config?.taskAreaRows?.length || 1) - 1
      }
    })
    
    console.log('Drawing finished, detection line saved')
  }
}

const bidirectionalClick = () => {
  if (isDrawingLine.value) {
    const directionTypeValue = canvasRef.value?.directionType
    canvasRef.value.directionType = directionTypeValue === '0' ? '1' : '0'
  } else {
    const directionTypeValue = allPoints.value[activeIndex.value].directionType
    allPoints.value[activeIndex.value].directionType = directionTypeValue === '0' ? '1' : '0'
  }
  canvasRef.value?.drawLineOperation('type')
}

const changeDirection = () => {
  if (isDrawingLine.value) {
    canvasRef.value.isReversed = !canvasRef.value.isReversed
    canvasRef.value.drawingLinePoints.reverse()
  } else {
    const linePoints = allPoints.value[activeIndex.value].linePoints
    linePoints.reverse()
  }
  canvasRef.value?.drawLineOperation('direction')
}

const deleteDrawingLine = () => {
  if (isDrawingLine.value) {
    // Clear the drawing data
    if (canvasRef.value) {
      canvasRef.value.drawLineOperation('delete')
      canvasRef.value.drawingLinePoints = []
      canvasRef.value.selectedPolygon = null
    }
    
    // Leave drawing mode
    isDrawingLine.value = false
    
    // Clear the name of the current drawing
    currentDrawingLineName.value = ''
    
    console.log('Cancelled the current drawing')
  }
}

onMounted(() => {
  handlePoints()
  // Fetch the image only when there is a channelId
  if (props.config?.channelId) {
    getImage()
  }
})

watch(() => props.config, (newVal, oldVal) => {
  if (!newVal) return
  regionType.value = newVal.regionType
  if (isDrawingLine.value) {
    canvasRef.value.drawingLinePoints = []
    isDrawingLine.value = false
    canvasRef.value.selectedPolygon = null
  }

  retroDirectParamIndex.value = newVal?.taskParam?.findIndex((item) => item.type === 'retroDirect') ?? -1
  if (retroDirectParamIndex.value !== -1) {
    retroDirectType.value = newVal?.taskParam?.[retroDirectParamIndex.value]?.value
  } else {
    retroDirectType.value = null
  }
  associatedAreaConfig.value = newVal?.areasTitle
  
  // Fetch the image only when channelId actually changes
  if (!oldVal || (newVal.channelId && newVal.channelId !== oldVal.channelId)) {
    getImage()
  }
}, { deep: true, immediate: true })

watch(() => props.algorithmCode, (newVal) => {
  activeIndex.value = null
  shieldActiveIndex.value = null
  currentAlgorithmCode.value = newVal
  getImage()
})

watch(() => props.config?.taskAreaRows, (newVal) => {
  if (newVal) {
    handlePoints()
  }
}, { deep: true })

watch(() => props.config?.shieldAreaRows, (newVal) => {
  if (newVal) {
    handlePoints()
  }
}, { deep: true })

// Watch addAreaDialogConfig changes, for debugging
watch(() => addAreaDialogConfig.value, (newVal) => {
  console.log('addAreaDialogConfig changed:', JSON.parse(JSON.stringify(newVal)))
  // Log name field changes separately
  const nameItem = newVal.find(item => item.key === 'name')
  if (nameItem) {
    console.log('Detection line name field changed:', nameItem.value)
  }
}, { deep: true })

// Watch the dialog visibility so the data stays in sync
watch(() => addDialogVisible.value, (newVal) => {
  if (newVal) {
    console.log('addAreaDialogConfig when the dialog opened:', JSON.parse(JSON.stringify(addAreaDialogConfig.value)))
  }
})
</script>

<style lang="scss" scoped>
.main-container {
  margin-top: 20px;
  padding-bottom: 30px;
  display: flex;
}

.left-config {
  width: 550px;

  .btn-tools {
    margin-bottom: 10px;
  }
}

.right-config {
  flex: 1;
  display: flex;
  flex-direction: column;
  margin-left: 15px;
  min-width: 200px;

  .area-content {
    margin-bottom: 20px;
  }

  .area-top {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 10px;
  }

  .area-tools {
    margin-bottom: 10px;
  }

  .tool-btns {
    .el-button {
      padding: 0;
    }

    .delete-btn {
      color: var(--danger-color);
    }
  }
}
</style>
