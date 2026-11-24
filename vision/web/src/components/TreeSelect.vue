<template>
  <el-select 
    :key="renderKey"
    ref="selectRef" 
    :model-value="modelValue" 
    :placeholder="placeholder || t('event.pleaseSelect')" 
    @visible-change="visibleChange" 
    size="small" 
    filterable 
    :filter-method="filterTree" 
    :clearable="clearable" 
    :disabled="disabled" 
    @clear="clear"
  >
    <el-option 
      ref="optionRef" 
      class="option" 
      :value="optionData.id" 
      :label="optionData.name"
    >
      <el-tree 
        ref="treeRef" 
        class="tree" 
        :node-key="nodeKey" 
        :data="data" 
        :props="props" 
        default-expand-all 
        highlight-current 
        :expand-on-click-node="false" 
        @node-click="handleNodeClick" 
        :filter-node-method="filterLeafNode"
      />
    </el-option>
  </el-select>
</template>
  
<script setup>
import { ref, watch, nextTick, onMounted } from 'vue'
import { t } from '@/i18n'

const props = defineProps({
  // v-model binding
  modelValue: {
    type: [String, Number],
    default: ''
  },
  // Tree data
  data: {
    type: Array,
    default: () => []
  },
  // Property that uniquely identifies each tree node
  nodeKey: {
    type: [String, Number],
    default: 'id'
  },
  // Tree props configuration
  props: {
    type: Object,
    default: () => ({
      label: 'label',
      children: 'children'
    })
  },
  placeholder: {
    type: String,
    default: ''
  },
  // Whether to show the full path
  showFullPath: {
    type: Boolean,
    default: false
  },
  // Whether only leaf nodes can be selected
  onlyLeaf: {
    type: Boolean,
    default: true
  },
  disabled: {
    type: Boolean,
    default: false
  },
  clearable: {
    type: Boolean,
    default: false
  }
})

const emit = defineEmits(['update:modelValue'])

const selectRef = ref(null)
const treeRef = ref(null)
const optionRef = ref(null)
const filterText = ref('')
const optionData = ref({
  id: '',
  name: ''
})
const renderKey = ref(0)

// Whether the value is empty
const isEmpty = (val) => {
  if (!val) return true
  if (Array.isArray(val)) return val.length === 0
  if (typeof val === 'object') {
    for (let key in val) {
      return false
    }
    return true
  }
  return false
}

// Handle node click
const handleNodeClick = (data, node) => {
  if (
    props.onlyLeaf &&
    data[props.props.children] &&
    data[props.props.children].length > 0
  ) {
    node.expanded = !node.expanded
    return
  }
  
  const label = props.props.label || 'name'
  emit('update:modelValue', data[props.nodeKey])
  
  if (props.showFullPath) {
    const fullPath = getFullPath(node, label)
    optionData.value.name = fullPath
  } else {
    optionData.value.name = data[label]
  }

  optionData.value.id = data[props.nodeKey]
  filterText.value = '' // Clear the filter text
  treeRef.value.filter('') // Clear the tree filter state
  // Close the dropdown
  nextTick(() => {
    if (selectRef.value && typeof selectRef.value.blur === 'function') {
      selectRef.value.blur()
    }
    if (selectRef.value && typeof selectRef.value.toggleMenu === 'function') {
      selectRef.value.toggleMenu()
    }
    if (selectRef.value && 'visible' in selectRef.value) {
      selectRef.value.visible = false
    }
    renderKey.value += 1
  })
}

// Initialize
const init = (val) => {
  if (val) {
    nextTick(() => {
      const label = props.props.label || 'name'
      treeRef.value.setCurrentKey(val)
      const node = treeRef.value.getNode(val)
      if (node) {
        optionData.value.id = val
        if (props.showFullPath) {
          const fullPath = getFullPath(node, label)
          optionData.value.name = fullPath
        } else {
          optionData.value.name = node.label
        }
      }
    })
  } else {
    treeRef.value?.setCurrentKey(null)
  }
}

// Dropdown shown or hidden
const visibleChange = (e) => {
  if (e) {
    setTimeout(() => {
      const dropdowns = document.querySelectorAll('.el-select-dropdown__wrap')
      dropdowns.forEach((dropdown) => {
        if (dropdown.offsetParent !== null) {
          dropdown.scrollTop = 0

          // If a value is selected, scroll to the selected node
          if (props.modelValue) {
            const selectedNode = dropdown.querySelector('.is-current')
            if (selectedNode) {
              selectedNode.scrollIntoView({
                block: 'center',
                behavior: 'auto'
              })
            }
          }
        }
      })
    }, 50)
  } else {
    filterText.value = ''
    treeRef.value?.filter('')
  }
}

// Get the full path
const getFullPath = (node, label) => {
  let path = node.data[label]
  let parent = node.parent
  while (parent && parent.data && parent.level > 0) {
    path = parent.data[label] + '/' + path
    parent = parent.parent
  }
  return path
}

// Filter the tree
const filterTree = (value) => {
  filterText.value = value
}

// Filter leaf nodes
const filterLeafNode = (value, data) => {
  if (!value) return true
  return data.label.indexOf(value) !== -1
}

// Clear
const clear = () => {
  emit('update:modelValue', '')
}

// Watch modelValue changes
watch(() => props.modelValue, (val) => {
  if (!isEmpty(props.data)) {
    init(val)
  }
})

// Watch data changes
watch(() => props.data, (val) => {
  if (!isEmpty(val)) {
    init(props.modelValue)
  }
})

// Watch filterText changes
watch(filterText, (val) => {
  treeRef.value?.filter(val)
})

// On mount
onMounted(() => {
  if (!isEmpty(props.data)) {
    init(props.modelValue)
  }
})
</script>
  
<style lang="scss" scoped>
.option {
  height: auto;
  line-height: 1;
  padding: 0;
  background-color: var(--theme-surface, #fff);
}

.tree {
  padding: 4px 20px;
  font-weight: 400;
}
</style>
