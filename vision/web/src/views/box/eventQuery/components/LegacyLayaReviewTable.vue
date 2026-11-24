<template>
    <el-table :data="rows" row-key="event_id" :empty-text="emptyText" class="legacy-review-table">
      <el-table-column type="expand">
        <template #default="{ row }">
          <el-descriptions :column="1" border class="legacy-review-details">
            <el-descriptions-item label="Alarm candidate ID">{{ row.event_id }}</el-descriptions-item>
            <el-descriptions-item label="Task / run batch">{{ row.task_id }} / {{ row.run_epoch }}</el-descriptions-item>
            <el-descriptions-item label="Question / policy">{{ row.question_id }} v{{ row.question_version }} / {{ row.policy_version }}</el-descriptions-item>
            <el-descriptions-item label="Probability (helmet / no helmet / uncertain)">{{ probabilities(row) }}</el-descriptions-item>
            <el-descriptions-item label="Precision status">{{ row.result?.numeric_status || 'No model result' }}</el-descriptions-item>
          </el-descriptions>
        </template>
      </el-table-column>
      <el-table-column label="Time" min-width="165"><template #default="{ row }">{{ new Date(row.created_ms).toLocaleString() }}</template></el-table-column>
      <el-table-column prop="channel_name" label="Channel" />
      <el-table-column label="Mode"><template #default="{ row }">{{ row.mode === 'review' ? 'Timed review' : 'Observe' }}</template></el-table-column>
      <el-table-column label="Result"><template #default="{ row }">{{ decisions[row.result?.decision] || 'Awaiting result' }}</template></el-table-column>
      <el-table-column label="Reason" min-width="210"><template #default="{ row }">{{ reasons[row.result?.reason] || row.result?.reason || 'Processing' }}</template></el-table-column>
      <el-table-column label="Alarm record"><template #default="{ row }">{{ publications[row.publication] || row.publication }}</template></el-table-column>
    </el-table>
</template>
<script setup>
defineProps({ rows: { type: Array, default: () => [] }, emptyText: { type: String, default: '' } })
const decisions = { unknown: 'Uncertain (passed through)', confirm: 'Alarm confirmed', reject: 'Filter suggested' }
const publications = { published: 'Written to alarms', filtered: 'Filtered', interrupted: 'Publishing interrupted (check alarms)', pending: 'Pending publication', alarm_store_failed: 'Failed to store alarm' }
const reasons = { business_qualification_pending: 'Awaiting business sample acceptance', worker_unavailable: 'Service unavailable', deadline_exceeded: 'Review deadline exceeded', queue_full: 'Review queue full', stale_task_run: 'Task stopped or restarted', engine_restarted: 'Engine restarted', unsupported_or_empty_roi: 'Image unavailable or contains multiple targets', model_identity_mismatch: 'Model version mismatch', helmet_present: 'Helmet detected', helmet_absent: 'No helmet detected', uncertain_or_low_confidence: 'Uncertain result or low confidence' }
const probabilities = row => row.result?.probabilities?.map(v => `${(v * 100).toFixed(1)}%`).join(' / ') || '—'
</script>
<style scoped>
.legacy-review-details { padding: 14px 20px; background: var(--bg-subtle); overflow-wrap: anywhere; }
.legacy-review-table :deep(.cell) { line-height: 1.6; overflow-wrap: anywhere; }
</style>
