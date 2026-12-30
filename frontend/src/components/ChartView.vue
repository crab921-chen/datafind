<template>
  <div ref="root" class="chart-view" role="img" :aria-label="label"></div>
</template>

<script setup>
import { onMounted, onBeforeUnmount, ref, watch } from 'vue'
import * as echarts from 'echarts/core'
import { BarChart, LineChart, PieChart, ScatterChart } from 'echarts/charts'
import { GridComponent, LegendComponent, TooltipComponent } from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

echarts.use([BarChart, LineChart, PieChart, ScatterChart, GridComponent, LegendComponent, TooltipComponent, CanvasRenderer])

const props = defineProps({ option: { type: Object, required: true }, label: { type: String, default: '数据图表' } })
const root = ref(null)
let chart
let observer
onMounted(() => {
  chart = echarts.init(root.value)
  chart.setOption(props.option, true)
  observer = new ResizeObserver(() => chart.resize())
  observer.observe(root.value)
})
watch(() => props.option, value => chart?.setOption(value, true), { deep: true })
onBeforeUnmount(() => { observer?.disconnect(); chart?.dispose() })
</script>
