<script setup>
import { computed, onMounted, onUnmounted, reactive, ref, watch } from 'vue'
import { DataAnalysis, Histogram, Operation, TrendCharts, Refresh, VideoPlay, VideoPause, UserFilled } from '@element-plus/icons-vue'
import { ElMessage } from 'element-plus'
import ChartView from './components/ChartView.vue'

const section = ref('train')
const tab = ref('score')
const data = ref(null)
const distribution = ref(null)
const distributionLoading = ref(false)
const dataChart = ref('amount')
const featureQuery = ref('')
const error = ref('')
const model = ref('xgboost')
const size = ref(10)
const params = reactive({})
const job = ref(null)
const threshold = ref(.5)
const adjusted = ref(null)
const feature = ref('TransactionAmt')
const category = ref('ProductCD')
const support = ref(.001)
const confidence = ref(.06)
const lift = ref(1.5)
const previewK = ref(3)
const previewIterations = ref(80)
const preview = ref(null)
const previewLoading = ref(false)
let timer
let previewTimer
let previewRequest = 0
let distributionRequest = 0

const modelNames = { xgboost: 'XGBoost', random_forest: '随机森林', decision_tree: '决策树', logistic_regression: '逻辑回归', kmeans: 'MiniBatchKMeans', association: '关联规则挖掘' }
const spec = {
  xgboost: [['n_estimators', '最大树数', 50, 900, 25, 250], ['max_depth', '树深', 2, 12, 1, 8], ['learning_rate', '学习率', .01, .3, .01, .04]],
  random_forest: [['n_estimators', '树数', 20, 200, 10, 80], ['max_depth', '最大树深', 3, 30, 1, 16], ['min_samples_leaf', '叶节点最少样本', 1, 50, 1, 12]],
  decision_tree: [['max_depth', '最大树深', 2, 30, 1, 12], ['min_samples_leaf', '叶节点最少样本', 1, 100, 1, 30]],
  logistic_regression: [['C', '正则强度倒数 C', .01, 10, .01, 1], ['max_iter', '最大求解次数', 30, 300, 10, 80]],
  kmeans: [['n_clusters', '聚类数 K', 2, 15, 1, 8], ['batch_size', '批次大小', 256, 8192, 256, 4096], ['max_iter', '最大迭代次数', 20, 200, 10, 100]],
  association: [['min_support', '最小支持度', .001, .02, .001, .001], ['min_confidence', '最小置信度', .06, .5, .01, .06], ['min_lift', '最小提升度', 1.5, 10, .1, 1.5]],
}
watch(model, name => { spec[name].forEach(item => { params[item[0]] = item[5] }) }, { immediate: true })
const active = computed(() => job.value?.status === 'running')
const result = computed(() => job.value?.result)
const metrics = computed(() => adjusted.value || result.value?.metrics)
const selectedFeature = computed(() => data.value?.features.find(row => row.feature === feature.value))
const filteredFeatures = computed(() => (data.value?.features || []).filter(row => row.feature.toLowerCase().includes(featureQuery.value.trim().toLowerCase())))
const chartNames = { amount: '金额分布与欺诈率', category: '类别频次与欺诈率', weekly: '相对周交易趋势', missing: '高缺失率特征', correlation: '特征之间的 Pearson 相关性' }
const categories = computed(() => [...new Set(data.value?.categories.map(row => row.feature) || [])])
const categoryRows = computed(() => (data.value?.categories || []).filter(row => row.feature === category.value).slice(0, 12))
const rules = computed(() => (data.value?.rules || []).filter(row => +row.train_support >= support.value && +row.train_confidence >= confidence.value && +row.train_lift >= lift.value))
const number = value => Number(value || 0).toLocaleString('zh-CN')
const pct = value => (Number(value || 0) * 100).toFixed(2) + '%'
const score = value => Number(value || 0).toFixed(4)

async function api(path, options) {
  const response = await fetch(path, options)
  const body = await response.json()
  if (!response.ok) throw new Error(body.error || '请求失败')
  return body
}
async function load() { try { data.value = await api('/api/bootstrap'); error.value = '' } catch (e) { error.value = e.message } }
async function loadDistribution() {
  const requestId = ++distributionRequest
  distributionLoading.value = true
  try {
    const next = await api('/api/distribution?sample_pct=' + size.value)
    if (requestId === distributionRequest) distribution.value = next
  } catch (e) { if (requestId === distributionRequest) ElMessage.error('读取数据分布失败：' + e.message) }
  finally { if (requestId === distributionRequest) distributionLoading.value = false }
}
async function updatePreview() {
  const requestId = ++previewRequest
  previewLoading.value = true
  try {
    const next = await api('/api/preview?k=' + previewK.value + '&max_iter=' + previewIterations.value)
    if (requestId === previewRequest) preview.value = next
  } catch (e) { if (requestId === previewRequest) ElMessage.error('聚类预览失败：' + e.message) }
  finally { if (requestId === previewRequest) previewLoading.value = false }
}
watch(size, loadDistribution)
watch([previewK, previewIterations], () => {
  clearTimeout(previewTimer)
  previewTimer = setTimeout(updatePreview, 450)
})
watch(() => [model.value, params.n_clusters, params.max_iter], () => {
  if (model.value === 'kmeans') {
    previewK.value = params.n_clusters
    previewIterations.value = params.max_iter
  }
})
async function poll() {
  try {
    job.value = await api('/api/jobs/' + job.value.id)
    if (job.value.status !== 'running') {
      clearInterval(timer); timer = null
      if (result.value?.metrics) threshold.value = result.value.metrics.threshold
      if (job.value.status === 'failed') ElMessage.error(job.value.error || '训练失败')
    }
  } catch (e) { clearInterval(timer); timer = null; ElMessage.error(e.message) }
}
async function train() {
  const selected = Object.fromEntries(spec[model.value].map(item => [item[0], params[item[0]]]))
  try {
    adjusted.value = null
    job.value = await api('/api/jobs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ model: model.value, sample_pct: size.value, params: selected }) })
    localStorage.setItem('dashboardJobId', job.value.id)
    tab.value = 'score'
    timer = setInterval(poll, 1500)
  } catch (e) { ElMessage.error(e.message) }
}
async function stop() {
  if (!job.value?.id) return
  try { job.value = await api('/api/jobs/' + job.value.id + '/cancel', { method: 'POST' }); clearInterval(timer); timer = null }
  catch (e) { ElMessage.error(e.message) }
}
async function changeThreshold() {
  try { adjusted.value = await api('/api/jobs/' + job.value.id + '/threshold?value=' + threshold.value) }
  catch (e) { ElMessage.error(e.message) }
}
onMounted(async () => {
  load()
  loadDistribution()
  updatePreview()
  const id = localStorage.getItem('dashboardJobId')
  if (!id) return
  try {
    job.value = await api('/api/jobs/' + id)
    if (job.value?.config) {
      model.value = job.value.config.model
      size.value = job.value.config.sample_pct
      Object.assign(params, job.value.config.params)
    }
    if (job.value?.result?.metrics) threshold.value = job.value.result.metrics.threshold
    if (job.value?.status === 'running') timer = setInterval(poll, 1500)
  } catch { localStorage.removeItem('dashboardJobId') }
})
onUnmounted(() => { clearInterval(timer); clearTimeout(previewTimer) })

const colors = ['#527af5', '#9170f8', '#20bca2', '#ffad68', '#df6f9e', '#58bfd4', '#efc86c', '#6b87b1']
const base = (names, series, extra = {}) => ({ color: colors, tooltip: { trigger: 'axis' }, grid: { left: 58, right: 34, top: 40, bottom: 44, containLabel: true }, xAxis: { type: 'category', data: names, axisLine: { lineStyle: { color: '#bfc8de' } }, axisLabel: { color: '#6e7894' } }, yAxis: { type: 'value', splitLine: { lineStyle: { color: '#edf0f7' } }, axisLabel: { color: '#6e7894' } }, series, ...extra })
const pair = (points, x, y, color = colors[0]) => ({ color: [color], tooltip: { trigger: 'item' }, grid: { left: 55, right: 45, top: 28, bottom: 55 }, xAxis: { type: 'value', name: x, min: 0, max: 1, splitLine: { lineStyle: { color: '#edf0f7' } } }, yAxis: { type: 'value', name: y, min: 0, max: 1, splitLine: { lineStyle: { color: '#edf0f7' } } }, series: [{ type: 'line', data: points || [], showSymbol: false }] })
const fraudPie = computed(() => { const p = distribution.value || {}; return { color: [colors[0], colors[3]], tooltip: { trigger: 'item' }, legend: { bottom: 0 }, series: [{ type: 'pie', radius: ['56%', '78%'], center: ['50%', '43%'], label: { show: false }, data: [{ name: '正常', value: p.rows - p.fraud_count }, { name: '欺诈', value: p.fraud_count }] }] } })
const previewDistribution = computed(() => {
  const rows = distribution.value?.histograms || []
  return { color: [colors[0], colors[1]], tooltip: { trigger: 'axis' },
    legend: { top: 0, textStyle: { color: '#34406d', fontSize: 10 } },
    grid: { left: 36, right: 10, top: 38, bottom: 30 },
    xAxis: { type: 'category', data: rows[0]?.centers || [], axisLabel: { color: '#7883a5', interval: 5, fontSize: 10 }, axisLine: { lineStyle: { color: '#cbd2e9' } } },
    yAxis: { type: 'value', axisLabel: { color: '#7883a5', fontSize: 10 }, splitLine: { lineStyle: { color: '#edf0f8' } } },
    series: rows.map((row, i) => ({ name: row.name, type: 'bar', data: row.values, barGap: '-65%', barWidth: '50%', itemStyle: { opacity: i ? .62 : .72 } })) }
})
const previewScatter = computed(() => {
  const current = preview.value
  return { color: colors, tooltip: { trigger: 'item', formatter: item => '簇 ' + item.seriesIndex + '<br>' + item.value.join(' / ') },
    grid: { left: 32, right: 12, top: 12, bottom: 29 },
    xAxis: { type: 'value', name: 'PCA 1', nameLocation: 'middle', nameGap: 21, axisLabel: { fontSize: 10, color: '#7883a5' }, splitLine: { lineStyle: { color: '#edf0f8' } } },
    yAxis: { type: 'value', name: 'PCA 2', nameGap: 20, axisLabel: { fontSize: 10, color: '#7883a5' }, splitLine: { lineStyle: { color: '#edf0f8' } } },
    series: Array.from({ length: current?.k || 0 }, (_, i) => ({ type: 'scatter', symbolSize: 5, data: (current?.points || []).filter(point => point[2] === i).map(point => point.slice(0, 2)) })) }
})
const historicalTrend = computed(() => {
  const folds = data.value?.temporal_folds || []
  const names = ['第 1 折', '第 2 折', '第 3 折']
  return base(names, ['depth8_lr004', 'depth6_lr004'].map((name, i) => ({
    name: i ? '深度 6' : '深度 8', type: 'line', smooth: true, symbolSize: 7,
    data: [1, 2, 3].map(fold => +Number(folds.find(row => row.model === name && row.split === 'fold_' + fold)?.pr_auc || 0).toFixed(4)),
  })), { legend: { top: 0 }, grid: { left: 42, right: 14, top: 33, bottom: 32 },
    yAxis: { type: 'value', min: .45, max: .65, name: 'PR-AUC', splitLine: { lineStyle: { color: '#edf0f8' } } } })
})
const weekly = computed(() => { const rows = [...(data.value?.weeks || [])].sort((a, b) => +a.relative_week - +b.relative_week); return base(rows.map(r => r.relative_week), [{ name: '交易笔数', type: 'bar', data: rows.map(r => +r.transactions) }, { name: '欺诈率 %', type: 'line', yAxisIndex: 1, data: rows.map(r => +(r.fraud_rate * 100).toFixed(2)) }], { legend: { top: 0 }, yAxis: [{ type: 'value', name: '笔数' }, { type: 'value', name: '欺诈率 %' }] }) })
const amount = computed(() => { const rows = [...(data.value?.amount_bands || [])].sort((a, b) => parseFloat(a.amount_band.slice(1)) - parseFloat(b.amount_band.slice(1))); return base(rows.map(r => r.amount_band), [{ name: '交易笔数', type: 'bar', data: rows.map(r => +r.transactions) }, { name: '欺诈率 %', type: 'line', yAxisIndex: 1, data: rows.map(r => +(r.fraud_rate * 100).toFixed(2)) }], { legend: { top: 0 }, xAxis: { type: 'category', data: rows.map(r => r.amount_band), axisLabel: { rotate: 20 } }, yAxis: [{ type: 'value', name: '笔数' }, { type: 'value', name: '欺诈率 %' }] }) })
const categoryPlot = computed(() => base(categoryRows.value.map(r => r.category), [{ name: '交易笔数', type: 'bar', data: categoryRows.value.map(r => +r.transactions) }, { name: '欺诈率 %', type: 'line', yAxisIndex: 1, data: categoryRows.value.map(r => +(r.fraud_rate * 100).toFixed(2)) }], { legend: { top: 0 }, yAxis: [{ type: 'value', name: '笔数' }, { type: 'value', name: '欺诈率 %' }] }))
const missing = computed(() => { const rows = [...(data.value?.features || [])].sort((a, b) => +b.missing_rate - +a.missing_rate).slice(0, 12).reverse(); return { ...base(rows.map(r => r.feature), [{ type: 'bar', data: rows.map(r => +(r.missing_rate * 100).toFixed(1)) }]), xAxis: { type: 'value', max: 100 }, yAxis: { type: 'category', data: rows.map(r => r.feature) } } })
const correlation = computed(() => { const rows = [...(data.value?.correlations || [])].sort((a, b) => Math.abs(+b.pearson_r) - Math.abs(+a.pearson_r)).slice(0, 12).reverse(); return { ...base(rows.map(r => r.feature_a + ' / ' + r.feature_b), [{ type: 'bar', data: rows.map(r => +(+r.pearson_r).toFixed(3)) }]), tooltip: { trigger: 'item', formatter: item => item.name + '<br>r = ' + item.value + '<br>共同非空样本：' + number(rows[item.dataIndex].pairwise_observed_rows) }, xAxis: { type: 'value', min: -1, max: 1 }, yAxis: { type: 'category', data: rows.map(r => r.feature_a + ' / ' + r.feature_b) } } })
const pr = computed(() => pair(result.value?.pr, 'Recall', 'Precision'))
const roc = computed(() => pair(result.value?.roc, 'FPR', 'TPR', colors[2]))
const history = computed(() => base([], [{ type: 'line', data: result.value?.history || [], showSymbol: false, smooth: true }], { xAxis: { type: 'value', name: '已建树数' }, yAxis: { type: 'value', name: '验证 PR-AUC' } }))
const importance = computed(() => { const rows = [...(result.value?.importance || [])].reverse(); return { ...base([], [{ type: 'bar', data: rows.map(r => +(+r.importance).toFixed(5)) }]), grid: { left: 145, right: 30, top: 18, bottom: 25 }, xAxis: { type: 'value' }, yAxis: { type: 'category', data: rows.map(r => r.feature.replace('numeric__', '').replace('categorical__', '')), axisLabel: { width: 130, overflow: 'truncate' } } } })
const clusterPlot = computed(() => { const rows = result.value?.groups || []; return base(rows.map(r => r.cluster), [{ name: '验证笔数', type: 'bar', data: rows.map(r => r.count) }, { name: '事后欺诈率 %', type: 'line', yAxisIndex: 1, data: rows.map(r => r.fraud_rate == null ? null : +(r.fraud_rate * 100).toFixed(2)) }], { legend: { top: 0 }, yAxis: [{ type: 'value', name: '笔数' }, { type: 'value', name: '欺诈率 %' }] }) })
const associationPlot = computed(() => ({ color: [colors[1]], tooltip: { trigger: 'item', formatter: item => item.data[3] + '<br>验证置信度 ' + pct(item.data[0]) + '<br>提升度 ' + score(item.data[1]) }, xAxis: { type: 'value', name: '验证置信度' }, yAxis: { type: 'value', name: '验证提升度' }, series: [{ type: 'scatter', symbolSize: row => Math.max(7, Math.min(24, Math.sqrt(row[2]) / 2)), data: (result.value?.rules || []).map(r => [+r.validation_confidence, +r.validation_lift, +r.validation_antecedent_count, r.antecedent]) }] }))
const scatter = computed(() => ({ color: colors, tooltip: { trigger: 'item' }, xAxis: { type: 'value', name: 'log 金额' }, yAxis: { type: 'value', name: 'log C1' }, series: Array.from({ length: result.value?.config?.params?.n_clusters || 0 }, (_, i) => ({ type: 'scatter', name: '簇 ' + i, symbolSize: 5, data: (result.value?.scatter || []).filter(r => r[2] === i).map(r => r.slice(0, 2)) })) }))
const compare = computed(() => { const rows = (data.value?.classifiers || []).filter(r => r.split === 'validation'); return { color: [colors[0], colors[1]], tooltip: { trigger: 'axis', axisPointer: { type: 'shadow' } }, legend: { top: 0, itemWidth: 10, textStyle: { fontSize: 10 } }, grid: { left: 76, right: 16, top: 34, bottom: 23 }, xAxis: { type: 'value', min: 0, max: 1, axisLabel: { fontSize: 10 }, splitLine: { lineStyle: { color: '#edf0f7' } } }, yAxis: { type: 'category', data: rows.map(r => modelNames[r.model]), axisLabel: { interval: 0, fontSize: 10, color: '#56627f' } }, series: [{ name: 'ROC-AUC', type: 'bar', barMaxWidth: 12, data: rows.map(r => +r.roc_auc) }, { name: 'F1', type: 'bar', barMaxWidth: 12, data: rows.map(r => +r.f1) }] } })
const kPlot = computed(() => { const rows = data.value?.cluster_selection || []; return base(rows.map(r => r.k), [{ type: 'bar', data: rows.map(r => +(+r.silhouette_train_sample).toFixed(4)) }]) })
const storedClusters = computed(() => { const rows = data.value?.cluster_profile || []; const ids = [...new Set(rows.map(r => +r.cluster))].sort((a, b) => a - b); return base(ids, ['validation', 'test'].map(split => ({ name: split === 'validation' ? '验证' : '测试', type: 'bar', data: ids.map(id => { const row = rows.find(r => r.split === split && +r.cluster === id); return row ? +(row.fraud_rate * 100).toFixed(2) : null }) })), { legend: { top: 0 } }) })
const rulePlot = computed(() => ({ color: [colors[1]], tooltip: { trigger: 'item' }, xAxis: { type: 'value', name: '验证置信度' }, yAxis: { type: 'value', name: '验证提升度' }, series: [{ type: 'scatter', symbolSize: row => Math.max(7, Math.min(24, Math.sqrt(row[2]) / 2)), data: rules.value.map(r => [+r.validation_confidence, +r.validation_lift, +r.validation_antecedent_count, r.antecedent]) }] }))
</script>

<template>
  <div class="app-shell">
    <aside class="sidebar">
      <div class="brand"><span class="brand-icon"><el-icon><Histogram /></el-icon></span>数据挖掘平台</div>
      <nav aria-label="主导航">
        <button :class="['nav-item', { selected: section === 'train' }]" @click="section = 'train'"><el-icon><VideoPlay /></el-icon>模型训练</button>
        <button :class="['nav-item', { selected: section === 'data' }]" @click="section = 'data'"><el-icon><DataAnalysis /></el-icon>数据分析</button>
        <button :class="['nav-item', { selected: section === 'mining' }]" @click="section = 'mining'"><el-icon><TrendCharts /></el-icon>聚类与规则</button>
      </nav>
      <div class="side-foot">IEEE-CIS Fraud Detection<br>590,540 条带标签交易</div>
    </aside>
    <div class="main-shell">
      <header class="topbar"><div class="page-title"><span class="title-icon"><el-icon><Histogram /></el-icon></span><div><h1>模型训练与分析</h1><p>探索数据分布，调整参数配置，训练模型并查看评估结果</p></div></div><span class="header-avatar" aria-label="本地实验平台"><el-icon><UserFilled /></el-icon></span></header>
      <main>
        <el-alert v-if="error" :title="error" type="error" show-icon :closable="false" />
        <el-skeleton v-else-if="!data" :rows="9" animated />
        <template v-else-if="section === 'train'">
          <div class="hero-grid">
            <section class="panel overview-panel"><div class="panel-heading"><h2><el-icon><Histogram /></el-icon>数据分布概览 <small>当前所选 {{ size }}% 建模池</small></h2><el-button text type="primary" :icon="Refresh" :loading="distributionLoading" @click="loadDistribution">刷新</el-button></div>
              <div class="overview-body">
                <div class="donut-block"><ChartView v-if="distribution" :option="fraudPie" label="所选交易的正常与欺诈占比" /><div v-else class="chart-loading">读取数据中…</div><div v-if="distribution" class="donut-label"><strong>{{ pct(1 - distribution.fraud_rate) }}</strong><span>正常占比</span></div></div>
                <div class="overview-stats"><div><i class="legend-dot normal"></i><span>正常交易</span><strong>{{ number(distribution?.rows - distribution?.fraud_count) }}</strong></div><div><i class="legend-dot fraud"></i><span>欺诈交易</span><strong>{{ number(distribution?.fraud_count) }}</strong></div><p>所选 {{ number(distribution?.rows) }} 条 · 欺诈率 {{ pct(distribution?.fraud_rate) }}</p></div>
                <div class="overview-trend"><h3>所选交易的真实特征分布</h3><ChartView v-if="distribution" :option="previewDistribution" label="所选交易的金额和 C1 对数分布" /><div v-else class="chart-loading">正在读取真实交易样本…</div></div>
              </div>
            </section>
            <section class="panel preview-panel"><div class="panel-heading"><h2><el-icon><Operation /></el-icon>参数调控（可视化预览）</h2><el-tooltip content="取实际交易样本，预览聚类在二维 PCA 空间中的分组；不改变正式模型。"><span class="info-mark">?</span></el-tooltip></div>
              <div class="preview-body"><div class="preview-controls">
                <div class="preview-row"><div class="param-label"><span>聚类数 K</span><el-input-number v-model="previewK" :min="2" :max="15" :step="1" size="small" controls-position="right" /></div><el-slider v-model="previewK" :min="2" :max="15" :step="1" :show-tooltip="false" /></div>
                <div class="preview-row"><div class="param-label"><span>最大迭代次数</span><el-input-number v-model="previewIterations" :min="20" :max="200" :step="10" size="small" controls-position="right" /></div><el-slider v-model="previewIterations" :min="20" :max="200" :step="10" :show-tooltip="false" /></div>
                <div class="preview-note">参数变化后自动更新 · 实际交易抽样 {{ number(preview?.rows || 1200) }} 条</div>
              </div><div class="preview-plot"><ChartView v-if="preview" :option="previewScatter" label="实际交易样本的聚类 PCA 散点" /><div v-else class="chart-loading">预览计算中…</div><el-button size="small" :icon="Refresh" :loading="previewLoading" @click="updatePreview">更新预览</el-button></div></div>
            </section>
          </div>
          <div class="work-grid">
            <section class="panel configuration"><div class="panel-heading"><h2><el-icon><Operation /></el-icon>训练配置</h2><span class="subtle">参数随模型切换</span></div>
              <div class="form-grid"><label><span>数据集大小</span><el-select v-model="size" :disabled="active"><el-option v-for="pctValue in [10, 30, 50, 70, 100]" :key="pctValue" :value="pctValue" :label="pctValue + '% · 约 ' + number(Math.floor(590540 * .85 * pctValue / 100)) + ' 条'" /></el-select></label><label><span>选择模型</span><el-select v-model="model" :disabled="active"><el-option v-for="(label, key) in modelNames" :key="key" :value="key" :label="label" /></el-select></label></div>
              <p class="split-note">占前 85% 建模池的 {{ size }}%；所选时间段约按 70:15 分为训练与验证。最后 15% 独立测试集始终锁定。</p>
              <div class="param-grid"><div v-for="item in spec[model]" :key="item[0]" class="param-row"><div class="param-label"><span>{{ item[1] }}</span><el-input-number v-model="params[item[0]]" :min="item[2]" :max="item[3]" :step="item[4]" :disabled="active" size="small" controls-position="right" /></div><el-slider v-model="params[item[0]]" :min="item[2]" :max="item[3]" :step="item[4]" :disabled="active" :show-tooltip="false" /></div></div>
              <div class="config-bottom"><span>参数设置完成后，在右侧训练状态卡片中启动任务。</span></div>
            </section>
            <section class="panel progress-panel"><div class="panel-heading"><h2><el-icon><TrendCharts /></el-icon>训练状态</h2><el-tag :type="active ? 'warning' : job?.status === 'completed' ? 'success' : 'info'" effect="plain">{{ active ? '运行中' : job?.status === 'completed' ? '已完成' : job?.status === 'cancelled' ? '已停止' : '待训练' }}</el-tag></div>
              <div class="progress-inner"><div class="progress-hero"><span class="progress-glyph"><el-icon><TrendCharts /></el-icon></span><div><strong>{{ job?.stage || '等待启动训练' }}</strong><span>{{ job?.unit || '选择模型与参数后开始' }}</span></div></div><el-progress :percentage="job?.progress || 0" :stroke-width="9" :show-text="false" color="#6554ef" />
                <div class="progress-facts"><div><small>当前阶段</small><strong>{{ job?.progress || 0 }}%</strong></div><div><small>预计剩余</small><strong>{{ job?.eta_seconds == null ? '估计中' : job.eta_seconds + ' 秒' }}</strong></div><div><small>数据规模</small><strong>{{ job?.config?.sample_pct || size }}%</strong></div></div>
                <div class="progress-end"><el-button v-if="active" :icon="VideoPause" type="danger" @click="stop">停止训练</el-button><el-button v-else type="primary" :icon="VideoPlay" @click="train">开始训练</el-button><span v-if="result">耗时 {{ result.seconds }} 秒 · 验证 {{ number(result.validation_rows) }} 条</span><span v-else>一次运行一个任务</span></div>
                <div v-if="job?.logs?.length" class="logs"><div v-for="(line, i) in job.logs.slice(-3)" :key="i">{{ line }}</div></div></div>
            </section>
          </div>
          <section class="panel result-panel"><div class="panel-heading"><h2><el-icon><DataAnalysis /></el-icon>训练结果分析</h2><span class="subtle">{{ result ? '当前结果：' + modelNames[result.config.model] + ' · ' + result.config.sample_pct + '% 数据池 · 验证段' : '交互训练仅报告验证指标' }}</span></div>
            <el-tabs v-model="tab"><el-tab-pane label="指标趋势" name="score">
              <template v-if="result?.metrics"><div class="dashboard-result-grid">
                  <div class="result-block"><h3>{{ ['xgboost', 'random_forest'].includes(result.config.model) ? '当前模型验证趋势' : '已有模型时间验证趋势' }}</h3><ChartView :option="['xgboost', 'random_forest'].includes(result.config.model) ? history : historicalTrend" label="真实验证 PR-AUC 趋势" /></div>
                  <div class="result-block result-summary"><h3>最终评估结果 <small>本次验证集</small></h3><div class="summary-tiles"><div v-for="item in [['PR-AUC', metrics.pr_auc], ['ROC-AUC', metrics.roc_auc], ['F1', metrics.f1]]" :key="item[0]" class="metric-tile"><span>{{ item[0] }}</span><strong>{{ score(item[1]) }}</strong></div></div><div class="summary-details"><span>训练 {{ number(result.train_rows) }} 条</span><span>验证 {{ number(result.validation_rows) }} 条</span><span>Precision {{ score(metrics.precision) }} · Recall {{ score(metrics.recall) }}</span><span>训练耗时 {{ result.seconds }} 秒</span></div></div>
                  <div class="result-block"><h3>已有模型性能对比 <small>同一历史验证集</small></h3><ChartView :option="compare" label="四种模型历史验证 ROC-AUC 和 F1 对比" /></div>
                </div>
                <div class="threshold-control"><strong>分类阈值 {{ Number(threshold).toFixed(3) }}</strong><el-slider v-model="threshold" :min="0" :max="1" :step="0.005" @change="changeThreshold" /><small>阈值变化只重算 Precision、Recall、F1 和混淆矩阵；PR-AUC/ROC-AUC 不变。</small></div>
                <div class="chart-grid"><div><h3>Precision–Recall 曲线</h3><ChartView :option="pr" label="验证集 PR 曲线" /></div><div><h3>ROC 曲线</h3><ChartView :option="roc" label="验证集 ROC 曲线" /></div></div>
                <div class="matrix-section"><div><h3>验证集混淆矩阵</h3><p>行是真实类别，列是预测类别。</p></div><div class="matrix"><span></span><span>预测正常</span><span>预测欺诈</span><span>真实正常</span><strong>TN {{ number(metrics.tn) }}</strong><strong>FP {{ number(metrics.fp) }}</strong><span>真实欺诈</span><strong>FN {{ number(metrics.fn) }}</strong><strong>TP {{ number(metrics.tp) }}</strong></div></div>
              </template>
              <template v-else-if="result?.groups"><div class="metric-grid three"><div class="metric-tile"><span>训练样本轮廓系数</span><strong>{{ score(result.silhouette_train_sample) }}</strong></div><div class="metric-tile"><span>训练惯性</span><strong>{{ number(result.inertia) }}</strong></div><div class="metric-tile"><span>实际迭代</span><strong>{{ result.iterations }}</strong></div></div><div class="chart-grid"><div><h3>簇规模与事后欺诈率</h3><ChartView :option="clusterPlot" label="聚类验证簇画像" /></div><div><h3>金额与 C1 抽样散点</h3><ChartView :option="scatter" label="金额和 C1 的簇编号抽样" /></div></div><p class="method-note">欺诈标签未参与聚类训练。散点是原始两项特征的抽样，不是模型空间的降维投影。</p></template>
              <template v-else-if="result?.rule_count != null"><div class="metric-grid three"><div class="metric-tile"><span>频繁项集</span><strong>{{ number(result.frequent_itemsets) }}</strong></div><div class="metric-tile"><span>欺诈关联规则</span><strong>{{ number(result.rule_count) }}</strong></div><div class="metric-tile"><span>Apriori / Eclat</span><strong>{{ result.algorithms_agree ? '计数一致' : '不一致' }}</strong></div></div><div class="chart-grid"><div><h3>验证置信度与提升度</h3><ChartView :option="associationPlot" label="本次规则在验证段的表现" /></div><div><h3>规则明细（前 50 条）</h3><el-table :data="result.rules" height="255" size="small" stripe><el-table-column prop="antecedent" label="前件" min-width="180" show-overflow-tooltip /><el-table-column label="验证置信度" width="105"><template #default="scope">{{ pct(scope.row.validation_confidence) }}</template></el-table-column><el-table-column label="验证提升度" width="95"><template #default="scope">{{ score(scope.row.validation_lift) }}</template></el-table-column></el-table></div></div><p class="method-note">训练段发现并筛选规则；验证段仅评价固定规则。规则是统计关联，不是分类器的 PR-AUC。</p></template>
              <div v-else class="dashboard-result-grid"><div class="result-block"><h3>时间验证指标趋势 <small>XGBoost</small></h3><ChartView :option="historicalTrend" label="已有 XGBoost 三个时间折的 PR-AUC 趋势" /></div><div class="result-block result-summary"><h3>已有最终模型结果 <small>独立测试集</small></h3><div class="summary-tiles"><div v-for="item in [['PR-AUC', data.temporal.test_result.pr_auc], ['ROC-AUC', data.temporal.test_result.roc_auc], ['F1', data.temporal.test_result.f1]]" :key="item[0]" class="metric-tile"><span>{{ item[0] }}</span><strong>{{ score(item[1]) }}</strong></div></div><div class="summary-details"><span>训练 {{ number(data.temporal.final_train_rows) }} 条</span><span>测试 {{ number(data.temporal.final_test_rows) }} 条</span><span>模型 XGBoost · 深度 8</span><span>学习率 0.04 · 651 棵树</span></div></div><div class="result-block"><h3>已有模型性能对比 <small>同一历史验证集</small></h3><ChartView :option="compare" label="四种分类模型历史验证指标对比" /></div></div>
            </el-tab-pane>
            <el-tab-pane label="模型特征" name="feature"><template v-if="result?.metrics"><div class="chart-grid"><div><h3>{{ ['xgboost', 'random_forest'].includes(result.config.model) ? '已建树数与验证 PR-AUC' : '实际拟合信息' }}</h3><ChartView v-if="['xgboost', 'random_forest'].includes(result.config.model)" :option="history" label="建树数与验证 PR-AUC" /><div v-else class="model-detail"><p v-if="result.tree_depth">树深 {{ result.tree_depth }}，叶节点 {{ result.leaf_count }} 个。</p><p v-else>求解器实际迭代 {{ result.solver_iterations }} 次。{{ result.converged ? '已在设定迭代内结束。' : '已达到最大迭代次数，可能尚未收敛。' }}</p><p>此模型没有可获取的逐轮验证指标，不使用虚构的 Epoch 曲线。</p></div></div><div><h3>{{ result.config.model === 'logistic_regression' ? '绝对系数 Top 15' : '特征重要性 Top 15' }}</h3><ChartView :option="importance" label="模型特征重要性" /></div></div></template><el-empty v-else description="该页展示分类模型的特征图；聚类和规则图见指标趋势页" /></el-tab-pane>
            <el-tab-pane label="已有模型对比" name="compare"><div class="chart-grid"><div><h3>四种分类器的历史验证结果</h3><ChartView :option="compare" label="四种分类器的历史 ROC-AUC 与 F1" /></div><div class="prior-result"><h3>时间前推验证的最终模型</h3><strong>{{ score(data.temporal.test_result.roc_auc) }}</strong><span>独立测试 ROC-AUC</span><p>XGBoost · 深度 8 · 学习率 0.04 · 651 棵树</p><p>训练 {{ number(data.temporal.final_train_rows) }} 条，测试 {{ number(data.temporal.final_test_rows) }} 条。本界面的参数实验只看验证段。</p></div></div><p class="method-note">上图属于历史实验；当前下拉框选择不同数据量时，时间段和欺诈率可能不同，指标不能直接作为同数据条件下的优劣比较。</p></el-tab-pane></el-tabs>
          </section>
        </template>
        <template v-else-if="section === 'data'">
          <div class="section-intro"><h2>数据分布与特征关系</h2><p>基于全部带标签交易的描述性统计。相对周不是实际日历日期。</p></div>
          <div class="stats-strip"><div><span>交易记录</span><strong>{{ number(data.profile.total_transactions) }}</strong></div><div><span>欺诈占比</span><strong>{{ pct(data.profile.fraud_rate) }}</strong></div><div><span>原始特征</span><strong>{{ number(data.profile.raw_feature_count_including_identity_flag) }}</strong></div><div><span>身份匹配</span><strong>{{ pct(data.profile.identity_match_rate) }}</strong></div></div>
          <div class="data-explorer">
            <section class="panel feature-table-panel"><div class="panel-heading"><h2>逐特征统计表</h2><el-input v-model="featureQuery" clearable placeholder="搜索特征名" class="feature-search" /></div>
              <el-table :data="filteredFeatures" height="365" size="small" stripe highlight-current-row @row-click="row => feature = row.feature">
                <el-table-column prop="feature" label="特征" min-width="105" fixed />
                <el-table-column prop="kind" label="类型" width="85" />
                <el-table-column label="有效值" min-width="95"><template #default="scope">{{ number(scope.row.present_count) }}</template></el-table-column>
                <el-table-column label="缺失率" min-width="85"><template #default="scope">{{ pct(scope.row.missing_rate) }}</template></el-table-column>
                <el-table-column label="非空取值" min-width="85"><template #default="scope">{{ number(scope.row.unique_non_null) }}</template></el-table-column>
                <el-table-column label="中位数 / 常见值" min-width="140"><template #default="scope">{{ scope.row.kind === 'numeric' ? score(scope.row.median) : scope.row.most_common_value }}</template></el-table-column>
              </el-table><p class="method-note">共 {{ filteredFeatures.length }} 个特征；点击行可查看详情。</p>
            </section>
            <section class="panel selected-chart-panel"><div class="panel-heading"><h2>{{ chartNames[dataChart] }}</h2><el-select v-model="dataChart" class="chart-selector"><el-option v-for="(label, key) in chartNames" :key="key" :value="key" :label="label" /></el-select></div>
              <el-select v-if="dataChart === 'category'" v-model="category" class="small-select category-choice"><el-option v-for="name in categories" :key="name" :value="name" :label="name" /></el-select>
              <ChartView :option="{ amount, category: categoryPlot, weekly, missing, correlation }[dataChart]" :label="chartNames[dataChart]" />
              <p class="method-note">{{ dataChart === 'correlation' ? 'Pearson 相关性反映线性关系；悬停可查看共同非空样本数。' : '图表基于全部 590,540 条带标签交易，切换类型可查看其他分布。' }}</p>
            </section>
          </div>
          <section v-if="selectedFeature" class="panel feature-panel"><div class="panel-heading"><h2>所选特征 · {{ selectedFeature.feature }}</h2></div><div class="feature-facts"><div><span>类型</span><strong>{{ selectedFeature.kind }} · {{ selectedFeature.dtype }}</strong></div><div><span>有效值</span><strong>{{ number(selectedFeature.present_count) }}</strong></div><div><span>缺失率</span><strong>{{ pct(selectedFeature.missing_rate) }}</strong></div><div><span>非空取值数</span><strong>{{ number(selectedFeature.unique_non_null) }}</strong></div><div v-if="selectedFeature.kind === 'numeric'"><span>中位数 / P95</span><strong>{{ score(selectedFeature.median) }} / {{ score(selectedFeature.p95) }}</strong></div><div v-else><span>最常见取值</span><strong>{{ selectedFeature.most_common_value }}</strong></div></div></section>
        </template>
        <template v-else>
          <div class="section-intro"><h2>聚类与关联规则</h2><p>模型结果按训练、验证和测试时间段解释。</p></div>
          <div class="chart-grid analytics mining-grid"><section class="panel"><div class="panel-heading"><h2>簇数选择</h2><el-tag effect="plain">最终 K=8</el-tag></div><ChartView :option="kPlot" label="候选 K 的训练样本轮廓系数" /><p class="method-note">候选 K 的训练样本轮廓系数，值越高表示簇分离越清晰。</p></section><section class="panel"><div class="panel-heading"><h2>聚类散点图</h2><span class="subtle">PCA 投影</span></div><ChartView v-if="preview" :option="previewScatter" label="交易样本聚类 PCA 散点图" /><div v-else class="chart-loading">正在计算聚类散点…</div><p class="method-note">实际交易样本经 PCA 降到二维；颜色表示当前 K 的聚类编号。</p></section><section class="panel"><div class="panel-heading"><h2>后续时间段簇画像</h2><span class="subtle">验证 / 测试</span></div><ChartView :option="storedClusters" label="验证和测试簇的欺诈率" /><p class="method-note">按固定聚类模型统计后续时间段各簇的实际欺诈率，单位为 %。</p></section></div>
          <section class="panel cluster-table-panel"><div class="panel-heading"><h2>簇画像明细</h2><span class="subtle">欺诈标签仅用于事后解释</span></div><el-table :data="data.cluster_profile" height="240" size="small" stripe><el-table-column prop="split" label="时间段" width="85"><template #default="scope">{{ scope.row.split === 'validation' ? '验证' : '测试' }}</template></el-table-column><el-table-column prop="cluster" label="簇" width="65" /><el-table-column label="交易笔数" min-width="105"><template #default="scope">{{ number(scope.row.transactions) }}</template></el-table-column><el-table-column label="欺诈笔数" min-width="105"><template #default="scope">{{ number(scope.row.frauds) }}</template></el-table-column><el-table-column label="欺诈率" min-width="95"><template #default="scope">{{ pct(scope.row.fraud_rate) }}</template></el-table-column><el-table-column label="金额中位数" min-width="110"><template #default="scope">{{ score(scope.row.median_amount) }}</template></el-table-column><el-table-column label="身份匹配率" min-width="110"><template #default="scope">{{ pct(scope.row.identity_rate) }}</template></el-table-column></el-table></section>
          <section class="panel rule-panel"><div class="panel-heading"><h2>欺诈关联规则</h2><span class="subtle">Apriori 与 Eclat 计数一致 · 原始 {{ number(data.association.constrained_fraud_rules) }} 条</span></div>
            <div class="rule-controls"><label>训练支持度 ≥ <el-input-number v-model="support" :min="0.001" :max="0.02" :step="0.001" :precision="3" size="small" /></label><label>训练置信度 ≥ <el-input-number v-model="confidence" :min="0.06" :max="0.5" :step="0.01" :precision="2" size="small" /></label><label>训练提升度 ≥ <el-input-number v-model="lift" :min="1.5" :max="10" :step="0.1" :precision="1" size="small" /></label><span>显示 {{ rules.length }} 条</span></div><p class="method-note">这里只筛选已挖掘规则；降低原始挖掘门槛需要重新运行挖掘。</p>
            <div class="chart-grid"><div><h3>验证置信度与提升度</h3><ChartView :option="rulePlot" label="规则验证置信度与提升度" /></div><div><h3>规则明细</h3><el-table :data="rules.slice(0, 20)" height="320" size="small" stripe><el-table-column prop="antecedent" label="前件" min-width="190" show-overflow-tooltip /><el-table-column label="验证置信度" width="105"><template #default="scope">{{ pct(scope.row.validation_confidence) }}</template></el-table-column><el-table-column label="测试提升度" width="95"><template #default="scope">{{ score(scope.row.test_lift) }}</template></el-table-column></el-table></div></div>
          </section>
        </template>
      </main>
    </div>
  </div>
</template>
