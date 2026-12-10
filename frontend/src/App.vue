<template>
  <div class="app">
    <header class="header">
      <div class="brand">
        <h1>FinRisk · 互联网信贷智能风险定价系统</h1>
        <p>机器学习违约概率预测 · 预期信用损失量化 · 分期现金流风险定价</p>
      </div>
      <div class="badge">机器学习模型 + 概率校准 + 金融定价</div>
    </header>

    <div class="layout">
      <!-- 左：贷款申请信息 -->
      <section class="panel">
        <div class="panel-head">
          <h2>贷款申请信息</h2>
          <span>金额单位：美元</span>
        </div>
        <div class="form-body">
          <template v-for="section in sections" :key="section.title">
            <div class="section-title">{{ section.title }}</div>
            <div class="grid-2">
              <div class="field" v-for="field in section.fields" :key="field.key">
                <label :for="field.key">{{ field.label }}</label>
                <select
                  v-if="field.type === 'select'"
                  :id="field.key"
                  v-model="form[field.key]"
                >
                  <option v-for="option in options[field.optionKey] || []" :key="option" :value="option">
                    {{ optionLabel(option) }}
                  </option>
                </select>
                <input
                  v-else
                  :id="field.key"
                  type="number"
                  v-model.number="form[field.key]"
                  :min="field.min"
                  :max="field.max"
                  :step="field.step || 1"
                  :class="{ invalid: invalidFields.includes(field.key) }"
                />
                <span class="hint">{{ field.hint }}</span>
              </div>
            </div>
          </template>

          <div class="actions">
            <button class="primary" :disabled="loading" @click="submit">
              {{ loading ? '模型计算中…' : '模拟贷款利率' }}
            </button>
            <button class="ghost" :disabled="loading" @click="resetForm">恢复示例值</button>
          </div>
          <div v-if="errorMessage" class="alert">{{ errorMessage }}</div>
        </div>
      </section>

      <!-- 右：模拟定价结果 -->
      <section class="panel result-panel">
        <div class="panel-head" style="padding-left: 0; padding-right: 0; margin-top: -4px">
          <h2>模拟定价结果</h2>
          <span v-if="result">模型：{{ result.model.name }}｜校准：{{ result.model.calibration }}</span>
        </div>

        <div v-if="!result && !errorMessage" class="placeholder">
          <strong>等待输入</strong>
          <span>填写左侧贷款申请信息后，点击“模拟贷款利率”</span>
          <span class="mono">POST /api/pricing/predict</span>
        </div>

        <template v-if="result">
          <div class="metric-main">
            <div class="label">模拟年化贷款利率</div>
            <div v-if="result.annual_rate !== null" class="value">
              {{ percent(result.annual_rate, 2) }}
            </div>
            <div v-else class="value warning">无法在模拟利率区间内完成定价</div>
            <div class="sub">
              {{ result.message }}
              <span v-if="result.annual_rate !== null">
                · 月利率 {{ percent(result.annual_rate / 12, 4) }}
              </span>
            </div>
          </div>

          <div class="metric-grid">
            <div class="metric">
              <div class="label">预测违约概率 PD（全生命周期）</div>
              <div class="value">{{ percent(result.pd, 2) }}</div>
            </div>
            <div class="metric">
              <div class="label">风险等级</div>
              <div class="value">
                <span class="risk-tag" :class="riskClass(result.risk_band)">{{ result.risk_band }}风险</span>
              </div>
            </div>
            <div class="metric">
              <div class="label">预期信用损失 EL = PD × LGD × EAD</div>
              <div class="value">{{ money(result.expected_loss) }}</div>
            </div>
            <div class="metric">
              <div class="label">预计每月还款金额</div>
              <div class="value">
                {{ result.monthly_payment !== null ? money(result.monthly_payment) : '—' }}
              </div>
            </div>
            <div class="metric">
              <div class="label">贷款期限</div>
              <div class="value">{{ result.term_months }} <small>个月</small></div>
            </div>
            <div class="metric">
              <div class="label">折算年化违约概率（1 年期口径）</div>
              <div class="value">{{ percent(result.annual_default_probability, 2) }}</div>
            </div>
          </div>

          <div class="assumptions">
            <h3>本次定价采用的主要假设</h3>
            <ul>
              <li>资金成本率 cf：{{ percent(result.assumptions.funding_cost_annual, 2) }}（同时作为现金流折现率）</li>
              <li>运营成本率 co：{{ percent(result.assumptions.operating_cost_rate, 2) }}（按本金一次性计提）</li>
              <li>目标利润率 m：{{ percent(result.assumptions.target_profit_rate, 2) }}</li>
              <li>违约损失率 LGD：{{ percent(result.assumptions.lgd, 2) }}（{{ result.term_months }} 期历史回收估计）</li>
              <li>违约时点假设：{{ result.assumptions.hazard_assumption }}，月度风险率 {{ percent(result.monthly_hazard, 3) }}</li>
              <li>定价区间：{{ percent(result.assumptions.rate_bounds[0], 1) }} – {{ percent(result.assumptions.rate_bounds[1], 0) }}；单期简化模型参考利率 {{ percent(result.single_period_rate, 2) }}</li>
            </ul>
          </div>
        </template>
      </section>
    </div>

    <div class="footnote">
      本系统仅用于互联网金融课程研究与模拟分析，不构成实际贷款报价。模型基于 LendingClub 2007–2015 年已结清贷款训练，
      不使用平台利率、分期金额与信用评级等定价结果字段；模拟利率不等于市场最优利率，且未考虑利率变化对借款人行为的影响。
      测试集 AUC {{ result ? result.model.roc_auc.toFixed(3) : '—' }}、KS {{ result ? result.model.ks.toFixed(3) : '—' }}（模型版本 {{ result ? result.model.version : '—' }}）。
    </div>
  </div>
</template>

<script setup>
import { onMounted, reactive, ref } from 'vue'

const DEFAULTS = {
  annual_inc: 65000,
  loan_amnt: 15000,
  term_months: 36,
  purpose: 'debt_consolidation',
  emp_length: 6,
  home_ownership: 'MORTGAGE',
  verification_status: 'Verified',
  application_type: 'Individual',
  addr_state: 'CA',
  dti: 18.5,
  fico_score: 700,
  revol_util: 48,
  revol_bal: 12000,
  delinq_2yrs: 0,
  inq_last_6mths: 1,
  open_acc: 10,
  total_acc: 24,
  pub_rec: 0,
  pub_rec_bankruptcies: 0,
  tax_liens: 0,
  acc_now_delinq: 0,
  delinq_amnt: 0,
  chargeoff_within_12_mths: 0,
  mths_since_last_delinq: null,
  mths_since_last_record: null,
  credit_history_years: 14
}

const FALLBACK_OPTIONS = {
  term_months: [36, 60],
  purpose: [
    'debt_consolidation', 'credit_card', 'home_improvement', 'other', 'major_purchase',
    'medical', 'small_business', 'car', 'moving', 'vacation', 'house', 'wedding'
  ],
  home_ownership: ['MORTGAGE', 'RENT', 'OWN', 'OTHER', 'ANY', 'NONE'],
  verification_status: ['Verified', 'Source Verified', 'Not Verified'],
  application_type: ['Individual', 'Joint App'],
  addr_state: ['CA', 'NY', 'TX', 'FL', 'IL', 'PA', 'OH', 'GA', 'NC', 'MI', 'NJ', 'VA', 'WA', 'MA', 'AZ']
}

const PURPOSE_LABELS = {
  debt_consolidation: '债务合并',
  credit_card: '信用卡还款',
  home_improvement: '家装',
  other: '其他',
  major_purchase: '大额消费',
  medical: '医疗',
  small_business: '小企业',
  car: '汽车',
  moving: '搬家',
  vacation: '度假',
  house: '购房',
  wedding: '婚礼',
  renewable_energy: '新能源',
  educational: '教育'
}

const sections = [
  {
    title: '贷款申请信息',
    fields: [
      { key: 'loan_amnt', label: '贷款金额', type: 'number', min: 500, max: 40000, step: 100, hint: '500 – 40,000 美元' },
      { key: 'term_months', label: '贷款期限', type: 'select', optionKey: 'term_months', hint: '36 期或 60 期' },
      { key: 'purpose', label: '贷款用途', type: 'select', optionKey: 'purpose', hint: '借款用途影响违约风险' },
      { key: 'addr_state', label: '所在州', type: 'select', optionKey: 'addr_state', hint: '美国州代码' }
    ]
  },
  {
    title: '借款人基本信息',
    fields: [
      { key: 'annual_inc', label: '年收入', type: 'number', min: 1000, max: 10000000, step: 1000, hint: '美元' },
      { key: 'emp_length', label: '就业年限', type: 'number', min: 0, max: 10, step: 1, hint: '0 – 10 年（10 表示 10 年以上）' },
      { key: 'home_ownership', label: '住房情况', type: 'select', optionKey: 'home_ownership', hint: '按揭 / 租赁 / 自有' },
      { key: 'verification_status', label: '收入核验状态', type: 'select', optionKey: 'verification_status', hint: '反映信息不对称程度' },
      { key: 'application_type', label: '申请类型', type: 'select', optionKey: 'application_type', hint: '个人或联合申请' },
      { key: 'credit_history_years', label: '信用历史长度', type: 'number', min: 0, max: 80, step: 1, hint: '最早信用账户至今（年）' }
    ]
  },
  {
    title: '偿债能力与信用评分',
    fields: [
      { key: 'dti', label: '债务收入比 DTI', type: 'number', min: 0, max: 100, step: 0.5, hint: '月债务 / 月收入（%）' },
      { key: 'fico_score', label: 'FICO 信用评分', type: 'number', min: 300, max: 850, step: 5, hint: '300 – 850' },
      { key: 'revol_util', label: '循环额度使用率', type: 'number', min: 0, max: 150, step: 1, hint: '%' },
      { key: 'revol_bal', label: '循环信用余额', type: 'number', min: 0, max: 5000000, step: 500, hint: '美元' }
    ]
  },
  {
    title: '历史信用信息',
    fields: [
      { key: 'delinq_2yrs', label: '2 年内逾期次数', type: 'number', min: 0, max: 50, step: 1, hint: '逾期 30 天以上' },
      { key: 'inq_last_6mths', label: '6 个月内查询次数', type: 'number', min: 0, max: 100, step: 1, hint: '信用查询次数' },
      { key: 'open_acc', label: '未结清账户数', type: 'number', min: 0, max: 100, step: 1, hint: '当前开放账户' },
      { key: 'total_acc', label: '信用账户总数', type: 'number', min: 0, max: 200, step: 1, hint: '历史全部账户' },
      { key: 'pub_rec', label: '公共不良记录数', type: 'number', min: 0, max: 50, step: 1, hint: '破产、税务留置等' },
      { key: 'pub_rec_bankruptcies', label: '破产记录数', type: 'number', min: 0, max: 20, step: 1, hint: '历史破产次数' },
      { key: 'tax_liens', label: '税务留置数量', type: 'number', min: 0, max: 50, step: 1, hint: '' },
      { key: 'acc_now_delinq', label: '当前逾期账户数', type: 'number', min: 0, max: 20, step: 1, hint: '' },
      { key: 'delinq_amnt', label: '逾期金额', type: 'number', min: 0, max: 1000000, step: 100, hint: '美元' },
      { key: 'chargeoff_within_12_mths', label: '12 个月内核销账户数', type: 'number', min: 0, max: 20, step: 1, hint: '' },
      { key: 'mths_since_last_delinq', label: '距上次逾期月数', type: 'number', min: 0, max: 600, step: 1, hint: '无逾期记录请留空' },
      { key: 'mths_since_last_record', label: '距上次公共记录月数', type: 'number', min: 0, max: 600, step: 1, hint: '无记录请留空' }
    ]
  }
]

const form = reactive({ ...DEFAULTS })
const options = reactive({ ...FALLBACK_OPTIONS })
const result = ref(null)
const loading = ref(false)
const errorMessage = ref('')
const invalidFields = ref([])

onMounted(async () => {
  try {
    const response = await fetch('/form_options.json')
    if (!response.ok) return
    const data = await response.json()
    Object.keys(FALLBACK_OPTIONS).forEach((key) => {
      if (Array.isArray(data[key]) && data[key].length) {
        options[key] = key === 'term_months' ? data[key].map(Number) : data[key]
      }
    })
  } catch (error) {
    /* 保留内置选项 */
  }
})

function optionLabel(option) {
  if (typeof option === 'number') return `${option} 个月`
  if (PURPOSE_LABELS[option]) return `${PURPOSE_LABELS[option]}（${option}）`
  return option
}

function percent(value, digits = 2) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—'
  return `${(Number(value) * 100).toFixed(digits)}%`
}

function money(value) {
  if (value === null || value === undefined || Number.isNaN(Number(value))) return '—'
  return `$${Number(value).toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 })}`
}

function riskClass(band) {
  if (band === '低') return 'low'
  if (band === '高') return 'high'
  return 'mid'
}

function resetForm() {
  Object.assign(form, DEFAULTS)
  result.value = null
  errorMessage.value = ''
  invalidFields.value = []
}

function validate() {
  const invalid = []
  sections.forEach((section) => {
    section.fields.forEach((field) => {
      if (field.type !== 'number') return
      const value = form[field.key]
      const optional = field.key === 'mths_since_last_delinq' || field.key === 'mths_since_last_record'
      if (value === '' || value === null || value === undefined) {
        if (!optional) invalid.push(field.key)
        return
      }
      const numeric = Number(value)
      if (!Number.isFinite(numeric) || numeric < field.min || numeric > field.max) invalid.push(field.key)
    })
  })
  invalidFields.value = invalid
  return invalid.length === 0
}

function buildPayload() {
  const payload = {}
  Object.keys(DEFAULTS).forEach((key) => {
    const value = form[key]
    payload[key] = value === '' ? null : value
  })
  payload.term_months = Number(payload.term_months)
  ;['mths_since_last_delinq', 'mths_since_last_record'].forEach((key) => {
    payload[key] = payload[key] === null || payload[key] === undefined ? null : Number(payload[key])
  })
  ;[
    'annual_inc', 'loan_amnt', 'emp_length', 'dti', 'fico_score', 'revol_util', 'revol_bal',
    'delinq_2yrs', 'inq_last_6mths', 'open_acc', 'total_acc', 'pub_rec', 'pub_rec_bankruptcies',
    'tax_liens', 'acc_now_delinq', 'delinq_amnt', 'chargeoff_within_12_mths'
  ].forEach((key) => {
    payload[key] = Number(payload[key])
  })
  payload.credit_history_years = Number(payload.credit_history_years)
  return payload
}

async function submit() {
  errorMessage.value = ''
  if (!validate()) {
    errorMessage.value = '请检查输入：存在缺失或超出范围的字段（已用红色标注）。'
    return
  }
  loading.value = true
  try {
    const response = await fetch('/api/pricing/predict', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(buildPayload())
    })
    if (!response.ok) {
      let detail = `请求失败（HTTP ${response.status}）`
      try {
        const body = await response.json()
        if (body.detail) {
          detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
        }
      } catch (error) {
        /* ignore */
      }
      throw new Error(detail)
    }
    result.value = await response.json()
  } catch (error) {
    result.value = null
    errorMessage.value = `定价服务调用失败：${error.message}`
  } finally {
    loading.value = false
  }
}
</script>



