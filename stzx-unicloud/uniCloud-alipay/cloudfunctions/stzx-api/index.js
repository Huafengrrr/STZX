'use strict'

const crypto = require('crypto')
const db = uniCloud.database()
const command = db.command

const TABLES = {
  users: 'stzx-users',
  devices: 'stzx-devices',
  bindings: 'stzx-device-bindings',
  latest: 'stzx-device-latest',
  history: 'stzx-location-history',
  alerts: 'stzx-alerts'
}

const USER_TOKEN_TTL_MS = 7 * 24 * 60 * 60 * 1000
const PAIRING_TTL_MS = 10 * 60 * 1000
const RECOVERY_TTL_MS = 10 * 60 * 1000
const MAX_RECOVERY_ATTEMPTS = 5
const MAX_HISTORY_POINTS = 2000
const PASSWORD_ITERATIONS = 120000
const LEGACY_AUTH = false
const DEEPSEEK_API_URL = 'https://api.deepseek.com/chat/completions'
const DEEPSEEK_MODEL = 'deepseek-flash'
const DEEPSEEK_TIMEOUT_MS = 25000
const MAX_VISION_PROMPT_LENGTH = 200
const MAX_VISION_IMAGE_BYTES = 3 * 1024 * 1024
const MAX_VISION_IMAGE_BASE64_LENGTH = 4 * 1024 * 1024

function authSecret() {
  const value = process.env.STZX_AUTH_SECRET || ''
  if (value.length < 32) throw new Error('STZX_AUTH_SECRET must contain at least 32 characters')
  return value
}

function response(success, msg, data = {}) {
  return { success, msg, ...data }
}

function normalizeHeaders(headers = {}) {
  return Object.fromEntries(Object.entries(headers).map(([key, value]) => [key.toLowerCase(), value]))
}

function parseRequest(event = {}) {
  const query = event.queryStringParameters || {}
  let body = event.body

  if (event.isBase64Encoded && typeof body === 'string') {
    body = Buffer.from(body, 'base64').toString('utf8')
  }
  if (typeof body === 'string' && body.trim()) {
    try {
      body = JSON.parse(body)
    } catch (_) {
      throw new Error('Request body must be valid JSON')
    }
  }

  const directCall = event.action ? event : {}
  return {
    params: { ...query, ...(body && typeof body === 'object' ? body : {}), ...directCall },
    headers: normalizeHeaders(event.headers),
    method: event.httpMethod || 'CALL'
  }
}

function bearerToken(headers) {
  const value = headers.authorization || ''
  return value.startsWith('Bearer ') ? value.slice(7).trim() : ''
}

function base64Url(input) {
  return Buffer.from(input).toString('base64url')
}

function hmac(value) {
  return crypto.createHmac('sha256', authSecret()).update(value).digest('base64url')
}

function sha256(value) {
  return crypto.createHash('sha256').update(value).digest('hex')
}

function safeEqual(left, right) {
  const a = Buffer.from(left || '')
  const b = Buffer.from(right || '')
  return a.length === b.length && crypto.timingSafeEqual(a, b)
}

function signUserToken(userId) {
  const payload = base64Url(JSON.stringify({ typ: 'user', sub: userId, exp: Date.now() + USER_TOKEN_TTL_MS }))
  return `${payload}.${hmac(payload)}`
}

function verifyUserToken(token) {
  const [payload, signature] = String(token || '').split('.')
  if (!payload || !signature || !safeEqual(signature, hmac(payload))) return null

  try {
    const data = JSON.parse(Buffer.from(payload, 'base64url').toString('utf8'))
    return data.typ === 'user' && data.sub && data.exp > Date.now() ? data : null
  } catch (_) {
    return null
  }
}

function hashPassword(password, salt = crypto.randomBytes(16).toString('hex')) {
  const hash = crypto.pbkdf2Sync(password, salt, PASSWORD_ITERATIONS, 32, 'sha256').toString('hex')
  return { salt, hash }
}

function verifyPassword(password, salt, expectedHash) {
  return safeEqual(hashPassword(password, salt).hash, expectedHash)
}

function validPhone(phone) {
  return /^1[3-9]\d{9}$/.test(String(phone || ''))
}

function validDeviceId(deviceId) {
  return /^[A-Za-z0-9_-]{8,128}$/.test(String(deviceId || ''))
}

function validCoordinate(latitude, longitude) {
  return Number.isFinite(latitude) && Number.isFinite(longitude) &&
    latitude >= -90 && latitude <= 90 && longitude >= -180 && longitude <= 180 &&
    !(latitude === 0 && longitude === 0)
}

async function findOne(table, where) {
  const result = await db.collection(table).where(where).limit(1).get()
  return result.data && result.data.length ? result.data[0] : null
}

function docData(result) {
  if (!result || !result.data) return null
  return Array.isArray(result.data) ? result.data[0] || null : result.data
}

async function requireUser(request) {
  const payload = verifyUserToken(bearerToken(request.headers))
  if (payload) {
    const user = docData(await db.collection(TABLES.users).doc(payload.sub).get())
    if (user && user.status === 'active') return user
  }
  throw new Error('USER_AUTH_REQUIRED')
}

async function requireDevice(request, params) {
  const deviceId = String(params.deviceId || '')
  if (!validDeviceId(deviceId)) throw new Error('INVALID_DEVICE_ID')

  const device = await findOne(TABLES.devices, { device_id: deviceId })
  if (!device) throw new Error('DEVICE_NOT_FOUND')

  const token = bearerToken(request.headers)
  if (token && safeEqual(sha256(token), device.device_token_hash)) return device
  throw new Error('DEVICE_AUTH_REQUIRED')
}

async function ensureBound(user, deviceId) {
  const binding = await findOne(TABLES.bindings, { user_id: user._id, device_id: deviceId })
  if (!binding) throw new Error('DEVICE_ACCESS_DENIED')
}

async function register(params) {
  const phone = String(params.phone || '').trim()
  const password = String(params.password || '')
  if (!validPhone(phone)) return response(false, '请输入正确的11位手机号')
  if (password.length < 6 || password.length > 64) return response(false, '密码长度必须为6到64位')
  if (await findOne(TABLES.users, { phone })) return response(false, '手机号已注册')

  const passwordData = hashPassword(password)
  try {
    await db.collection(TABLES.users).add({
      phone,
      password_salt: passwordData.salt,
      password_hash: passwordData.hash,
      status: 'active',
      failed_login_count: 0,
      locked_until: 0,
      created_at: Date.now()
    })
    return response(true, '注册成功')
  } catch (error) {
    if (await findOne(TABLES.users, { phone })) return response(false, '手机号已注册')
    throw error
  }
}

async function login(params) {
  const phone = String(params.phone || '').trim()
  const password = String(params.password || '')
  const user = await findOne(TABLES.users, { phone })
  if (!user) return response(false, '手机号或密码错误')
  if (user.status !== 'active') return response(false, '账号不可用')
  if ((user.locked_until || 0) > Date.now()) return response(false, '登录失败次数过多，请稍后再试')

  if (!verifyPassword(password, user.password_salt, user.password_hash)) {
    const failedCount = (user.failed_login_count || 0) + 1
    await db.collection(TABLES.users).doc(user._id).update({
      failed_login_count: failedCount >= 5 ? 0 : failedCount,
      locked_until: failedCount >= 5 ? Date.now() + 15 * 60 * 1000 : 0
    })
    return response(false, '手机号或密码错误')
  }

  await db.collection(TABLES.users).doc(user._id).update({ failed_login_count: 0, locked_until: 0 })
  const bindings = await db.collection(TABLES.bindings).where({ user_id: user._id }).get()
  const deviceIds = (bindings.data || []).map(item => item.device_id)
  return response(true, '登录成功', {
    token: signUserToken(user._id),
    token_expires_in: USER_TOKEN_TTL_MS,
    user_id: user._id,
    bound_device_id: deviceIds[0] || '',
    bound_device_ids: deviceIds
  })
}

function pairingCodeFor(deviceId, nonce) {
  const digest = crypto.createHmac('sha256', authSecret()).update(`pair:${deviceId}:${nonce}`).digest()
  const number = digest.readUInt32BE(0) % 1000000
  return String(number).padStart(6, '0')
}

async function issuePairingCode(device) {
  for (let attempt = 0; attempt < 5; attempt++) {
    const nonce = crypto.randomBytes(8).toString('hex')
    const code = pairingCodeFor(device.device_id, nonce)
    const codeHash = hmac(`pairing-code:${code}`)
    if (!await findOne(TABLES.devices, { pairing_code_hash: codeHash, pairing_used: false })) {
      const expiresAt = Date.now() + PAIRING_TTL_MS
      await db.collection(TABLES.devices).doc(device._id).update({
        pairing_nonce: nonce,
        pairing_code_hash: codeHash,
        pairing_expires_at: expiresAt,
        pairing_used: false
      })
      return { code, expiresAt, nonce }
    }
  }
  throw new Error('PAIRING_CODE_GENERATION_FAILED')
}

async function initDevice(request, params) {
  const deviceId = String(params.deviceId || '')
  if (!validDeviceId(deviceId)) return response(false, '设备ID格式错误')

  let device = await findOne(TABLES.devices, { device_id: deviceId })
  let rawDeviceToken = ''

  if (!device) {
    rawDeviceToken = crypto.randomBytes(32).toString('base64url')
    const added = await db.collection(TABLES.devices).add({
      device_id: deviceId,
      device_token_hash: sha256(rawDeviceToken),
      pairing_nonce: '',
      pairing_code_hash: '',
      pairing_expires_at: 0,
      pairing_used: false,
      status: 'active',
      created_at: Date.now(),
      last_seen_at: Date.now()
    })
    device = docData(await db.collection(TABLES.devices).doc(added.id).get())
  } else {
    const token = bearerToken(request.headers)
    if (!token || !safeEqual(sha256(token), device.device_token_hash)) {
      return response(false, '设备认证失败', { errorCode: 'DEVICE_AUTH_REQUIRED' })
    }
  }

  const bindings = await db.collection(TABLES.bindings).where({ device_id: deviceId }).limit(1).get()
  const isBound = Boolean(bindings.data && bindings.data.length)
  if (isBound) {
    return response(true, '设备已绑定', {
      deviceId,
      deviceToken: rawDeviceToken || undefined,
      isBound: true,
      pairingCode: ''
    })
  }

  let code
  let expiresAt = device.pairing_expires_at || 0
  if (!device.pairing_used && device.pairing_nonce && expiresAt > Date.now()) {
    code = pairingCodeFor(deviceId, device.pairing_nonce)
  } else {
    const issued = await issuePairingCode(device)
    code = issued.code
    expiresAt = issued.expiresAt
  }

  return response(true, '设备待绑定', {
    deviceId,
    deviceToken: rawDeviceToken || undefined,
    isBound: false,
    pairingCode: code,
    pairingExpiresAt: expiresAt
  })
}

async function bindDevice(request, params) {
  const user = await requireUser(request)

  const code = String(params.pairingCode || '')
  if (!/^\d{6}$/.test(code)) return response(false, '配对码必须为6位数字')
  const device = await findOne(TABLES.devices, {
    pairing_code_hash: hmac(`pairing-code:${code}`),
    pairing_used: false,
    pairing_expires_at: command.gt(Date.now())
  })
  if (!device) return response(false, '配对码错误或已过期')

  const existing = await findOne(TABLES.bindings, { user_id: user._id, device_id: device.device_id })
  if (!existing) {
    await db.collection(TABLES.bindings).add({
      user_id: user._id,
      device_id: device.device_id,
      device_name: '',
      role: 'family',
      created_at: Date.now()
    })
  }
  await db.collection(TABLES.devices).doc(device._id).update({ pairing_used: true, pairing_code_hash: '' })
  return response(true, '绑定成功', { deviceId: device.device_id })
}

async function unbindDevice(request, params) {
  const user = await requireUser(request)
  const deviceId = String(params.deviceId || '')
  const removed = await db.collection(TABLES.bindings).where({ user_id: user._id, device_id: deviceId }).remove()
  return response(Boolean(removed.deleted), removed.deleted ? '解绑成功' : '未找到绑定关系')
}

function recoveryCodeHash(deviceId, code) {
  return hmac(`device-recovery:${deviceId}:${code}`)
}

async function requestDeviceRecovery(request, params) {
  const user = await requireUser(request)
  const deviceId = String(params.deviceId || '')
  if (!validDeviceId(deviceId)) throw new Error('INVALID_DEVICE_ID')
  await ensureBound(user, deviceId)

  const device = await findOne(TABLES.devices, { device_id: deviceId })
  if (!device) throw new Error('DEVICE_NOT_FOUND')

  const recoveryCode = String(crypto.randomInt(0, 100000000)).padStart(8, '0')
  const recoveryExpiresAt = Date.now() + RECOVERY_TTL_MS
  await db.collection(TABLES.devices).doc(device._id).update({
    recovery_code_hash: recoveryCodeHash(deviceId, recoveryCode),
    recovery_expires_at: recoveryExpiresAt,
    recovery_attempts: 0
  })
  return response(true, '恢复码已生成', { recoveryCode, recoveryExpiresAt })
}

async function recoverDevice(params) {
  const deviceId = String(params.deviceId || '')
  const recoveryCode = String(params.recoveryCode || '')
  if (!validDeviceId(deviceId)) throw new Error('INVALID_DEVICE_ID')
  if (!/^\d{8}$/.test(recoveryCode)) return response(false, '恢复码必须为8位数字')

  const device = await findOne(TABLES.devices, { device_id: deviceId })
  if (!device) throw new Error('DEVICE_NOT_FOUND')
  if (!device.recovery_code_hash || (device.recovery_expires_at || 0) <= Date.now() ||
      (device.recovery_attempts || 0) >= MAX_RECOVERY_ATTEMPTS) {
    return response(false, '恢复码无效或已过期')
  }

  if (!safeEqual(recoveryCodeHash(deviceId, recoveryCode), device.recovery_code_hash)) {
    const attempts = (device.recovery_attempts || 0) + 1
    await db.collection(TABLES.devices).doc(device._id).update({
      recovery_code_hash: attempts >= MAX_RECOVERY_ATTEMPTS ? '' : device.recovery_code_hash,
      recovery_expires_at: attempts >= MAX_RECOVERY_ATTEMPTS ? 0 : device.recovery_expires_at,
      recovery_attempts: attempts
    })
    return response(false, attempts >= MAX_RECOVERY_ATTEMPTS ? '恢复码已失效，请重新申请' : '恢复码错误')
  }

  const deviceToken = crypto.randomBytes(32).toString('base64url')
  await db.collection(TABLES.devices).doc(device._id).update({
    device_token_hash: sha256(deviceToken),
    recovery_code_hash: '',
    recovery_expires_at: 0,
    recovery_attempts: 0,
    last_seen_at: Date.now()
  })
  return response(true, '设备认证已恢复', { deviceToken })
}

async function addAlert(deviceId, type, latitude, longitude, occurredAt) {
  const hasLocation = validCoordinate(latitude, longitude)
  const alert = {
    device_id: deviceId,
    type,
    occurred_at: occurredAt,
    server_time: Date.now(),
    acknowledged: false,
    acknowledged_by: '',
    acknowledged_at: 0
  }
  if (hasLocation) Object.assign(alert, { latitude, longitude })
  const result = await db.collection(TABLES.alerts).add(alert)
  return result.id
}

async function writeLocation(device, params) {
  const latitude = Number(params.latitude)
  const longitude = Number(params.longitude)
  const accuracy = params.accuracy == null ? null : Number(params.accuracy)
  const status = String(params.status || 'Normal')
  const fixTime = Number(params.fixTime || params.timestamp || Date.now())

  if (!['Normal', 'FALL', 'SOS'].includes(status)) return response(false, '状态值错误')
  if (!validCoordinate(latitude, longitude)) return response(false, '经纬度无效')

  const record = {
    device_id: device.device_id,
    latitude,
    longitude,
    status,
    fix_time: fixTime,
    server_time: Date.now(),
    create_time: fixTime
  }
  if (Number.isFinite(accuracy)) record.accuracy = accuracy
  await db.collection(TABLES.latest).doc(device.device_id).set(record)
  await db.collection(TABLES.history).add(record)
  await db.collection(TABLES.devices).doc(device._id).update({ last_seen_at: Date.now() })

  let alertId = ''
  if (status === 'FALL' || status === 'SOS') {
    alertId = await addAlert(device.device_id, status, latitude, longitude, fixTime)
  }
  return response(true, '位置上传成功', { alertId })
}

async function uploadLocation(request, params) {
  return writeLocation(await requireDevice(request, params), params)
}

async function simulateLocation(request, params) {
  const user = await requireUser(request)
  const deviceId = String(params.deviceId || '')
  await ensureBound(user, deviceId)
  const device = await findOne(TABLES.devices, { device_id: deviceId })
  if (!device) throw new Error('DEVICE_NOT_FOUND')
  return writeLocation(device, params)
}

async function createAlert(request, params) {
  const device = await requireDevice(request, params)
  const type = String(params.type || params.status || '')
  if (!['FALL', 'SOS'].includes(type)) return response(false, '告警类型错误')

  const latitude = params.latitude == null ? null : Number(params.latitude)
  const longitude = params.longitude == null ? null : Number(params.longitude)
  const alertId = await addAlert(device.device_id, type, latitude, longitude, Number(params.occurredAt || Date.now()))
  return response(true, '告警上传成功', { alertId })
}

function validateVisionImage(imageBase64) {
  const value = String(imageBase64 || '').trim()
  if (!value) return { error: '未获取到当前画面' }
  if (value.length > MAX_VISION_IMAGE_BASE64_LENGTH) return { error: '图片过大' }
  if (value.length % 4 !== 0 || !/^[A-Za-z0-9+/]+={0,2}$/.test(value)) {
    return { error: '图片格式错误' }
  }

  const image = Buffer.from(value, 'base64')
  if (image.length < 4 || image.length > MAX_VISION_IMAGE_BYTES || image[0] !== 0xff || image[1] !== 0xd8) {
    return { error: '图片格式错误' }
  }
  return { value }
}

async function callDeepSeek(prompt, imageBase64) {
  const apiKey = String(process.env.DEEPSEEK_API_KEY || '').trim()
  if (!apiKey) throw new Error('DEEPSEEK_NOT_CONFIGURED')

  let upstream
  try {
    upstream = await fetch(DEEPSEEK_API_URL, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${apiKey}`
      },
      body: JSON.stringify({
        model: DEEPSEEK_MODEL,
        thinking: { type: 'disabled' },
        messages: [
          {
            role: 'system',
            content: '你是面向视障人士的视觉辅助助手。用简短、清晰的中文回答，优先说明障碍物、人、车辆、台阶、门和道路方向。无法确认时必须直接说明，不得宣称环境绝对安全。回答控制在60个汉字以内。'
          },
          {
            role: 'user',
            content: [
              { type: 'text', text: prompt },
              {
                type: 'image_url',
                image_url: {
                  url: `data:image/jpeg;base64,${imageBase64}`,
                  detail: 'auto'
                }
              }
            ]
          }
        ],
        max_tokens: 120,
        stream: false
      }),
      signal: AbortSignal.timeout(DEEPSEEK_TIMEOUT_MS)
    })
  } catch (error) {
    if (error.name === 'AbortError' || error.name === 'TimeoutError') throw new Error('DEEPSEEK_TIMEOUT')
    throw new Error('DEEPSEEK_UNAVAILABLE')
  }

  if (upstream.status === 401 || upstream.status === 403) throw new Error('DEEPSEEK_NOT_CONFIGURED')
  if (upstream.status === 429) throw new Error('DEEPSEEK_BUSY')
  if (!upstream.ok) throw new Error('DEEPSEEK_UNAVAILABLE')

  let data
  try {
    data = await upstream.json()
  } catch (_) {
    throw new Error('DEEPSEEK_INVALID_RESPONSE')
  }
  const answer = String(data && data.choices && data.choices[0] && data.choices[0].message && data.choices[0].message.content || '').trim()
  if (!answer) throw new Error('DEEPSEEK_INVALID_RESPONSE')
  return answer
}

async function analyzeScene(request, params) {
  await requireDevice(request, params)
  const prompt = String(params.prompt || '').trim()
  if (!prompt) return response(false, '请说明想要识别的内容')
  if (prompt.length > MAX_VISION_PROMPT_LENGTH) return response(false, '问题过长，请简短描述')

  const image = validateVisionImage(params.imageBase64)
  if (image.error) return response(false, image.error)
  const answer = await callDeepSeek(prompt, image.value)
  return response(true, '场景分析成功', { answer })
}

async function fetchLocation(request, params) {
  const user = await requireUser(request)
  const deviceId = String(params.deviceId || '')
  await ensureBound(user, deviceId)
  const latest = docData(await db.collection(TABLES.latest).doc(deviceId).get())
  return latest ? response(true, '查询成功', { data: latest }) : response(false, '暂无位置数据', { data: null })
}

function historyRange(params) {
  if (params.date && /^\d{4}-\d{2}-\d{2}$/.test(params.date)) {
    const start = Date.parse(`${params.date}T00:00:00+08:00`)
    return { start, end: start + 24 * 60 * 60 * 1000 }
  }
  const end = Number(params.endTime || Date.now())
  const start = Number(params.startTime || end - 24 * 60 * 60 * 1000)
  return { start, end }
}

async function history(request, params) {
  const user = await requireUser(request)
  const deviceId = String(params.deviceId || '')
  await ensureBound(user, deviceId)
  const range = historyRange(params)
  if (!Number.isFinite(range.start) || !Number.isFinite(range.end) || range.end <= range.start) {
    return response(false, '时间范围无效')
  }

  const result = await db.collection(TABLES.history)
    .where({ device_id: deviceId, fix_time: command.gte(range.start).and(command.lt(range.end)) })
    .orderBy('fix_time', 'asc')
    .limit(MAX_HISTORY_POINTS)
    .get()
  return response(true, '查询成功', { data: result.data || [] })
}

async function fetchAlerts(request, params) {
  const user = await requireUser(request)
  const deviceId = String(params.deviceId || '')
  await ensureBound(user, deviceId)
  const where = { device_id: deviceId }
  if (String(params.unacknowledgedOnly) === 'true') where.acknowledged = false
  const result = await db.collection(TABLES.alerts).where(where).orderBy('server_time', 'desc').limit(50).get()
  return response(true, '查询成功', { data: result.data || [] })
}

async function ackAlert(request, params) {
  const user = await requireUser(request)
  const alertId = String(params.alertId || '')
  const alert = docData(await db.collection(TABLES.alerts).doc(alertId).get())
  if (!alert) return response(false, '告警不存在')
  await ensureBound(user, alert.device_id)
  await db.collection(TABLES.alerts).doc(alertId).update({
    acknowledged: true,
    acknowledged_by: user._id,
    acknowledged_at: Date.now()
  })
  return response(true, '告警已确认')
}

async function route(request) {
  const params = request.params
  switch (String(params.action || '')) {
    case 'health':
      return response(true, 'STZX API is running', { version: '1.0.0', legacyAuth: LEGACY_AUTH })
    case 'register': return register(params)
    case 'login': return login(params)
    case 'initDevice': return initDevice(request, params)
    case 'bindDevice': return bindDevice(request, params)
    case 'unbindDevice': return unbindDevice(request, params)
    case 'requestDeviceRecovery': return requestDeviceRecovery(request, params)
    case 'recoverDevice': return recoverDevice(params)
    case 'uploadLocation': return uploadLocation(request, params)
    case 'simulateLocation': return simulateLocation(request, params)
    case 'createAlert': return createAlert(request, params)
    case 'analyzeScene': return analyzeScene(request, params)
    case 'fetchLocation': return fetchLocation(request, params)
    case 'history': return history(request, params)
    case 'fetchAlerts': return fetchAlerts(request, params)
    case 'ackAlert': return ackAlert(request, params)
    default: return response(false, '未知 action')
  }
}

exports.main = async (event = {}) => {
  try {
    authSecret()
    return await route(parseRequest(event))
  } catch (error) {
    console.error('STZX API error:', error.message)
    const messages = {
      USER_AUTH_REQUIRED: '需要用户登录',
      DEVICE_AUTH_REQUIRED: '需要设备认证',
      DEVICE_ACCESS_DENIED: '无权访问该设备',
      DEVICE_NOT_FOUND: '设备不存在',
      INVALID_DEVICE_ID: '设备ID格式错误',
      DEEPSEEK_NOT_CONFIGURED: '视觉服务配置错误',
      DEEPSEEK_BUSY: '视觉服务繁忙，请稍后重试',
      DEEPSEEK_TIMEOUT: '场景分析超时，请稍后重试',
      DEEPSEEK_UNAVAILABLE: '视觉服务暂时不可用',
      DEEPSEEK_INVALID_RESPONSE: '未获得有效的识别结果'
    }
    return response(false, messages[error.message] || '服务器处理失败', {
      errorCode: messages[error.message] ? error.message : 'SERVER_ERROR'
    })
  }
}

exports._test = {
  LEGACY_AUTH,
  base64Url,
  bearerToken,
  hashPassword,
  analyzeScene,
  callDeepSeek,
  recoveryCodeHash,
  requireDevice,
  requireUser,
  route,
  ensureBound,
  requestDeviceRecovery,
  recoverDevice,
  sha256,
  signUserToken,
  verifyUserToken,
  verifyPassword,
  validateVisionImage,
  validPhone,
  validDeviceId,
  validCoordinate
}
