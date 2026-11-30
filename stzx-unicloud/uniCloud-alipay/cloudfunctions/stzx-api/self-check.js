'use strict'

process.env.STZX_AUTH_SECRET = 'self-check-secret-that-is-at-least-32-characters'
process.env.STZX_ALLOW_LEGACY_AUTH = 'true'
process.env.DEEPSEEK_API_KEY = 'self-check-deepseek-key'

const tables = {
  'stzx-users': [{ _id: 'user-1', status: 'active' }, { _id: 'user-2', status: 'active' }],
  'stzx-devices': [{
    _id: 'device-doc-1',
    device_id: 'device_12345678',
    device_token_hash: '',
    status: 'active',
    recovery_code_hash: '',
    recovery_expires_at: 0,
    recovery_attempts: 0
  }],
  'stzx-device-bindings': [{ _id: 'binding-1', user_id: 'user-1', device_id: 'device_12345678' }]
}

function collection(name) {
  const rows = tables[name] || []
  return {
    doc(id) {
      return {
        async get() {
          return { data: rows.find(row => row._id === id) || null }
        },
        async update(values) {
          const row = rows.find(item => item._id === id)
          if (row) Object.assign(row, values)
          return { updated: row ? 1 : 0 }
        }
      }
    },
    where(values) {
      const query = {
        limit() { return query },
        async get() {
          return { data: rows.filter(row => Object.entries(values).every(([key, value]) => row[key] === value)) }
        }
      }
      return query
    }
  }
}

global.uniCloud = { database: () => ({ command: {}, collection }) }

const assert = require('assert')
const helpers = require('./index')._test

async function run() {
  const password = helpers.hashPassword('correct-horse-battery-staple')
  assert(helpers.verifyPassword('correct-horse-battery-staple', password.salt, password.hash))
  assert(!helpers.verifyPassword('wrong-password', password.salt, password.hash))
  assert(helpers.validPhone('13800138000'))
  assert(!helpers.validPhone('123'))
  assert(helpers.validDeviceId('device_12345678'))
  assert(!helpers.validDeviceId('../bad'))
  assert(helpers.validCoordinate(22.5431, 114.0579))
  assert(!helpers.validCoordinate(0, 0))
  assert.strictEqual(helpers.LEGACY_AUTH, false)

  const userToken = helpers.signUserToken('user-1')
  const otherUserToken = helpers.signUserToken('user-2')
  assert.strictEqual(helpers.verifyUserToken(userToken).sub, 'user-1')
  assert.strictEqual(helpers.verifyUserToken(`${userToken}x`), null)

  const userRequest = { headers: { authorization: `Bearer ${userToken}` } }
  const otherUserRequest = { headers: { authorization: `Bearer ${otherUserToken}` } }
  assert.strictEqual((await helpers.requireUser(userRequest))._id, 'user-1')
  await assert.rejects(() => helpers.requireUser({ headers: {} }), /USER_AUTH_REQUIRED/)
  for (const action of ['fetchLocation', 'history', 'fetchAlerts', 'bindDevice', 'unbindDevice']) {
    await assert.rejects(
      () => helpers.route({ params: { action, deviceId: 'device_12345678' }, headers: {} }),
      /USER_AUTH_REQUIRED/
    )
  }
  await helpers.ensureBound(await helpers.requireUser(userRequest), 'device_12345678')
  await assert.rejects(
    () => helpers.ensureBound(tables['stzx-users'][1], 'device_12345678'),
    /DEVICE_ACCESS_DENIED/
  )

  const oldDeviceToken = 'old-device-token'
  tables['stzx-devices'][0].device_token_hash = helpers.sha256(oldDeviceToken)
  assert.strictEqual((await helpers.requireDevice({
    headers: { authorization: `Bearer ${oldDeviceToken}` }
  }, { deviceId: 'device_12345678' }))._id, 'device-doc-1')
  await assert.rejects(
    () => helpers.requireDevice({ headers: {} }, { deviceId: 'device_12345678' }),
    /DEVICE_AUTH_REQUIRED/
  )
  for (const action of ['uploadLocation', 'createAlert', 'analyzeScene']) {
    await assert.rejects(
      () => helpers.route({ params: { action, deviceId: 'device_12345678' }, headers: {} }),
      /DEVICE_AUTH_REQUIRED/
    )
  }
  assert.strictEqual((await helpers.route({ params: { action: 'health' }, headers: {} })).legacyAuth, false)

  await assert.rejects(
    () => helpers.requestDeviceRecovery(otherUserRequest, { deviceId: 'device_12345678' }),
    /DEVICE_ACCESS_DENIED/
  )
  const issued = await helpers.requestDeviceRecovery(userRequest, { deviceId: 'device_12345678' })
  assert(issued.success)
  assert(/^\d{8}$/.test(issued.recoveryCode))
  const wrongRecoveryCode = issued.recoveryCode === '00000000' ? '00000001' : '00000000'
  assert(!(await helpers.recoverDevice({ deviceId: 'device_12345678', recoveryCode: wrongRecoveryCode })).success)

  const recovered = await helpers.recoverDevice({
    deviceId: 'device_12345678',
    recoveryCode: issued.recoveryCode
  })
  assert(recovered.success)
  await assert.rejects(
    () => helpers.requireDevice({
      headers: { authorization: `Bearer ${oldDeviceToken}` }
    }, { deviceId: 'device_12345678' }),
    /DEVICE_AUTH_REQUIRED/
  )
  assert((await helpers.requireDevice({
    headers: { authorization: `Bearer ${recovered.deviceToken}` }
  }, { deviceId: 'device_12345678' }))._id === 'device-doc-1')
  assert(!(await helpers.recoverDevice({
    deviceId: 'device_12345678',
    recoveryCode: issued.recoveryCode
  })).success)

  const deviceRequest = { headers: { authorization: `Bearer ${recovered.deviceToken}` } }
  const jpegBase64 = Buffer.from([0xff, 0xd8, 0xff, 0xd9]).toString('base64')
  const noPrompt = await helpers.route({
    ...deviceRequest,
    params: { action: 'analyzeScene', deviceId: 'device_12345678', imageBase64: jpegBase64 }
  })
  assert.strictEqual(noPrompt.success, false)
  assert.strictEqual(helpers.validateVisionImage('not-base64').error, '图片格式错误')

  const originalFetch = global.fetch
  try {
    let sentRequest
    global.fetch = async (url, options) => {
      sentRequest = { url, options }
      return {
        ok: true,
        status: 200,
        async json() {
          return { choices: [{ message: { content: '前方有一扇门。' } }] }
        }
      }
    }
    const analyzed = await helpers.route({
      ...deviceRequest,
      params: {
        action: 'analyzeScene',
        deviceId: 'device_12345678',
        prompt: '前方有什么？',
        imageBase64: jpegBase64
      }
    })
    assert.strictEqual(analyzed.success, true)
    assert.strictEqual(analyzed.answer, '前方有一扇门。')
    assert.strictEqual(sentRequest.url, 'https://api.deepseek.com/chat/completions')
    const deepSeekBody = JSON.parse(sentRequest.options.body)
    assert.strictEqual(deepSeekBody.model, 'deepseek-flash')
    assert.strictEqual(deepSeekBody.thinking.type, 'disabled')
    assert(deepSeekBody.messages[1].content[1].image_url.url.startsWith('data:image/jpeg;base64,'))

    global.fetch = async () => ({ ok: false, status: 429 })
    await assert.rejects(
      () => helpers.analyzeScene(deviceRequest, {
        deviceId: 'device_12345678',
        prompt: '前方有什么？',
        imageBase64: jpegBase64
      }),
      /DEEPSEEK_BUSY/
    )
  } finally {
    global.fetch = originalFetch
  }

  console.log('stzx-api self-check passed')
}

run().catch(error => {
  console.error(error)
  process.exitCode = 1
})
