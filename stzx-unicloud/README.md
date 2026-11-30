# STZX uniCloud backend

This is the uniCloud backend for the STZX Android apps. It targets an Alipay Cloud service space and exposes one URL-based cloud function at `/stzx-api`.

## Required environment variables

Configure these values on the `stzx-api` cloud function before testing:

- `STZX_AUTH_SECRET`: a random secret with at least 32 characters.
- `DEEPSEEK_API_KEY`: the DeepSeek API key used by the authenticated `analyzeScene` action.

Legacy authentication has been removed. `STZX_ALLOW_LEGACY_AUTH` is ignored and the health check always reports `"legacyAuth": false`.

Generate a secret in PowerShell:

```powershell
$rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
$bytes = New-Object byte[] 48
$rng.GetBytes($bytes)
$rng.Dispose()
[Convert]::ToBase64String($bytes)
```

Do not commit the generated value.

## Deployment

1. Open this folder as a project in HBuilderX, or copy `uniCloud-alipay` into an empty uni-app project created with Alipay Cloud enabled.
2. Right-click `uniCloud-alipay` and associate it with the intended Alipay Cloud service space.
3. Right-click `uniCloud-alipay/database` and initialize the cloud database.
4. Right-click `uniCloud-alipay/cloudfunctions/stzx-api` and upload/deploy it.
5. Configure the environment variables in HBuilderX 5.08+ or in the uniCloud web console.
6. In the uniCloud web console, verify that the cloud function URL path is `/stzx-api`.
7. Call `GET <function-url>?action=health`. A successful response contains `"success": true`.

## Supported actions

- `health`
- `register`
- `login`
- `initDevice`
- `bindDevice`
- `unbindDevice`
- `requestDeviceRecovery`
- `recoverDevice`
- `uploadLocation`
- `simulateLocation`
- `createAlert`
- `analyzeScene`
- `fetchLocation`
- `history`
- `fetchAlerts`
- `ackAlert`

Authenticated calls use `Authorization: Bearer <token>`. Family actions use the user token returned by `login`; device actions use the device token returned by `initDevice` or `recoverDevice`.

`analyzeScene` is a device action. It accepts `prompt` and a JPEG `imageBase64`, then returns a short Chinese answer from the `deepseek-flash` vision model. Keep the API key only in the cloud function environment; never place it in the Android app.

## Device credential recovery

Only a logged-in family user already bound to a device can call `requestDeviceRecovery`. It returns a one-time 8-digit code valid for 10 minutes. Enter that code in the blind-cane app to call `recoverDevice`; a successful recovery rotates the device token immediately and invalidates the old token. Five incorrect attempts invalidate the recovery code.

If an unbound device loses its token before pairing, an administrator must verify physical ownership and delete that device record in the uniCloud console before the app initializes it again. Do not expose an unauthenticated reset-by-device-ID endpoint.
