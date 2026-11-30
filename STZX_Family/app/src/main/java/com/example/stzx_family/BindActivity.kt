package com.example.stzx_family

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.util.Log
import android.widget.Button
import android.widget.EditText
import android.widget.ImageView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.IOException
import java.util.concurrent.TimeUnit

class BindActivity : AppCompatActivity() {

    private val TAG = "BindActivity"
    // 设置超时：连接 10 秒，读取 15 秒，写入 15 秒
    private val client = OkHttpClient.Builder()
        .connectTimeout(10, TimeUnit.SECONDS)
        .readTimeout(15, TimeUnit.SECONDS)
        .writeTimeout(15, TimeUnit.SECONDS)
        .build()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_bind)

        val etCode = findViewById<EditText>(R.id.et_pairing_code)
        val btnBind = findViewById<Button>(R.id.btn_bind)
        val prefs = getSharedPreferences("STZX_PREFS", Context.MODE_PRIVATE)
        val currentPhone = prefs.getString("PHONE", "")

        // 安全检查：未登录则跳回登录页
        if (currentPhone.isNullOrEmpty() || !AuthSession.isValid(this)) {
            Toast.makeText(this, "请先登录", Toast.LENGTH_SHORT).show()
            startActivity(Intent(this, LoginActivity::class.java))
            finish()
            return
        }

        // 返回按钮逻辑：已登录则回主页，未登录则回登录页
        findViewById<ImageView>(R.id.btn_back).setOnClickListener {
            val hasPhone = !prefs.getString("PHONE", "").isNullOrEmpty()
            if (hasPhone) {
                val intent = Intent(this, MainActivity::class.java)
                intent.flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP
                startActivity(intent)
            } else {
                prefs.edit().clear().apply()
                val intent = Intent(this, LoginActivity::class.java)
                intent.flags = Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK
                startActivity(intent)
            }
            finish()
        }

        btnBind.setOnClickListener {
            val code = etCode.text.toString().trim()
            if (code.length != 6) {
                Toast.makeText(this, "请输入完整的 6 位配对码", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }

            // 禁用按钮，防止重复点击
            btnBind.isEnabled = false
            btnBind.text = "绑定中..."

            val json = JSONObject()
            json.put("action", "bindDevice")
            json.put("pairingCode", code)

            Log.d(TAG, "请求绑定: phone=$currentPhone, code=$code")

            val request = Request.Builder()
                .url(BuildConfig.STZX_API_URL)
                .post(json.toString().toRequestBody("application/json".toMediaType()))
                .withUserAuth(this)
                .build()

            client.newCall(request).enqueue(object : Callback {
                override fun onFailure(call: Call, e: IOException) {
                    Log.e(TAG, "网络请求失败", e)
                    runOnUiThread {
                        btnBind.isEnabled = true
                        btnBind.text = "立即绑定"
                        Toast.makeText(this@BindActivity, "网络异常: ${e.message}", Toast.LENGTH_LONG).show()
                    }
                }

                override fun onResponse(call: Call, response: Response) {
                    val resStr = response.body?.string()
                    Log.d(TAG, "响应: code=${response.code}, body=$resStr")
                    runOnUiThread {
                        btnBind.isEnabled = true
                        btnBind.text = "立即绑定"
                        try {
                            val resJson = JSONObject(resStr ?: "{}")
                            if (resJson.optBoolean("success", false)) {
                                Toast.makeText(this@BindActivity, "绑定成功！", Toast.LENGTH_SHORT).show()
                                val deviceId = resJson.optString("deviceId", "")
                                if (deviceId.isNotEmpty()) {
                                    // 追加到多设备列表（去重）
                                    val idsStr = prefs.getString("BOUND_DEVICE_IDS", "") ?: ""
                                    val idSet = idsStr.split(",").filter { it.isNotEmpty() }.toMutableSet()
                                    idSet.add(deviceId)
                                    prefs.edit()
                                        .putString("BOUND_DEVICE_IDS", idSet.joinToString(","))
                                        .putString("BOUND_DEVICE_ID", deviceId) // 同时设为主设备，兼容旧逻辑
                                        .apply()
                                }
                                // 用 CLEAR_TOP|SINGLE_TOP 复用已有的 MainActivity，
                                // 不重建 Activity（避免 Fragment 重新 attach 时的闪退）
                                // 通过 extra 通知 MainActivity 刷新设备列表
                                val intent = Intent(this@BindActivity, MainActivity::class.java)
                                intent.flags = Intent.FLAG_ACTIVITY_CLEAR_TOP or Intent.FLAG_ACTIVITY_SINGLE_TOP
                                intent.putExtra("refresh_devices", true)
                                startActivity(intent)
                                finish()
                            } else {
                                val msg = resJson.optString("msg", "绑定失败")
                                Toast.makeText(this@BindActivity, msg, Toast.LENGTH_LONG).show()
                            }
                        } catch (e: Exception) {
                            Log.e(TAG, "解析响应异常: resStr=$resStr", e)
                            Toast.makeText(this@BindActivity, "服务器返回数据异常", Toast.LENGTH_LONG).show()
                        }
                    }
                }
            })
        }
    }
}
