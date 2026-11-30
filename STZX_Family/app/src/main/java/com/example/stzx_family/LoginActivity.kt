package com.example.stzx_family

import android.content.Context
import android.content.Intent
import android.os.Bundle
import android.widget.Button
import android.widget.EditText
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import okhttp3.*
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.IOException

class LoginActivity : AppCompatActivity() {

    private val client = OkHttpClient()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // 自动登录检测：如果已经登录过，直接判断去绑定页还是主页
        val prefs = getSharedPreferences("STZX_PREFS", Context.MODE_PRIVATE)
        val savedPhone = prefs.getString("PHONE", "")
        if (!savedPhone.isNullOrEmpty() && AuthSession.isValid(this)) {
            val boundIds = prefs.getString("BOUND_DEVICE_IDS", "")
            val boundId = prefs.getString("BOUND_DEVICE_ID", "")
            val hasDevice = !boundIds.isNullOrEmpty() || !boundId.isNullOrEmpty()
            val intent = if (hasDevice) {
                Intent(this, MainActivity::class.java)
            } else {
                Intent(this, BindActivity::class.java)
            }
            intent.flags = Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK
            startActivity(intent)
            finish()
            return
        }

        setContentView(R.layout.activity_login)

        val etPhone = findViewById<EditText>(R.id.et_phone)
        val etPassword = findViewById<EditText>(R.id.et_password)

        findViewById<Button>(R.id.btn_login).setOnClickListener {
            val phone = etPhone.text.toString().trim()
            val pwd = etPassword.text.toString().trim()
            if (phone.isEmpty() || pwd.isEmpty()) {
                Toast.makeText(this, "手机号或密码不能为空", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            // 🌟 新增：手机号格式正则校验 (防手滑错输)
            if (!isValidPhone(phone)) {
                Toast.makeText(this, "请输入正确的11位中国大陆手机号", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            requestCloud("login", phone, pwd)
        }

        findViewById<Button>(R.id.btn_register).setOnClickListener {
            val phone = etPhone.text.toString().trim()
            val pwd = etPassword.text.toString().trim()
            if (phone.isEmpty() || pwd.isEmpty()) {
                Toast.makeText(this, "请输入手机号和密码进行注册", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            // 🌟 新增：手机号格式严格正则校验
            if (!isValidPhone(phone)) {
                Toast.makeText(this, "注册失败：请输入正确的11位手机号", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            // 🌟 新增：限制密码强度，防止因为过短被轻易盗号
            if (pwd.length < 6) {
                Toast.makeText(this, "注册失败：密码长度不能少于6位", Toast.LENGTH_SHORT).show()
                return@setOnClickListener
            }
            requestCloud("register", phone, pwd)
        }
    }

    // 🌟 新增：利用正则表达式判断是否为合法的中国大陆手机号
    private fun isValidPhone(phone: String): Boolean {
        // 规则：1开头，第二位是3-9，后面跟着9位数字，总共11位
        val regex = "^1[3-9]\\d{9}$".toRegex()
        return regex.matches(phone)
    }

    private fun requestCloud(action: String, phone: String, pwd: String) {
        val json = JSONObject()
        json.put("action", action)
        json.put("phone", phone)
        json.put("password", pwd)

        val request = Request.Builder()
            .url(BuildConfig.STZX_API_URL)
            .post(json.toString().toRequestBody("application/json".toMediaType()))
            .build()

        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                runOnUiThread { Toast.makeText(this@LoginActivity, "网络连接失败", Toast.LENGTH_SHORT).show() }
            }
            override fun onResponse(call: Call, response: Response) {
                val resStr = response.body?.string()
                runOnUiThread {
                    try {
                        val resJson = JSONObject(resStr ?: "")
                        if (resJson.getBoolean("success")) {
                            Toast.makeText(this@LoginActivity, resJson.getString("msg"), Toast.LENGTH_SHORT).show()
                            if (action == "login") {
                                val token = resJson.optString("token", "")
                                if (token.isEmpty()) {
                                    Toast.makeText(this@LoginActivity, "登录响应缺少认证令牌", Toast.LENGTH_SHORT).show()
                                    return@runOnUiThread
                                }
                                AuthSession.save(this@LoginActivity, token, resJson.optLong("token_expires_in", 0))

                                // 保存登录状态
                                val boundId = resJson.optString("bound_device_id", "")
                                // 优先读取服务端返回的多设备列表（bound_device_ids 数组）
                                val boundIdsArray = resJson.optJSONArray("bound_device_ids")

                                val loginPrefs = getSharedPreferences("STZX_PREFS", Context.MODE_PRIVATE)
                                val localIdsStr = loginPrefs.getString("BOUND_DEVICE_IDS", "") ?: ""
                                // 合并：本地已有设备 + 服务端返回的设备（去重）
                                val idSet = localIdsStr.split(",").filter { it.isNotEmpty() }.toMutableSet()

                                // 解析服务端多设备数组
                                if (boundIdsArray != null && boundIdsArray.length() > 0) {
                                    for (i in 0 until boundIdsArray.length()) {
                                        val id = boundIdsArray.optString(i, "")
                                        if (id.isNotEmpty()) idSet.add(id)
                                    }
                                }
                                // 兼容旧的单设备字段
                                if (boundId.isNotEmpty()) idSet.add(boundId)

                                val editor = loginPrefs.edit().putString("PHONE", phone)
                                if (idSet.isNotEmpty()) {
                                    editor.putString("BOUND_DEVICE_IDS", idSet.joinToString(","))
                                    // 主设备：服务端返回的单设备 > 列表第一个
                                    val primaryId = if (boundId.isNotEmpty()) boundId else idSet.first()
                                    editor.putString("BOUND_DEVICE_ID", primaryId)
                                }
                                editor.apply()

                                // 路由跳转（清空栈，确保返回键不会回到登录页）
                                val hasDevice = idSet.isNotEmpty()
                                val intent = if (hasDevice) {
                                    Intent(this@LoginActivity, MainActivity::class.java)
                                } else {
                                    Intent(this@LoginActivity, BindActivity::class.java)
                                }
                                intent.flags = Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_CLEAR_TASK
                                startActivity(intent)
                                finish()
                            }
                        } else {
                            Toast.makeText(this@LoginActivity, resJson.getString("msg"), Toast.LENGTH_SHORT).show()
                        }
                    } catch (e: Exception) { Toast.makeText(this@LoginActivity, "解析异常", Toast.LENGTH_SHORT).show() }
                }
            }
        })
    }
}
