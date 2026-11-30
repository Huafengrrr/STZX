package com.example.stzx_family

import android.app.DatePickerDialog
import android.content.Context
import android.os.Bundle
import android.util.Log
import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.LinearLayout
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AlertDialog
import androidx.fragment.app.Fragment
import androidx.recyclerview.widget.LinearLayoutManager
import androidx.recyclerview.widget.RecyclerView
import com.amap.api.maps.AMap
import com.amap.api.maps.AMapUtils
import com.amap.api.maps.CameraUpdateFactory
import com.amap.api.maps.MapView
import com.amap.api.maps.model.BitmapDescriptorFactory
import com.amap.api.maps.model.LatLng
import com.amap.api.maps.model.Marker
import com.amap.api.maps.model.MarkerOptions
import com.amap.api.maps.model.Polyline
import com.amap.api.maps.model.PolylineOptions
import android.speech.tts.TextToSpeech
import android.media.MediaPlayer
import okhttp3.*
import okhttp3.CacheControl
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONObject
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.*

class MapFragment : Fragment(), TextToSpeech.OnInitListener {

    private val fallHistory = mutableListOf<JSONObject>()
    private lateinit var viewRedDot: View
    private lateinit var mapView: MapView
    private lateinit var aMap: AMap
    private lateinit var tvStatus: TextView
    private lateinit var tvTime: TextView
    private lateinit var layoutDeviceTabs: LinearLayout

    private var blindCaneMarker: Marker? = null
    private val client = OkHttpClient()
    private var pollingTimer: Timer? = null

    // 模拟行走相关
    private var isSimMode = false
    private var simTimer: Timer? = null
    private var simStepIndex = 0

    private val trackPoints = mutableListOf<LatLng>()
    private var trackPolyline: Polyline? = null

    private var lastTrackTimestamp: Long = 0L
    private var isHistoryMode = false

    // 当前选中的设备ID
    private var currentDeviceId: String = ""
    // 设备列表
    private val deviceList = mutableListOf<DeviceInfo>()

    private val AMAP_WEB_KEY = BuildConfig.AMAP_WEB_KEY

    // TTS 语音播报相关
    private var tts: TextToSpeech? = null
    private var isTtsReady = false

    override fun onCreateView(inflater: LayoutInflater, container: ViewGroup?, savedInstanceState: Bundle?): View {
        return inflater.inflate(R.layout.fragment_map, container, false)
    }

    override fun onViewCreated(view: View, savedInstanceState: Bundle?) {
        super.onViewCreated(view, savedInstanceState)

        tvStatus = view.findViewById(R.id.tv_status)
        tvTime = view.findViewById(R.id.tv_time)
        viewRedDot = view.findViewById(R.id.view_red_dot)
        layoutDeviceTabs = view.findViewById(R.id.layout_device_tabs)

        mapView = view.findViewById(R.id.map_view)
        mapView.onCreate(savedInstanceState)
        aMap = mapView.map
        aMap.uiSettings.isZoomControlsEnabled = false

        // 动态获取高德地图审图号（普通地图），依规在界面对外透出
        val tvApprovalNumber = view.findViewById<TextView>(R.id.tv_approval_number)
        val approvalNumber = aMap.mapContentApprovalNumber
        if (!approvalNumber.isNullOrEmpty()) {
            tvApprovalNumber.text = "审图号：$approvalNumber"
            tvApprovalNumber.visibility = View.VISIBLE
        }

        // 右上角报警按钮
        view.findViewById<View>(R.id.layout_alarm).setOnClickListener { showFallHistoryDialog() }
        // 右上角历史轨迹按钮：实时模式→直接选日期，历史模式→弹菜单(选新日期/返回实时)
        view.findViewById<View>(R.id.layout_history).setOnClickListener {
            if (isHistoryMode) showHistoryOrExitMenu() else showDatePicker()
        }

        // 模拟行走按钮（点击事件绑定在ImageButton上，避免被内部控件拦截）
        view.findViewById<android.widget.ImageButton>(R.id.btn_sim).setOnClickListener { toggleSimMode() }

        // 初始化 TTS 语音播报
        tts = TextToSpeech(requireContext(), this)

        // 拉取设备列表并构建标签栏
        fetchDeviceList()
    }

    fun startPolling() {
        startPollingCloud()
    }

    fun stopPolling() {
        pollingTimer?.cancel()
        pollingTimer = null
    }

    /** 供外部（MainActivity）调用：刷新设备列表并重新开始轮询 */
    fun refreshDeviceList() {
        fetchDeviceList()
    }

    // ========== 设备列表与标签栏 ==========

    private fun fetchDeviceList() {
        // 本地优先：直接从 SharedPreferences 读取，不再依赖云端 getDeviceList
        loadDeviceListFromLocal()
    }

    // 降级：从 SharedPreferences 读取所有已绑定设备
    private fun loadDeviceListFromLocal() {
        val ctx = activity ?: return
        val prefs = ctx.getSharedPreferences("STZX_PREFS", Context.MODE_PRIVATE)
        val idsStr = prefs.getString("BOUND_DEVICE_IDS", "") ?: ""
        val idList = idsStr.split(",").filter { it.isNotEmpty() }
        if (idList.isNotEmpty()) {
            val devices = idList.map { devId ->
                DeviceInfo(devId, "online", "本地记录", getDeviceName(devId))
            }
            setupDeviceTabs(devices)
        } else {
            // 兼容旧数据
            val boundId = prefs.getString("BOUND_DEVICE_ID", "")
            if (!boundId.isNullOrEmpty()) {
                prefs.edit().putString("BOUND_DEVICE_IDS", boundId).apply()
                setupDeviceTabs(listOf(DeviceInfo(boundId, "online", "本地记录", getDeviceName(boundId))))
            } else {
                setupDeviceTabs(emptyList())
            }
        }
    }

    // 从 SharedPreferences 读取设备自定义名称
    private fun getDeviceName(deviceId: String): String {
        val ctx = activity ?: return ""
        val prefs = ctx.getSharedPreferences("STZX_PREFS", Context.MODE_PRIVATE)
        return prefs.getString("DEVICE_NAME_$deviceId", "") ?: ""
    }

    // 根据设备列表构建底部标签栏
    private fun setupDeviceTabs(devices: List<DeviceInfo>) {
        deviceList.clear()
        deviceList.addAll(devices)
        layoutDeviceTabs.removeAllViews()

        if (devices.isEmpty()) {
            // 无设备时隐藏标签栏和模拟按钮
            view?.findViewById<View>(R.id.scroll_device_tabs)?.visibility = View.GONE
            view?.findViewById<View>(R.id.layout_sim)?.visibility = View.GONE
            tvStatus.text = "状态：暂无绑定设备"
            tvTime.text = "请先在\"我的设备\"中绑定盲杖"
            return
        }

        view?.findViewById<View>(R.id.scroll_device_tabs)?.visibility = View.VISIBLE
        view?.findViewById<View>(R.id.layout_sim)?.visibility = View.VISIBLE

        // 默认选中第一个设备
        currentDeviceId = devices[0].deviceId

        for (i in devices.indices) {
            val tabView = LayoutInflater.from(requireContext())
                .inflate(R.layout.item_device_tab, layoutDeviceTabs, false)

            val tvName = tabView.findViewById<TextView>(R.id.tv_tab_device_name)
            val viewDot = tabView.findViewById<View>(R.id.view_tab_status_dot)

            // 显示自定义名称或默认名
            val displayName = if (devices[i].name.isNotEmpty()) devices[i].name else "盲杖 #${i + 1}"
            tvName.text = displayName

            // 状态圆点
            val dotRes = when (devices[i].status) {
                "online" -> R.drawable.shape_status_dot_online
                "alarm" -> R.drawable.shape_status_dot_alarm
                else -> R.drawable.shape_status_dot_offline
            }
            viewDot.setBackgroundResource(dotRes)

            // 选中/未选中样式
            updateTabStyle(tabView, i == 0)

            // 点击切换设备
            val pos = i
            tabView.setOnClickListener {
                if (pos != 0 || currentDeviceId != devices[pos].deviceId) {
                    // 退出历史模式（如果在）
                    if (isHistoryMode) {
                        isHistoryMode = false
                        fallHistory.clear()
                        viewRedDot.visibility = View.GONE
                    }
                    currentDeviceId = devices[pos].deviceId
                    resetMapState()
                    // 更新所有标签样式
                    for (j in 0 until layoutDeviceTabs.childCount) {
                        updateTabStyle(layoutDeviceTabs.getChildAt(j), j == pos)
                    }
                    startPollingCloud()
                }
            }

            layoutDeviceTabs.addView(tabView)
        }

        // 开始轮询第一个设备
        startPollingCloud()
    }

    // 更新单个标签的选中/未选中样式
    private fun updateTabStyle(tabView: View, isSelected: Boolean) {
        val tvName = tabView.findViewById<TextView>(R.id.tv_tab_device_name)
        if (isSelected) {
            tabView.setBackgroundResource(R.drawable.bg_device_tab_selected)
            tvName.setTextColor(requireContext().getColor(R.color.white))
        } else {
            tabView.setBackgroundResource(R.drawable.bg_device_tab_unselected)
            tvName.setTextColor(requireContext().getColor(R.color.text_secondary))
        }
    }

    // 切换设备时重置地图状态
    private fun resetMapState() {
        aMap.clear()
        trackPoints.clear()
        trackPolyline = null
        blindCaneMarker = null
        lastTrackTimestamp = 0L
        tvStatus.text = "状态：初始化中..."
        tvStatus.setTextColor(resources.getColor(R.color.text_primary, null))
        tvTime.text = "最后更新：--"
    }

    // ========== 历史轨迹菜单 ==========

    private fun showHistoryOrExitMenu() {
        val options = arrayOf("📅 选择新日期", "🟢 返回实时监控")
        AlertDialog.Builder(requireContext()).setItems(options) { _, which ->
            if (which == 0) showDatePicker() else exitHistoryMode()
        }.show()
    }

    // ========== 实时轮询 ==========

    private fun startPollingCloud() {
        if (isHistoryMode) return
        if (currentDeviceId.isEmpty()) return
        pollingTimer?.cancel()
        pollingTimer = Timer()
        pollingTimer?.scheduleAtFixedRate(object : TimerTask() {
            override fun run() { fetchLatestLocation() }
        }, 0, 5000)
    }

    private fun fetchLatestLocation() {
        if (isHistoryMode) return
        if (currentDeviceId.isEmpty()) return

        // 🌟 修复：改用 POST 请求（与盲杖端上传格式一致），避免 uniCloud GET 分支解析问题
        val json = JSONObject().apply {
            put("action", "fetchLocation")  // 专用查询 action
            put("deviceId", currentDeviceId)
        }
        val requestBody = json.toString().toRequestBody("application/json; charset=utf-8".toMediaType())
        val request = Request.Builder()
            .url(BuildConfig.STZX_API_URL)
            .post(requestBody)
            .cacheControl(CacheControl.FORCE_NETWORK)
            .withUserAuth(requireContext())
            .build()

        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                activity?.runOnUiThread {
                    if (!isHistoryMode) tvStatus.text = "⚠️ 网络异常，正在重连..."
                }
            }
            override fun onResponse(call: Call, response: Response) {
                if (isHistoryMode) return
                val resStr = response.body?.string()

                if (resStr.isNullOrEmpty()) {
                    activity?.runOnUiThread {
                        if (!isHistoryMode) tvStatus.text = "⚠️ 服务器无响应..."
                    }
                    return
                }
                try {
                    val json = JSONObject(resStr)
                    val success = json.optBoolean("success", false)
                    val data = json.optJSONObject("data")

                    if (success && data != null) {
                        val lat = data.getDouble("latitude")
                        val lon = data.getDouble("longitude")
                        val status = data.getString("status")
                        val timestamp = data.getLong("create_time")

                        fetchAddressFromAmap(lon, lat) { address ->
                            activity?.runOnUiThread {
                                if (!isHistoryMode) {
                                    updateUI(lat, lon, status, timestamp, address)
                                    checkFallStatus(data, address)
                                }
                            }
                        }
                    } else {
                        // 有响应但无数据：提示设备暂无上报数据，并显示当前查询的 deviceId 方便排查
                        activity?.runOnUiThread {
                            if (!isHistoryMode) tvStatus.text = "⏳ 等待设备上报位置... (${currentDeviceId.takeLast(6)})"
                        }
                    }
                } catch (e: Exception) {
                    Log.e("FamilyApp", "解析实时数据异常: $resStr", e)
                    activity?.runOnUiThread {
                        if (!isHistoryMode) tvStatus.text = "⚠️ 数据解析异常..."
                    }
                }
            }
        })
    }

    // ========== 历史轨迹 ==========

    private fun showDatePicker() {
        val cal = Calendar.getInstance()
        DatePickerDialog(requireContext(), { _, year, month, day ->
            val dateStr = String.format(Locale.getDefault(), "%04d-%02d-%02d", year, month + 1, day)
            enterHistoryMode(dateStr)
        }, cal.get(Calendar.YEAR), cal.get(Calendar.MONTH), cal.get(Calendar.DAY_OF_MONTH)).show()
    }

    private fun enterHistoryMode(dateStr: String) {
        isHistoryMode = true
        pollingTimer?.cancel()

        activity?.runOnUiThread {
            tvStatus.text = "⏳ 正在拉取 $dateStr 历史记录并过滤噪点..."
            tvStatus.setTextColor(resources.getColor(R.color.status_warn, null))
            tvTime.text = "请稍候..."
        }

        val url = "${BuildConfig.STZX_API_URL}?action=history&deviceId=$currentDeviceId&date=$dateStr&t=${System.currentTimeMillis()}"
        val request = Request.Builder()
            .url(url)
            .cacheControl(CacheControl.FORCE_NETWORK)
            .get()
            .withUserAuth(requireContext())
            .build()

        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                activity?.runOnUiThread { Toast.makeText(requireContext(), "历史记录拉取失败", Toast.LENGTH_SHORT).show() }
            }
            override fun onResponse(call: Call, response: Response) {
                val resStr = response.body?.string()
                try {
                    val json = JSONObject(resStr ?: "")
                    if (json.getBoolean("success")) {
                        val dataArray = json.optJSONArray("data")
                        activity?.runOnUiThread { renderHistoryMap(dateStr, dataArray) }
                    }
                } catch (e: Exception) { Log.e("FamilyApp", "解析历史记录失败", e) }
            }
        })
    }

    // 历史轨迹防漂移渲染算法
    private fun renderHistoryMap(dateStr: String, dataArray: org.json.JSONArray?) {
        aMap.clear()
        trackPoints.clear()
        trackPolyline = null
        blindCaneMarker = null

        if (dataArray == null || dataArray.length() == 0) {
            tvStatus.text = "📅 $dateStr"
            tvTime.text = "当天无任何出行记录"
            return
        }

        val historyPoints = mutableListOf<LatLng>()
        var lastValidPoint: LatLng? = null
        var lastValidTime: Long = 0L
        var droppedCount = 0

        for (i in 0 until dataArray.length()) {
            val item = dataArray.getJSONObject(i)
            val lat = item.getDouble("latitude")
            val lon = item.getDouble("longitude")
            val status = item.optString("status", "Normal")
            val timestamp = item.getLong("create_time")
            val currentPoint = LatLng(lat, lon)

            var isValid = true

            // 噪点过滤算法
            if (lastValidPoint != null) {
                val distance = AMapUtils.calculateLineDistance(lastValidPoint, currentPoint)
                val timeDiffSec = (timestamp - lastValidTime) / 1000f
                if (timeDiffSec > 0) {
                    val speed = distance / timeDiffSec
                    if (speed > 15f) {
                        isValid = false
                        droppedCount++
                    }
                }
            }

            if (isValid) {
                historyPoints.add(currentPoint)
                lastValidPoint = currentPoint
                lastValidTime = timestamp

                if (status == "FALL" || status == "SOS") {
                    val title = if (status == "SOS") "🆘主动求救" else "💥跌倒警报"
                    aMap.addMarker(MarkerOptions()
                        .position(currentPoint)
                        .title(title)
                        .icon(BitmapDescriptorFactory.defaultMarker(BitmapDescriptorFactory.HUE_RED))
                    )
                }
            }
        }

        if (historyPoints.isNotEmpty()) {
            aMap.addPolyline(PolylineOptions().addAll(historyPoints).width(15f).color(resources.getColor(R.color.accent_dark, null)))
            val lastPoint = historyPoints.last()
            aMap.addMarker(MarkerOptions().position(lastPoint).title("最终位置").icon(BitmapDescriptorFactory.defaultMarker(BitmapDescriptorFactory.HUE_AZURE)))
            aMap.animateCamera(CameraUpdateFactory.newLatLngZoom(lastPoint, 15f))
        }

        tvStatus.text = "📅 历史回放: $dateStr"
        tvTime.text = "成功绘制 ${historyPoints.size} 个点 (已过滤 $droppedCount 个漂移噪点)"
    }

    private fun exitHistoryMode() {
        isHistoryMode = false
        aMap.clear()
        trackPoints.clear()
        trackPolyline = null
        blindCaneMarker = null
        fallHistory.clear()
        viewRedDot.visibility = View.GONE
        lastTrackTimestamp = 0L
        Toast.makeText(requireContext(), "已返回实时监控", Toast.LENGTH_SHORT).show()
        startPollingCloud()
    }

    // ========== 地址解析 ==========

    private fun fetchAddressFromAmap(lon: Double, lat: Double, callback: (String) -> Unit) {
        val url = "https://restapi.amap.com/v3/geocode/regeo?location=$lon,$lat&key=$AMAP_WEB_KEY"
        val request = Request.Builder().url(url).get().build()
        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) { callback("网络异常") }
            override fun onResponse(call: Call, response: Response) {
                response.use {
                    try {
                        val json = JSONObject(it.body?.string() ?: "")
                        if (json.getString("status") == "1") {
                            callback(json.getJSONObject("regeocode").getString("formatted_address"))
                        } else callback("解析地点失败")
                    } catch (e: Exception) { callback("地址解析异常") }
                }
            }
        })
    }

    // ========== 跌倒检测 ==========

    // TTS 初始化回调
    override fun onInit(status: Int) {
        if (status == TextToSpeech.SUCCESS) {
            // 设置语言为中文
            val result = tts?.setLanguage(Locale.CHINESE)
            isTtsReady = result != TextToSpeech.LANG_MISSING_DATA && result != TextToSpeech.LANG_NOT_SUPPORTED
            if (!isTtsReady) {
                // 中文不可用时降级为默认语言
                tts?.setLanguage(Locale.getDefault())
                isTtsReady = true
            }
        }
    }

    // 语音播报（统一入口，避免重复播报）
    private fun speakAlert(message: String) {
        if (isTtsReady) {
            // 先停止当前播报，再播报新内容
            tts?.stop()
            tts?.speak(message, TextToSpeech.QUEUE_FLUSH, null, message.hashCode().toString())
        }
    }

    // 音效播报（跌倒和求救使用不同音效）
    private fun playAlertSound(status: String) {
        try {
            val resId = when (status) {
                "FALL" -> R.raw.alarm_fall  // 跌倒音效：双音交替警报声
                "SOS" -> R.raw.alarm_sos    // 求救音效：SOS莫尔斯码风格
                else -> return
            }
            val mediaPlayer = MediaPlayer.create(requireContext(), resId)
            mediaPlayer?.setOnCompletionListener { mp ->
                mp.release()  // 播放完毕后释放资源
            }
            mediaPlayer?.start()
        } catch (e: Exception) {
            Log.e("MapFragment", "播放警报音效失败: ${e.message}")
        }
    }

    private fun checkFallStatus(data: JSONObject, address: String) {
        val status = data.optString("status")
        if (status == "FALL" || status == "SOS") {
            viewRedDot.visibility = View.VISIBLE
            val currentTimestamp = data.getLong("create_time")
            if (fallHistory.isEmpty() || fallHistory.first().getLong("create_time") != currentTimestamp) {
                data.put("address", address)
                fallHistory.add(0, data)

                // 触发语音警报 + 音效
                if (status == "FALL") {
                    playAlertSound("FALL")
                    speakAlert("警告！检测到跌倒，请立即查看！")
                } else {
                    playAlertSound("SOS")
                    speakAlert("紧急求救！盲杖用户发起主动求救，请立即查看！")
                }
            }
        }
    }

    private fun showFallHistoryDialog() {
        viewRedDot.visibility = View.GONE
        if (fallHistory.isEmpty()) {
            Toast.makeText(requireContext(), "暂无报警记录", Toast.LENGTH_SHORT).show()
            return
        }
        val items = fallHistory.map {
            val time = SimpleDateFormat("MM-dd HH:mm:ss", Locale.getDefault()).format(Date(it.getLong("create_time")))
            val type = if (it.optString("status") == "SOS") "🆘 主动求救" else "💥 跌倒警报"
            val address = it.optString("address", "位置解析中...")
            "时间：$time [$type]\n地点：$address"
        }.toTypedArray()

        AlertDialog.Builder(requireContext()).setTitle("⚠️ 最新报警记录").setItems(items) { _, which ->
            val record = fallHistory[which]
            aMap.animateCamera(CameraUpdateFactory.newLatLngZoom(LatLng(record.getDouble("latitude"), record.getDouble("longitude")), 18f))
        }.setPositiveButton("关闭", null).show()
    }

    // ========== 实时轨迹渲染 ==========

    private fun updateUI(lat: Double, lon: Double, status: String, timestamp: Long, address: String) {
        val latLng = LatLng(lat, lon)
        val timeStr = SimpleDateFormat("HH:mm:ss", Locale.getDefault()).format(Date(timestamp))

        var isValidPoint = true

        if (trackPoints.isNotEmpty() && lastTrackTimestamp > 0L) {
            val lastPoint = trackPoints.last()
            val distance = AMapUtils.calculateLineDistance(lastPoint, latLng)
            val timeDiffSec = (timestamp - lastTrackTimestamp) / 1000f

            if (timeDiffSec > 0) {
                val speed = distance / timeDiffSec
                if (speed > 15f) {
                    isValidPoint = false
                }
            }
        }

        if (isValidPoint) {
            tvTime.text = "最后更新：$timeStr\n当前位置：$address"
            trackPoints.add(latLng)
            lastTrackTimestamp = timestamp

            if (trackPolyline == null) {
                trackPolyline = aMap.addPolyline(PolylineOptions().addAll(trackPoints).width(15f).color(resources.getColor(R.color.accent, null)))
            } else trackPolyline?.points = trackPoints
        }

        if (status == "FALL") {
            tvStatus.text = "🚨 检测到跌倒！| 设备: ${currentDeviceId.takeLast(6)}"
            tvStatus.setTextColor(resources.getColor(R.color.status_danger, null))
        } else if (status == "SOS") {
            tvStatus.text = "🆘 盲杖发起主动求救！| 设备: ${currentDeviceId.takeLast(6)}"
            tvStatus.setTextColor(resources.getColor(R.color.status_danger, null))
        } else {
            tvStatus.text = "当前状态：正常行走 | 设备: ${currentDeviceId.takeLast(6)}"
            tvStatus.setTextColor(resources.getColor(R.color.status_safe, null))
        }

        if (blindCaneMarker == null) {
            blindCaneMarker = aMap.addMarker(MarkerOptions().position(latLng).title("盲杖当前位置").icon(BitmapDescriptorFactory.defaultMarker(BitmapDescriptorFactory.HUE_BLUE)))
            aMap.moveCamera(CameraUpdateFactory.newLatLngZoom(latLng, 16f))
        } else {
            blindCaneMarker?.position = latLng
            if (isValidPoint) aMap.animateCamera(CameraUpdateFactory.newLatLng(latLng))
        }
    }

    // ========== 模拟行走模式 ==========

    // 预设虚拟路线：模拟一段约1公里的步行路径（北京某区域）
    // 每个点为 [纬度, 经度]，间隔约5-15米，模拟正常步行
    private val simRoute = doubleArrayOf(
        // 起点
        39.98420, 116.30530,
        // 沿路直行
        39.98430, 116.30540,
        39.98440, 116.30552,
        39.98452, 116.30565,
        39.98465, 116.30578,
        39.98478, 116.30588,
        39.98492, 116.30598,
        39.98505, 116.30608,
        // 右转
        39.98512, 116.30622,
        39.98515, 116.30640,
        39.98516, 116.30658,
        39.98515, 116.30675,
        39.98514, 116.30692,
        // 直行
        39.98518, 116.30710,
        39.98522, 116.30728,
        39.98525, 116.30745,
        // 左转
        39.98532, 116.30758,
        39.98545, 116.30762,
        39.98558, 116.30760,
        39.98572, 116.30758,
        39.98585, 116.30755,
        // 直行
        39.98598, 116.30752,
        39.98610, 116.30750,
        39.98622, 116.30748,
        39.98635, 116.30745,
        // 右转
        39.98642, 116.30755,
        39.98645, 116.30772,
        39.98646, 116.30790,
        39.98645, 116.30808,
        // 左转
        39.98652, 116.30818,
        39.98665, 116.30822,
        39.98680, 116.30825,
        39.98695, 116.30828,
        39.98708, 116.30830,
        // 直行
        39.98722, 116.30832,
        39.98735, 116.30830,
        39.98748, 116.30828,
        39.98760, 116.30825,
        // 右转回走
        39.98765, 116.30812,
        39.98762, 116.30795,
        39.98758, 116.30778,
        39.98755, 116.30760,
        39.98750, 116.30745,
        // 绕回起点方向
        39.98738, 116.30735,
        39.98722, 116.30728,
        39.98705, 116.30722,
        39.98688, 116.30715,
        39.98672, 116.30708,
        39.98655, 116.30700,
        39.98640, 116.30692,
        39.98625, 116.30682,
        39.98610, 116.30672,
        39.98598, 116.30660,
        39.98585, 116.30648,
        39.98572, 116.30635,
        39.98558, 116.30622,
        39.98545, 116.30610,
        39.98532, 116.30598,
        39.98518, 116.30585,
        39.98505, 116.30572,
        39.98492, 116.30558,
        39.98480, 116.30545,
        // 回到起点附近
        39.98468, 116.30535,
        39.98455, 116.30528,
        39.98442, 116.30522,
        39.98430, 116.30518,
        39.98420, 116.30530
    )

    private fun toggleSimMode() {
        if (isSimMode) {
            stopSimMode()
        } else {
            startSimMode()
        }
    }

    private fun startSimMode() {
        if (currentDeviceId.isEmpty()) {
            Toast.makeText(requireContext(), "请先绑定设备", Toast.LENGTH_SHORT).show()
            return
        }

        isSimMode = true
        simStepIndex = 0

        // 停止真实轮询
        pollingTimer?.cancel()
        pollingTimer = null

        // 退出历史模式（如果在）
        if (isHistoryMode) {
            isHistoryMode = false
            fallHistory.clear()
            viewRedDot.visibility = View.GONE
        }

        // 更新按钮图标为停止
        view?.findViewById<android.widget.ImageButton>(R.id.btn_sim)?.setImageResource(R.drawable.ic_stop)

        // 重置地图状态
        resetMapState()

        tvStatus.text = "🎮 模拟行走中 | 设备: ${currentDeviceId.takeLast(6)}"
        tvStatus.setTextColor(resources.getColor(R.color.accent, null))

        // 每3秒生成一个虚拟位置点
        simTimer = Timer()
        simTimer?.scheduleAtFixedRate(object : TimerTask() {
            override fun run() {
                if (!isSimMode) return
                activity?.runOnUiThread { simNextStep() }
            }
        }, 0, 3000)

        Toast.makeText(requireContext(), "已开启模拟行走", Toast.LENGTH_SHORT).show()
    }

    private fun stopSimMode() {
        isSimMode = false
        simTimer?.cancel()
        simTimer = null

        // 恢复按钮图标为播放
        view?.findViewById<android.widget.ImageButton>(R.id.btn_sim)?.setImageResource(R.drawable.ic_sim)

        tvStatus.text = "当前状态：模拟已停止"
        tvStatus.setTextColor(resources.getColor(R.color.text_primary, null))

        // 恢复真实轮询
        startPollingCloud()

        Toast.makeText(requireContext(), "已停止模拟", Toast.LENGTH_SHORT).show()
    }

    // 将模拟位置上传到云端（与盲杖端数据格式一致，方便测试端到端流程）
    private fun uploadSimLocation(lat: Double, lon: Double, status: String) {
        if (currentDeviceId.isEmpty()) return
        val json = JSONObject().apply {
            put("action", "simulateLocation")
            put("deviceId", currentDeviceId)
            put("latitude", lat)
            put("longitude", lon)
            put("status", status)
        }
        val requestBody = json.toString().toRequestBody("application/json; charset=utf-8".toMediaType())
        val request = Request.Builder()
            .url(BuildConfig.STZX_API_URL)
            .post(requestBody)
            .withUserAuth(requireContext())
            .build()

        client.newCall(request).enqueue(object : Callback {
            override fun onFailure(call: Call, e: IOException) {
                Log.e("MapFragment", "模拟位置上传失败: ${e.message}")
            }
            override fun onResponse(call: Call, response: Response) {
                Log.d("MapFragment", "模拟位置上传成功: $currentDeviceId → $lat,$lon status=$status")
            }
        })
    }

    private fun simNextStep() {
        if (simStepIndex >= simRoute.size / 2) {
            // 路线走完，循环
            simStepIndex = 0
        }

        val lat = simRoute[simStepIndex * 2]
        val lon = simRoute[simStepIndex * 2 + 1]
        val timestamp = System.currentTimeMillis()

        // 随机状态：90%正常，5%跌倒，5%SOS（偶尔触发报警测试）
        val rand = java.util.Random().nextInt(100)
        val status = when {
            rand < 5 -> "FALL"
            rand < 10 -> "SOS"
            else -> "Normal"
        }

        // 🌟 同步上传到云端：确保云端有测试数据，停止模拟后真实轮询也能查到
        uploadSimLocation(lat, lon, status)

        // 通过逆地理编码获取地址后更新UI
        fetchAddressFromAmap(lon, lat) { address ->
            activity?.runOnUiThread {
                if (isSimMode) {
                    updateUI(lat, lon, status, timestamp, address)
                    // 检查跌倒状态
                    val data = JSONObject()
                    data.put("status", status)
                    data.put("create_time", timestamp)
                    data.put("latitude", lat)
                    data.put("longitude", lon)
                    checkFallStatus(data, address)

                    // 模拟状态变化语音提示
                    if (status == "FALL") {
                        tvStatus.text = "🚨 模拟跌倒警报！"
                        tvStatus.setTextColor(resources.getColor(R.color.status_danger, null))
                        playAlertSound("FALL")
                        speakAlert("模拟测试：检测到跌倒！")
                    } else if (status == "SOS") {
                        tvStatus.text = "🆘 模拟主动求救！"
                        tvStatus.setTextColor(resources.getColor(R.color.status_danger, null))
                        playAlertSound("SOS")
                        speakAlert("模拟测试：主动求救！")
                    }
                }
            }
        }

        simStepIndex++
    }

    // ========== Fragment 生命周期与 MapView 同步 ==========

    override fun onResume() {
        super.onResume()
        mapView.onResume()
        // 每次回来时刷新设备列表（可能绑定了新设备）
        fetchDeviceList()
    }

    override fun onPause() {
        super.onPause()
        mapView.onPause()
        pollingTimer?.cancel()
        pollingTimer = null
        simTimer?.cancel()
        simTimer = null
    }

    override fun onDestroyView() {
        super.onDestroyView()
        mapView.onDestroy()
        pollingTimer?.cancel()
        simTimer?.cancel()
        // 释放 TTS 资源
        tts?.stop()
        tts?.shutdown()
        tts = null
    }

    override fun onSaveInstanceState(outState: Bundle) {
        super.onSaveInstanceState(outState)
        mapView.onSaveInstanceState(outState)
    }
}
