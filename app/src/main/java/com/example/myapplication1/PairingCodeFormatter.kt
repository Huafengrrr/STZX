package com.example.myapplication1

internal object PairingCodeFormatter {
    private val digitNames = listOf("零", "一", "二", "三", "四", "五", "六", "七", "八", "九")
    private val positions = listOf("第一位", "第二位", "第三位", "第四位", "第五位", "第六位")

    fun normalize(rawCode: String): String? {
        val digits = rawCode.filter { it in '0'..'9' }
        return if (digits.isEmpty() || digits.length > 6) null else digits.padStart(6, '0')
    }

    fun toSpeech(code: String): String {
        require(code.length == 6 && code.all { it in '0'..'9' })
        val detailed = code.mapIndexed { index, digit ->
            "${positions[index]}，${digitNames[digit - '0']}"
        }.joinToString("。")
        val repeated = code.map { digitNames[it - '0'] }.joinToString("，")
        return "配对码共六位。$detailed。再重复一次，$repeated。请家属在亲友端输入这六位数字。"
    }
}
