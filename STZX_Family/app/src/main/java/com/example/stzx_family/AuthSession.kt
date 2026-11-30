package com.example.stzx_family

import android.content.Context
import okhttp3.Request

internal object AuthSession {
    private const val PREFS_NAME = "STZX_AUTH"
    private const val TOKEN_KEY = "USER_TOKEN"
    private const val EXPIRES_AT_KEY = "USER_TOKEN_EXPIRES_AT"

    fun save(context: Context, token: String, expiresIn: Long) {
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).edit()
            .putString(TOKEN_KEY, token)
            .putLong(EXPIRES_AT_KEY, System.currentTimeMillis() + expiresIn)
            .apply()
    }

    fun token(context: Context): String = context
        .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        .getString(TOKEN_KEY, "")
        .orEmpty()

    fun isValid(context: Context): Boolean {
        val prefs = context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        return !prefs.getString(TOKEN_KEY, "").isNullOrEmpty() &&
            prefs.getLong(EXPIRES_AT_KEY, 0) > System.currentTimeMillis()
    }

    fun clear(context: Context) {
        context.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).edit().clear().apply()
    }
}

internal fun Request.Builder.withUserAuth(context: Context): Request.Builder = apply {
    AuthSession.token(context).takeIf { it.isNotEmpty() }?.let {
        header("Authorization", "Bearer $it")
    }
}
