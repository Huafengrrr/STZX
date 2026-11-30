package com.example.myapplication1

import org.junit.Test

import org.junit.Assert.*

/**
 * Example local unit test, which will execute on the development machine (host).
 *
 * See [testing documentation](http://d.android.com/tools/testing).
 */
class ExampleUnitTest {
    @Test
    fun addition_isCorrect() {
        assertEquals(4, 2 + 2)
    }

    @Test
    fun pairingCode_keepsSixDigitsAndReadsEveryPosition() {
        val code = PairingCodeFormatter.normalize("12345")

        assertEquals("012345", code)
        val speech = PairingCodeFormatter.toSpeech(requireNotNull(code))
        assertTrue(speech.contains("第一位，零"))
        assertTrue(speech.contains("第六位，五"))
        assertTrue(speech.contains("零，一，二，三，四，五"))
    }

    @Test
    fun pairingCode_rejectsMissingOrOversizedValues() {
        assertNull(PairingCodeFormatter.normalize(""))
        assertNull(PairingCodeFormatter.normalize("1234567"))
    }
}
