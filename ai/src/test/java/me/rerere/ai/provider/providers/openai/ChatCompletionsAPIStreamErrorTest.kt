package me.rerere.ai.provider.providers.openai

import kotlinx.coroutines.TimeoutCancellationException
import kotlinx.coroutines.flow.collect
import kotlinx.coroutines.test.runTest
import kotlinx.coroutines.withTimeout
import me.rerere.ai.provider.Model
import me.rerere.ai.provider.ProviderSetting
import me.rerere.ai.provider.TextGenerationParams
import me.rerere.ai.ui.UIMessage
import me.rerere.ai.util.KeyRoulette
import okhttp3.OkHttpClient
import okhttp3.mockwebserver.MockResponse
import okhttp3.mockwebserver.MockWebServer
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test

/**
 * Regression test for issue #1575:
 * ChatCompletionsAPI.streamText throws errors inside OkHttp's SSE onEvent callback
 * instead of closing the Flow, causing the stream to hang forever.
 */
class ChatCompletionsAPIStreamErrorTest {

    @Test
    fun `stream should surface mid-stream SSE error event as Flow exception`() = runTest {
        val server = MockWebServer()
        server.enqueue(
            MockResponse()
                .setResponseCode(200)
                .setBody(
                    """
                    data: {"id":"chatcmpl-test","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","content":"hi"}}]}

                    data: {"error":{"message":"rate limit exceeded","type":"rate_limit_error","code":"rate_limit"}}

                    data: [DONE]

                    """.trimIndent().replace("\n", "\r\n")
                )
                .addHeader("Content-Type", "text/event-stream")
        )
        server.start()

        try {
            val api = ChatCompletionsAPI(OkHttpClient(), KeyRoulette.default())
            val flow = api.streamText(
                providerSetting = ProviderSetting.OpenAI(
                    baseUrl = server.url("/").toString(),
                    apiKey = "fake-key"
                ),
                messages = listOf(UIMessage.user("hello")),
                params = TextGenerationParams(model = Model(modelId = "gpt-4"))
            )

            try {
                withTimeout(2000) {
                    flow.collect()
                }
                fail("Expected the Flow to terminate with an error")
            } catch (e: TimeoutCancellationException) {
                // Buggy behavior: the error was thrown on OkHttp thread, Flow never closes.
                fail("Flow hung instead of surfacing the SSE error: ${e.message}")
            } catch (e: Exception) {
                // Expected behavior after the fix: the API error is propagated to the collector.
                assertTrue(
                    "Expected error message to contain 'rate limit', got: ${e.message}",
                    e.message?.contains("rate limit", ignoreCase = true) == true
                )
            }
        } finally {
            server.shutdown()
        }
    }
}
