package com.ultron.phone

import android.content.Context
import java.io.File

/**
 * On-device GGUF inference via llama.cpp (CPU arm64-v8a).
 * Single loaded model at a time; unloading frees native memory cleanly before switching models.
 */
class LlamaEngine(private val context: Context) {
    interface TokenCallback {
        fun onToken(chunk: String)
    }

    @Volatile private var loadedPath: String? = null
    @Volatile private var loadedCtx: Int = 0
    @Volatile private var loadedAccelMode: Int = 0
    @Volatile private var loadedThreads: Int = 0
    @Volatile private var initialized = false

    @Synchronized
    private fun ensureInit() {
        if (initialized) return
        System.loadLibrary("ultron_llama")
        nativeInit(context.applicationInfo.nativeLibraryDir ?: "")
        initialized = true
    }

    /** Unload previous model before loading a new one, or on low memory / delete. */
    @Synchronized
    fun unload() {
        if (!initialized) return
        nativeUnload()
        loadedPath = null
        loadedCtx = 0
    }

    /**
     * Load [modelPath] with [contextSize] (>= 2048), [threads] (0 = auto), and [accelMode] (0 = auto, 1 = gpu, 2 = cpu).
     * Returns 0 on success, 1 on bad/unsupported file, 2 on OOM, 3 on missing backend.
     */
    @Synchronized
    fun load(modelPath: String, contextSize: Int, threads: Int = 0, accelMode: Int = 0): Int {
        val f = File(modelPath)
        if (!f.exists() || !f.isFile || !f.canRead()) return 1
        val targetCtx = contextSize.coerceAtLeast(2048)
        if (loadedPath == modelPath && loadedCtx == targetCtx && loadedThreads == threads && loadedAccelMode == accelMode) return 0
        ensureInit()
        // Always unload previous model before allocating the next one.
        unload()
        val rc = nativeLoad(modelPath, targetCtx, threads, accelMode)
        if (rc == 0) {
            loadedPath = modelPath
            loadedCtx = nativeContextSize().takeIf { it > 0 } ?: targetCtx
            loadedThreads = threads
            loadedAccelMode = accelMode
        } else {
            loadedPath = null
            loadedCtx = 0
        }
        return rc
    }

    fun isLoaded(modelPath: String, contextSize: Int): Boolean =
        loadedPath == modelPath && loadedCtx == contextSize.coerceAtLeast(2048)

    fun hasGpu(): Boolean = runCatching {
        ensureInit()
        nativeHasGpu()
    }.getOrDefault(false)

    fun gpuName(): String = runCatching {
        ensureInit()
        nativeGpuName()
    }.getOrDefault("")

    fun activeAccel(): String = if (initialized && loadedPath != null) nativeActiveAccel() else ""

    fun modelDescription(): String = if (initialized && loadedPath != null) nativeModelDesc() else ""

    fun actualContextSize(): Int = if (initialized && loadedPath != null) nativeContextSize() else 0

    fun lastError(): String = if (initialized) nativeLastError() else ""

    fun generate(
        roles: Array<String>,
        contents: Array<String>,
        maxTokens: Int,
        enableThinking: Boolean,
        onToken: (String) -> Unit,
    ): Int {
        ensureInit()
        return nativeGenerate(
            roles,
            contents,
            maxTokens,
            enableThinking,
            object : TokenCallback {
                override fun onToken(chunk: String) {
                    onToken(chunk)
                }
            },
        )
    }

    fun cancel() {
        if (initialized) nativeCancel()
    }

    fun shutdown() {
        if (!initialized) return
        nativeShutdown()
        loadedPath = null
        loadedCtx = 0
        initialized = false
    }

    private external fun nativeInit(nativeLibDir: String)
    private external fun nativeLoad(modelPath: String, requestedCtx: Int, requestedThreads: Int, accelMode: Int): Int
    private external fun nativeContextSize(): Int
    private external fun nativeModelDesc(): String
    private external fun nativeLastError(): String
    private external fun nativeHasGpu(): Boolean
    private external fun nativeGpuName(): String
    private external fun nativeActiveAccel(): String
    private external fun nativeGenerate(
        roles: Array<String>,
        contents: Array<String>,
        maxTokens: Int,
        enableThinking: Boolean,
        callback: TokenCallback,
    ): Int
    private external fun nativeCancel()
    private external fun nativeUnload()
    private external fun nativeShutdown()
}
