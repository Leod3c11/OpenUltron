package com.ultron.phone

import android.app.Activity
import android.app.ActivityManager
import android.app.DownloadManager
import android.content.ClipboardManager
import android.content.ContentValues
import android.content.Context
import android.content.Intent
import android.net.Uri
import android.os.Build
import android.provider.MediaStore
import android.provider.OpenableColumns
import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import android.util.Base64
import android.util.Log
import androidx.activity.result.ActivityResult
import app.tauri.annotation.ActivityCallback
import app.tauri.annotation.Command
import app.tauri.annotation.InvokeArg
import app.tauri.annotation.TauriPlugin
import app.tauri.plugin.Channel
import app.tauri.plugin.Invoke
import app.tauri.plugin.JSArray
import app.tauri.plugin.JSObject
import app.tauri.plugin.Plugin
import com.google.ai.edge.litertlm.Backend
import com.google.ai.edge.litertlm.Content
import com.google.ai.edge.litertlm.Contents
import com.google.ai.edge.litertlm.ConversationConfig
import com.google.ai.edge.litertlm.Engine
import com.google.ai.edge.litertlm.EngineConfig
import com.google.ai.edge.litertlm.Message
import com.google.ai.edge.litertlm.SamplerConfig
import java.io.File
import java.io.FileOutputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.KeyStore
import java.security.MessageDigest
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap
import java.util.concurrent.Executors
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec
import kotlinx.coroutines.runBlocking
import org.json.JSONArray
import org.json.JSONObject

@InvokeArg
class SaveQrArgs {
    var png: String = "" // base64
}

@InvokeArg
class CloudArgs {
    var url: String = ""
    var key: String = ""
    var body: String = ""
    lateinit var onData: Channel
}

@InvokeArg
class Turn {
    var role: String = ""
    var text: String = ""
}

@InvokeArg
class GemmaArgs {
    var system: String = ""
    var turns: Array<Turn> = emptyArray()
    var ask: String = ""
    var image: String = "" // base64 JPEG
    lateinit var onData: Channel
}

@InvokeArg
class LocalAskArgs {
    var modelId: String = ""
    var system: String = ""
    var turns: Array<Turn> = emptyArray()
    var ask: String = ""
    var image: String = "" // base64 JPEG
    var maxTokens: Int = 512
    var enableThinking: Boolean = false
    lateinit var onData: Channel
}

@InvokeArg
class ModelIdArgs {
    var id: String = ""
    var allowMetered: Boolean = false
}

@InvokeArg
class ModelSelectArgs {
    var id: String = ""
    var contextTokens: Int = ModelCatalog.DEFAULT_CONTEXT_TOKENS
}

@InvokeArg
class ModelAccelArgs {
    var accelMode: String = "auto"
    var cpuThreads: Int = 0
}

@InvokeArg
class OpenArgs {
    var page: String = ""
}

@InvokeArg
class VaultArgs {
    var data: String = ""
}

private data class ImportedModel(
    val id: String,
    val name: String,
    val filename: String,
    val path: String,
    val sizeBytes: Long,
)

/**
 * Ultron's brain on the phone, without the PC:
 * - Local GGUF models (Qwen3 4B/8B/14B, Gemma 3 12B, imported GGUF) via llama.cpp (CPU arm64-v8a).
 * - Local Gemma 4 E2B (.litertlm) via LiteRT-LM (text + vision).
 * - Optional cloud AI relay when online providers are explicitly enabled by the user.
 */
@TauriPlugin
class BrainPlugin(private val activity: Activity) : Plugin(activity) {
    private val work = Executors.newCachedThreadPool()
    @Volatile private var stopNow: () -> Unit = {}

    private fun text(channel: Channel, text: String) = channel.send(JSObject().apply { put("text", text) })
    private fun end(channel: Channel) = channel.send(JSObject().apply { put("end", true) })

    // ---------------------------------------------------------------- cloud
    @Command
    fun cloud(invoke: Invoke) {
        val args = invoke.parseArgs(CloudArgs::class.java)
        val uri = Uri.parse(args.url)
        if (uri.scheme != "https" || uri.authority !in CLOUDS || uri.path?.endsWith("/chat/completions") != true)
            return invoke.reject("Not an AI service Ultron knows")
        work.execute {
            var c: HttpURLConnection? = null
            try {
                c = URL(args.url).openConnection() as HttpURLConnection
                val conn = c
                stopNow = { work.execute { conn.disconnect() } }
                conn.instanceFollowRedirects = false // the key goes nowhere else
                conn.connectTimeout = 10_000
                conn.readTimeout = 30_000
                conn.requestMethod = "POST"
                conn.doOutput = true
                conn.setRequestProperty("Content-Type", "application/json")
                conn.setRequestProperty("Authorization", "Bearer ${args.key}")
                conn.outputStream.use { it.write(args.body.toByteArray()) }
                if (conn.responseCode != 200) return@execute invoke.reject("${conn.responseCode}")
                conn.inputStream.bufferedReader().forEachLine { if (it.isNotEmpty()) text(args.onData, it) }
                end(args.onData)
                invoke.resolve()
            } catch (e: Exception) {
                invoke.reject(e.javaClass.simpleName) // never the message: it may hold the address
            } finally {
                c?.disconnect()
            }
        }
    }

    @Command
    fun aistop(invoke: Invoke) {
        llamaEngine.cancel()
        stopNow()
        invoke.resolve()
    }

    // ---------------------------------------------------------------- local models & engines
    private val legacyPrefs = activity.getSharedPreferences("gemma", Context.MODE_PRIVATE)
    private val modelPrefs = activity.getSharedPreferences("local_models", Context.MODE_PRIVATE)
    private val downloads = activity.getSystemService(Context.DOWNLOAD_SERVICE) as DownloadManager
    private val lock = Any()

    // LiteRT-LM (Gemma 4 E2B)
    private var litertEngine: Engine? = null
    private var litertCtx: Int = 0
    private var onGpu = false

    // llama.cpp (Qwen3 / Gemma 3 / imported GGUF)
    private val llamaEngine by lazy { LlamaEngine(activity.applicationContext) }
    private val checkingIds = ConcurrentHashMap.newKeySet<String>()

    private fun baseDir(): File = activity.getExternalFilesDir(null) ?: activity.filesDir
    private fun modelsDir(): File = File(baseDir(), "models").apply { mkdirs() }
    private fun importedDir(): File = File(modelsDir(), "imported").apply { mkdirs() }
    private fun legacyGemmaFile(): File = File(baseDir(), "gemma.litertlm")

    private fun modelFileFor(spec: LocalModelSpec): File {
        val primary = File(modelsDir(), spec.filename)
        if (spec.id == "gemma-4-e2b" && !primary.exists() && legacyGemmaFile().exists()) {
            return legacyGemmaFile()
        }
        return primary
    }

    private fun partFileFor(spec: LocalModelSpec): File = File(modelsDir(), "${spec.filename}.part")

    private fun clearPartsFor(spec: LocalModelSpec) {
        modelsDir().listFiles { f ->
            f.name == "${spec.filename}.part" ||
                (f.name.startsWith(spec.filename.substringBeforeLast('.')) && f.name.endsWith(".part"))
        }?.forEach { it.delete() }
        if (spec.id == "gemma-4-e2b") {
            baseDir().listFiles { f -> f.name.endsWith(".part") }?.forEach { it.delete() }
        }
    }

    private fun readImported(): List<ImportedModel> {
        val raw = modelPrefs.getString(KEY_IMPORTED, null) ?: return emptyList()
        return runCatching {
            val arr = JSONArray(raw)
            (0 until arr.length()).mapNotNull { idx ->
                val o = arr.optJSONObject(idx) ?: return@mapNotNull null
                val path = o.optString("path")
                if (path.isBlank() || !File(path).exists()) return@mapNotNull null
                ImportedModel(
                    id = o.optString("id"),
                    name = o.optString("name"),
                    filename = o.optString("filename"),
                    path = path,
                    sizeBytes = File(path).length().coerceAtLeast(o.optLong("sizeBytes", 0L)),
                )
            }
        }.getOrDefault(emptyList())
    }

    private fun writeImported(list: List<ImportedModel>) {
        val arr = JSONArray()
        for (m in list) {
            arr.put(
                JSONObject()
                    .put("id", m.id)
                    .put("name", m.name)
                    .put("filename", m.filename)
                    .put("path", m.path)
                    .put("sizeBytes", m.sizeBytes),
            )
        }
        modelPrefs.edit().putString(KEY_IMPORTED, arr.toString()).commit()
    }

    private fun activeModelId(): String {
        val saved = modelPrefs.getString(KEY_ACTIVE_MODEL, null)
        if (!saved.isNullOrBlank()) return saved
        // Upgrade path: keep existing legacy Gemma 4 download active if already present and nothing else downloaded.
        if (legacyGemmaFile().exists() || File(modelsDir(), "gemma-4-E2B-it.litertlm").exists()) {
            return "gemma-4-e2b"
        }
        return ModelCatalog.DEFAULT_MODEL_ID
    }

    private fun contextTokens(): Int =
        ModelCatalog.normalizeContextTokens(modelPrefs.getInt(KEY_CONTEXT_TOKENS, ModelCatalog.DEFAULT_CONTEXT_TOKENS))

    private fun accelMode(): String =
        when (modelPrefs.getString(KEY_ACCEL_MODE, "auto")) {
            "gpu" -> "gpu"
            "cpu" -> "cpu"
            else -> "auto"
        }

    private fun accelModeInt(mode: String = accelMode()): Int = when (mode) {
        "gpu" -> 1
        "cpu" -> 2
        else -> 0
    }

    private fun cpuThreads(): Int =
        modelPrefs.getInt(KEY_CPU_THREADS, 0).let { if (it in 1..8) it else 0 }

    private fun memInfo(): ActivityManager.MemoryInfo = ActivityManager.MemoryInfo().also {
        (activity.getSystemService(Context.ACTIVITY_SERVICE) as ActivityManager).getMemoryInfo(it)
    }

    /** Always unloads both engines before switching models, acceleration, or context window. */
    private fun unloadAllLocked() {
        runCatching { litertEngine?.close() }
        litertEngine = null
        litertCtx = 0
        runCatching { llamaEngine.unload() }
    }

    private fun strike() = legacyPrefs.edit().putInt(GPU_STRIKES, legacyPrefs.getInt(GPU_STRIKES, 0) + 1).commit()
    private fun clearStrikes() {
        if (legacyPrefs.getInt(GPU_STRIKES, 0) != 0) legacyPrefs.edit().putInt(GPU_STRIKES, 0).apply()
    }
    private fun noGpu() = legacyPrefs.edit().putInt(GPU_STRIKES, 2).commit()

    private fun ensureLitertEngineLocked(modelFile: File, maxTokens: Int): Engine {
        litertEngine?.let {
            if (litertCtx == maxTokens) return it
            runCatching { it.close() }
            litertEngine = null
        }
        // Never keep llama.cpp resident alongside LiteRT-LM.
        runCatching { llamaEngine.unload() }
        fun start(b: Backend) = Engine(
            EngineConfig(modelFile.path, b, visionBackend = b, maxNumTokens = maxTokens.coerceAtLeast(2048), cacheDir = activity.cacheDir.path),
        ).also { it.initialize() }

        val mode = accelMode()
        if (mode == "gpu") clearStrikes()
        if (mode != "cpu" && (mode == "gpu" || legacyPrefs.getInt(GPU_STRIKES, 0) < 2)) {
            strike()
            try {
                return start(Backend.GPU()).also {
                    litertEngine = it
                    litertCtx = maxTokens
                    onGpu = true
                    clearStrikes()
                }
            } catch (_: Throwable) {
                if (mode == "auto") noGpu()
            }
        }
        return start(Backend.CPU()).also {
            litertEngine = it
            litertCtx = maxTokens
            onGpu = false
        }
    }

    private fun downloadIdKey(id: String) = "dl_id_$id"
    private fun failedKey(id: String) = "dl_err_$id"

    private fun verifyPresetDownload(spec: LocalModelSpec, downloadedFile: File) {
        if (!checkingIds.add(spec.id)) return
        work.execute {
            try {
                val sha = MessageDigest.getInstance("SHA-256")
                downloadedFile.inputStream().use { f ->
                    val buf = ByteArray(1 shl 20)
                    while (true) {
                        val n = f.read(buf)
                        if (n < 0) break
                        sha.update(buf, 0, n)
                    }
                }
                val digest = sha.digest().joinToString("") { "%02x".format(it) }
                val target = File(modelsDir(), spec.filename)
                if (digest == spec.sha256) {
                    if (target.exists()) target.delete()
                    val moved = downloadedFile.renameTo(target) || runCatching {
                        downloadedFile.copyTo(target, overwrite = true)
                        downloadedFile.delete()
                        true
                    }.getOrDefault(false)
                    if (moved) {
                        modelPrefs.edit().remove(failedKey(spec.id)).commit()
                    } else {
                        modelPrefs.edit().putString(failedKey(spec.id), "Could not save verified model file.").commit()
                    }
                } else {
                    downloadedFile.delete()
                    modelPrefs.edit().putString(failedKey(spec.id), "Checksum mismatch. Please download again.").commit()
                }
            } catch (e: Exception) {
                Log.w("Ultron", "Verify ${spec.id}", e)
                modelPrefs.edit().putString(failedKey(spec.id), "Verification failed: ${e.message ?: "IO error"}").commit()
            } finally {
                val dlId = modelPrefs.getLong(downloadIdKey(spec.id), -1L)
                if (dlId >= 0) {
                    downloads.remove(dlId)
                    modelPrefs.edit().remove(downloadIdKey(spec.id)).commit()
                }
                checkingIds.remove(spec.id)
            }
        }
    }

    private fun presetState(spec: LocalModelSpec, mem: ActivityManager.MemoryInfo, ctx: Int): JSObject {
        val file = modelFileFor(spec)
        var state = "none"
        var downloadedBytes = if (file.exists()) file.length() else 0L
        var progress = if (file.exists()) 1.0 else 0.0
        var error = modelPrefs.getString(failedKey(spec.id), "") ?: ""

        if (file.exists()) {
            state = "ready"
            error = ""
        } else if (spec.id in checkingIds) {
            state = "checking"
            progress = 1.0
        } else {
            val dlId = modelPrefs.getLong(downloadIdKey(spec.id), -1L)
            if (dlId >= 0) {
                downloads.query(DownloadManager.Query().setFilterById(dlId)).use { q ->
                    if (q.moveToFirst()) {
                        val soFar = q.getLong(q.getColumnIndexOrThrow(DownloadManager.COLUMN_BYTES_DOWNLOADED_SO_FAR)).coerceAtLeast(0L)
                        val total = q.getLong(q.getColumnIndexOrThrow(DownloadManager.COLUMN_TOTAL_SIZE_BYTES)).let {
                            if (it > 0L) it else spec.sizeBytes
                        }
                        downloadedBytes = soFar
                        progress = (soFar.toDouble() / total.coerceAtLeast(1L)).coerceIn(0.0, 1.0)
                        when (q.getInt(q.getColumnIndexOrThrow(DownloadManager.COLUMN_STATUS))) {
                            DownloadManager.STATUS_SUCCESSFUL -> {
                                val localUri = q.getString(q.getColumnIndexOrThrow(DownloadManager.COLUMN_LOCAL_URI))
                                val at = localUri?.let { Uri.parse(it).path }?.let { File(it) }
                                if (at != null && at.exists()) {
                                    verifyPresetDownload(spec, at)
                                    state = "checking"
                                } else {
                                    state = "failed"
                                    error = "Downloaded file could not be opened."
                                }
                            }
                            DownloadManager.STATUS_FAILED -> {
                                state = "failed"
                                if (error.isBlank()) error = "Download failed. Check Wi-Fi or storage and try again."
                            }
                            DownloadManager.STATUS_PAUSED -> state = "waiting"
                            else -> state = "loading"
                        }
                    } else if (error.isNotBlank()) {
                        state = "failed"
                    }
                }
            } else if (error.isNotBlank()) {
                state = "failed"
            }
        }

        val risk = ModelCatalog.assessMemory(mem.totalMem, mem.availMem, spec.sizeBytes, ctx)
        return JSObject().apply {
            put("id", spec.id)
            put("name", spec.name)
            put("family", spec.family)
            put("quantization", spec.quantization)
            put("backend", spec.backend.wireName)
            put("repo", spec.repo)
            put("filename", spec.filename)
            put("sizeBytes", spec.sizeBytes)
            put("downloadedBytes", downloadedBytes)
            put("progress", progress)
            put("state", state)
            put("license", spec.license)
            put("experimental", spec.experimental)
            put("isDefault", spec.isDefault)
            put("supportsVision", spec.supportsVision)
            put("warning", spec.warning)
            put("recommendedMinRamGb", spec.recommendedMinRamGb)
            put("estimatedRamMb", spec.estimatedRamMb)
            put("memoryRisk", risk.wireName)
            put("imported", false)
            put("error", error)
        }
    }

    private fun importedState(m: ImportedModel, mem: ActivityManager.MemoryInfo, ctx: Int): JSObject {
        val risk = ModelCatalog.assessMemory(mem.totalMem, mem.availMem, m.sizeBytes, ctx)
        return JSObject().apply {
            put("id", m.id)
            put("name", m.name)
            put("family", "GGUF")
            put("quantization", "Custom")
            put("backend", ModelBackend.LLAMACPP.wireName)
            put("repo", "Local file")
            put("filename", m.filename)
            put("sizeBytes", m.sizeBytes)
            put("downloadedBytes", m.sizeBytes)
            put("progress", 1.0)
            put("state", "ready")
            put("license", "User-provided")
            put("experimental", false)
            put("isDefault", false)
            put("supportsVision", false)
            put("warning", "Imported GGUF model (text-only).")
            put("recommendedMinRamGb", 6)
            put("estimatedRamMb", (ModelCatalog.estimateRequiredRamBytes(m.sizeBytes, ctx) / 1_048_576L).toInt())
            put("memoryRisk", risk.wireName)
            put("imported", true)
            put("error", "")
        }
    }

    @Command
    fun modelsstate(invoke: Invoke) {
        val mem = memInfo()
        val ctx = contextTokens()
        val activeId = activeModelId()
        val mode = accelMode()
        val threads = cpuThreads()
        val vulkanGpu = llamaEngine.hasGpu()
        val vulkanGpuName = llamaEngine.gpuName()
        val activeAccel = llamaEngine.activeAccel().ifBlank {
            if (litertEngine != null) {
                if (onGpu) "LiteRT-LM GPU (ML Drift)" else "LiteRT-LM CPU (XNNPack)"
            } else {
                ""
            }
        }
        val list = JSArray()
        for (spec in ModelCatalog.PRESETS) {
            list.put(presetState(spec, mem, ctx))
        }
        for (imp in readImported()) {
            list.put(importedState(imp, mem, ctx))
        }
        val out = JSObject().apply {
            put("activeModelId", activeId)
            put("contextTokens", ctx)
            put("totalRamBytes", mem.totalMem)
            put("availRamBytes", mem.availMem)
            put("freeStorageBytes", baseDir().usableSpace)
            put("lowMemory", false)
            put(
                "hardware",
                JSObject().apply {
                    put("abi", Build.SUPPORTED_ABIS.firstOrNull() ?: "unknown")
                    put("accelMode", mode)
                    put("cpuThreads", threads)
                    put(
                        "llamaBackend",
                        if (vulkanGpu) "Vulkan GPU ($vulkanGpuName) + CPU (arm64-v8a)" else "CPU (arm64-v8a NEON/KleidiAI)",
                    )
                    put("gpuAvailable", true)
                    put("gpuName", vulkanGpuName)
                    put("activeBackend", activeAccel)
                    put("gpuVerified", vulkanGpu || onGpu)
                    put(
                        "gpuNote",
                        if (vulkanGpu) {
                            "GPU Vulkan detectada ($vulkanGpuName) para GGUF e ML Drift GPU / XNNPack CPU para modelos LiteRT-LM."
                        } else {
                            "LiteRT-LM suporta GPU (ML Drift) e CPU (XNNPack); modelos GGUF usam CPU ARMv8/v9 (KleidiAI/NEON) com fallback automático."
                        },
                    )
                },
            )
            put("models", list)
        }
        invoke.resolve(out)
    }

    @Command
    fun modelaccel(invoke: Invoke) {
        val args = invoke.parseArgs(ModelAccelArgs::class.java)
        val mode = when (args.accelMode.lowercase()) {
            "gpu" -> "gpu"
            "cpu" -> "cpu"
            else -> "auto"
        }
        val threads = args.cpuThreads.coerceIn(0, 8)
        work.execute {
            synchronized(lock) {
                unloadAllLocked()
                modelPrefs.edit()
                    .putString(KEY_ACCEL_MODE, mode)
                    .putInt(KEY_CPU_THREADS, threads)
                    .commit()
                if (mode != "cpu") clearStrikes()
            }
            invoke.resolve(
                JSObject().apply {
                    put("accelMode", mode)
                    put("cpuThreads", threads)
                },
            )
        }
    }

    @Command
    fun modeldownload(invoke: Invoke) {
        val args = invoke.parseArgs(ModelIdArgs::class.java)
        val spec = ModelCatalog.byId(args.id) ?: return invoke.reject("Unknown model: ${args.id}")
        val dir = baseDir()
        val prevId = modelPrefs.getLong(downloadIdKey(spec.id), -1L)
        if (prevId >= 0) downloads.remove(prevId)
        clearPartsFor(spec)

        val needBytes = spec.sizeBytes + 500_000_000L
        if (dir.usableSpace < needBytes) {
            val needGb = "%.1f".format(needBytes / 1_000_000_000.0)
            return invoke.reject("${spec.name} needs $needGb GB of free storage. Free some space and try again.")
        }

        val req = DownloadManager.Request(Uri.parse(spec.url))
            .setTitle("${spec.name} for Ultron")
            .setDestinationInExternalFilesDir(activity, null, "models/${spec.filename}.part")
            .setAllowedOverMetered(args.allowMetered)
        val enqueued = downloads.enqueue(req)
        modelPrefs.edit()
            .putLong(downloadIdKey(spec.id), enqueued)
            .remove(failedKey(spec.id))
            .commit()
        if (spec.id == "gemma-4-e2b") {
            legacyPrefs.edit().remove(GPU_STRIKES).remove(FAILED).commit()
        }
        invoke.resolve()
    }

    @Command
    fun modelcancel(invoke: Invoke) {
        val args = invoke.parseArgs(ModelIdArgs::class.java)
        val spec = ModelCatalog.byId(args.id) ?: return invoke.reject("Unknown model: ${args.id}")
        work.execute {
            val dlId = modelPrefs.getLong(downloadIdKey(spec.id), -1L)
            if (dlId >= 0) downloads.remove(dlId)
            clearPartsFor(spec)
            modelPrefs.edit().remove(downloadIdKey(spec.id)).remove(failedKey(spec.id)).commit()
            invoke.resolve()
        }
    }

    @Command
    fun modelimport(invoke: Invoke) {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "*/*"
            addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION)
        }
        try {
            startActivityForResult(invoke, intent, "onGgufPicked")
        } catch (_: Exception) {
            invoke.reject("Could not open Android's file picker.")
        }
    }

    @ActivityCallback
    private fun onGgufPicked(invoke: Invoke, result: ActivityResult) {
        if (result.resultCode != Activity.RESULT_OK) return invoke.reject("cancelled")
        val uri = result.data?.data ?: return invoke.reject("No file selected")
        work.execute {
            val cr = activity.contentResolver
            var displayName = "model.gguf"
            var reportedSize = -1L
            cr.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME, OpenableColumns.SIZE), null, null, null)?.use { c ->
                if (c.moveToFirst()) {
                    val nameIdx = c.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    val sizeIdx = c.getColumnIndex(OpenableColumns.SIZE)
                    if (nameIdx >= 0) displayName = c.getString(nameIdx) ?: displayName
                    if (sizeIdx >= 0 && !c.isNull(sizeIdx)) reportedSize = c.getLong(sizeIdx)
                }
            }

            if (reportedSize > 0L && baseDir().usableSpace < reportedSize + 300_000_000L) {
                return@execute invoke.reject("Not enough free storage to import this GGUF model.")
            }

            val id = "import-${UUID.randomUUID().toString().take(8)}"
            val cleanFile = ModelCatalog.sanitizeImportedName(displayName)
            val dest = File(importedDir(), "${id}_$cleanFile")
            try {
                cr.openInputStream(uri)?.use { input ->
                    val header = ByteArray(4)
                    var readHeader = 0
                    while (readHeader < 4) {
                        val n = input.read(header, readHeader, 4 - readHeader)
                        if (n < 0) break
                        readHeader += n
                    }
                    if (readHeader < 4 || !ModelCatalog.isGgufMagic(header)) {
                        return@execute invoke.reject("The selected file is not a valid GGUF model.")
                    }
                    FileOutputStream(dest).use { out ->
                        out.write(header, 0, readHeader)
                        val buf = ByteArray(1 shl 20)
                        while (true) {
                            val n = input.read(buf)
                            if (n < 0) break
                            out.write(buf, 0, n)
                        }
                    }
                } ?: return@execute invoke.reject("Could not read the selected file.")

                val size = dest.length()
                val label = cleanFile.removeSuffix(".gguf").removeSuffix(".GGUF")
                val entry = ImportedModel(id = id, name = label, filename = cleanFile, path = dest.path, sizeBytes = size)
                val updated = readImported() + entry
                writeImported(updated)
                invoke.resolve(
                    JSObject().apply {
                        put("id", entry.id)
                        put("name", entry.name)
                        put("filename", entry.filename)
                        put("sizeBytes", entry.sizeBytes)
                    },
                )
            } catch (e: Exception) {
                dest.delete()
                Log.w("Ultron", "Import GGUF failed", e)
                invoke.reject("Could not import GGUF file: ${e.message ?: "IO error"}")
            }
        }
    }

    @Command
    fun modelselect(invoke: Invoke) {
        val args = invoke.parseArgs(ModelSelectArgs::class.java)
        val requestedCtx = ModelCatalog.normalizeContextTokens(args.contextTokens)
        val resolved = resolveModelEntry(args.id) ?: return invoke.reject("Unknown model: ${args.id}")
        work.execute {
            synchronized(lock) {
                unloadAllLocked()
                modelPrefs.edit()
                    .putString(KEY_ACTIVE_MODEL, resolved.id)
                    .putInt(KEY_CONTEXT_TOKENS, requestedCtx)
                    .commit()
            }
            val mem = memInfo()
            val size = resolved.file.takeIf { it.exists() }?.length() ?: resolved.expectedBytes
            val risk = ModelCatalog.assessMemory(mem.totalMem, mem.availMem, size, requestedCtx)
            val warning = when (risk) {
                MemoryRisk.INSUFFICIENT -> "Insufficient free RAM for ${resolved.name} at $requestedCtx tokens. Close background apps, reduce context to 2,048 tokens, or choose a smaller model."
                MemoryRisk.TIGHT -> "Memory is tight for ${resolved.name}. Keep context at 2,048 tokens and close heavy apps."
                MemoryRisk.OK -> ""
            }
            invoke.resolve(
                JSObject().apply {
                    put("activeModelId", resolved.id)
                    put("contextTokens", requestedCtx)
                    put("memoryRisk", risk.wireName)
                    put("warning", warning)
                },
            )
        }
    }

    @Command
    fun modeldelete(invoke: Invoke) {
        val args = invoke.parseArgs(ModelIdArgs::class.java)
        work.execute {
            synchronized(lock) {
                if (activeModelId() == args.id) {
                    unloadAllLocked()
                }
                val spec = ModelCatalog.byId(args.id)
                if (spec != null) {
                    val dlId = modelPrefs.getLong(downloadIdKey(spec.id), -1L)
                    if (dlId >= 0) downloads.remove(dlId)
                    clearPartsFor(spec)
                    modelFileFor(spec).delete()
                    if (spec.id == "gemma-4-e2b") {
                        legacyGemmaFile().delete()
                        legacyPrefs.edit().clear().commit()
                    }
                    modelPrefs.edit().remove(downloadIdKey(spec.id)).remove(failedKey(spec.id)).commit()
                } else {
                    val all = readImported()
                    val target = all.firstOrNull { it.id == args.id }
                    if (target != null) {
                        File(target.path).delete()
                        writeImported(all.filterNot { it.id == args.id })
                    }
                }
                if (activeModelId() == args.id) {
                    modelPrefs.edit().putString(KEY_ACTIVE_MODEL, ModelCatalog.DEFAULT_MODEL_ID).commit()
                }
            }
            invoke.resolve()
        }
    }

    private data class ResolvedModel(
        val id: String,
        val name: String,
        val backend: ModelBackend,
        val file: File,
        val expectedBytes: Long,
        val supportsVision: Boolean,
    )

    private fun resolveModelEntry(modelId: String): ResolvedModel? {
        val id = modelId.ifBlank { activeModelId() }
        ModelCatalog.byId(id)?.let { spec ->
            return ResolvedModel(spec.id, spec.name, spec.backend, modelFileFor(spec), spec.sizeBytes, spec.supportsVision)
        }
        readImported().firstOrNull { it.id == id }?.let { imp ->
            return ResolvedModel(imp.id, imp.name, ModelBackend.LLAMACPP, File(imp.path), imp.sizeBytes, false)
        }
        return null
    }

    @Command
    fun localwarm(invoke: Invoke) {
        val resolved = resolveModelEntry(activeModelId())
        if (resolved == null || !resolved.file.exists()) {
            invoke.resolve()
            return
        }
        val ctx = contextTokens()
        val threads = cpuThreads()
        val accel = accelModeInt()
        work.execute {
            try {
                synchronized(lock) {
                    if (resolved.backend == ModelBackend.LITERTLM) {
                        ensureLitertEngineLocked(resolved.file, ctx)
                    } else {
                        runCatching { litertEngine?.close() }
                        litertEngine = null
                        llamaEngine.load(resolved.file.path, ctx, threads, accel)
                    }
                }
            } catch (t: Throwable) {
                Log.w("Ultron", "localwarm ${resolved.id}", t)
            }
        }
        invoke.resolve()
    }

    @Command
    fun localask(invoke: Invoke) {
        val args = invoke.parseArgs(LocalAskArgs::class.java)
        val resolved = resolveModelEntry(args.modelId)
            ?: return invoke.reject("No local model selected.")
        if (!resolved.file.exists()) {
            return invoke.reject("${resolved.name} is not downloaded on this phone yet.")
        }
        if (args.image.isNotEmpty() && !resolved.supportsVision) {
            return invoke.reject("${resolved.name} does not support image input (no multimodal projector). Switch to Gemma 4 E2B, Gemma 4 E4B, or an online vision model.")
        }
        val ctx = contextTokens()

        if (resolved.backend == ModelBackend.LITERTLM) {
            runLitertInference(resolved, ctx, args.system, args.turns, args.ask, args.image, args.onData, invoke)
        } else {
            runLlamaInference(resolved, ctx, args, invoke)
        }
    }

    private fun runLlamaInference(resolved: ResolvedModel, ctx: Int, args: LocalAskArgs, invoke: Invoke) {
        val threads = cpuThreads()
        val accel = accelModeInt()
        work.execute {
            var stopped = false
            stopNow = {
                stopped = true
                llamaEngine.cancel()
            }
            try {
                synchronized(lock) {
                    runCatching { litertEngine?.close() }
                    litertEngine = null
                    litertCtx = 0

                    val rc = llamaEngine.load(resolved.file.path, ctx, threads, accel)
                    if (rc == 2) {
                        val detail = llamaEngine.lastError().takeIf { it.isNotBlank() }?.let { " [$it]" } ?: ""
                        llamaEngine.unload()
                        return@execute invoke.reject(
                            "Out of memory loading ${resolved.name} with $ctx context tokens. Close other apps, lower context to 2,048, or pick a smaller model.$detail",
                        )
                    }
                    if (rc == 3) {
                        val detail = llamaEngine.lastError().takeIf { it.isNotBlank() }?.let { " ($it)" } ?: ""
                        llamaEngine.unload()
                        return@execute invoke.reject("GGML CPU backend could not be initialized on this device$detail.")
                    }
                    if (rc != 0) {
                        val detail = llamaEngine.lastError().takeIf { it.isNotBlank() }?.let { ": $it" } ?: ""
                        llamaEngine.unload()
                        return@execute invoke.reject("${resolved.name} could not be loaded (unsupported or damaged GGUF file$detail).")
                    }
                    if (stopped) return@execute invoke.reject("Stopped")

                    val roles = ArrayList<String>()
                    val contents = ArrayList<String>()
                    if (args.system.isNotBlank()) {
                        roles.add("system")
                        contents.add(args.system)
                    }
                    for (t in args.turns) {
                        if (t.text.isBlank()) continue
                        roles.add(if (t.role == "assistant") "assistant" else "user")
                        contents.add(t.text)
                    }
                    roles.add("user")
                    contents.add(args.ask)

                    val genRc = llamaEngine.generate(
                        roles.toTypedArray(),
                        contents.toTypedArray(),
                        args.maxTokens.coerceIn(64, 1500),
                        args.enableThinking,
                    ) { chunk ->
                        if (chunk.isNotEmpty()) text(args.onData, chunk)
                    }
                    if (stopped || genRc == 1) {
                        return@execute invoke.reject("Stopped")
                    }
                    if (genRc == 2) {
                        llamaEngine.unload()
                        return@execute invoke.reject("Ran out of memory while generating. Lower context to 2,048 tokens or switch to a smaller model.")
                    }
                    if (genRc != 0) {
                        return@execute invoke.reject("${resolved.name} could not finish the reply.")
                    }
                }
                end(args.onData)
                invoke.resolve()
            } catch (_: OutOfMemoryError) {
                synchronized(lock) { llamaEngine.unload() }
                invoke.reject("Not enough memory for ${resolved.name}. Close background apps or pick a smaller model.")
            } catch (t: Throwable) {
                Log.w("Ultron", "LlamaCpp", t)
                invoke.reject(if (stopped) "Stopped" else "${resolved.name} couldn't run on this phone right now.")
            } finally {
                stopNow = {}
            }
        }
    }

    private fun runLitertInference(
        resolved: ResolvedModel,
        ctx: Int,
        system: String,
        turns: Array<Turn>,
        ask: String,
        image: String,
        onData: Channel,
        invoke: Invoke,
    ) {
        work.execute {
            var stopped = false
            var spoke = false
            stopNow = { stopped = true }
            try {
                fun reply() = synchronized(lock) {
                    val eng = ensureLitertEngineLocked(resolved.file, ctx)
                    val chat = ConversationConfig(
                        systemInstruction = Contents.of(system),
                        initialMessages = turns.map { if (it.role == "assistant") Message.model(it.text) else Message.user(it.text) },
                        samplerConfig = SamplerConfig(topK = 40, topP = 0.95, temperature = 0.6),
                    )
                    eng.createConversation(chat).use { c ->
                        stopNow = { stopped = true; c.cancelProcess() }
                        if (stopped) throw InterruptedException()
                        val askList = buildList {
                            if (image.isNotEmpty()) add(Content.ImageBytes(Base64.decode(image, Base64.DEFAULT)))
                            add(Content.Text(ask))
                        }
                        if (onGpu) strike()
                        runBlocking {
                            c.sendMessageAsync(Contents.of(askList)).collect {
                                if (!spoke && onGpu) clearStrikes()
                                spoke = true
                                text(onData, it.toString())
                            }
                        }
                        stopNow = {}
                    }
                }
                try {
                    reply()
                } catch (e: Throwable) {
                    if (stopped || spoke || !onGpu) throw e
                    Log.w("Ultron", "Gemma on the graphics chip", e)
                    synchronized(lock) { noGpu(); litertEngine?.close(); litertEngine = null }
                    reply()
                }
                end(onData)
                invoke.resolve()
            } catch (_: OutOfMemoryError) {
                synchronized(lock) { unloadAllLocked() }
                invoke.reject("Not enough memory for ${resolved.name}. Close other apps and try again.")
            } catch (e: Throwable) {
                if (stopped && onGpu) clearStrikes()
                Log.w("Ultron", "Gemma", e)
                invoke.reject(if (stopped) "Stopped" else "${resolved.name} couldn't run on this phone. Close other apps and try again.")
            } finally {
                stopNow = {}
            }
        }
    }

    // Legacy Gemma commands kept compatible
    @Command
    fun gemmawarm(invoke: Invoke) {
        val resolved = resolveModelEntry("gemma-4-e2b")
        if (resolved != null && resolved.file.exists()) {
            work.execute {
                try { synchronized(lock) { ensureLitertEngineLocked(resolved.file, contextTokens()) } }
                catch (e: Throwable) { Log.w("Ultron", "Gemma", e) }
            }
        }
        invoke.resolve()
    }

    @Command
    fun gemma(invoke: Invoke) {
        val args = invoke.parseArgs(GemmaArgs::class.java)
        val resolved = resolveModelEntry("gemma-4-e2b")
        if (resolved == null || !resolved.file.exists()) return invoke.reject("Gemma is not on this phone yet")
        runLitertInference(resolved, contextTokens(), args.system, args.turns, args.ask, args.image, args.onData, invoke)
    }

    @Command
    fun gemmaget(invoke: Invoke) {
        val spec = ModelCatalog.byId("gemma-4-e2b")!!
        val dir = baseDir()
        val prevId = modelPrefs.getLong(downloadIdKey(spec.id), -1L)
        if (prevId >= 0) downloads.remove(prevId)
        clearPartsFor(spec)
        if (dir.usableSpace < spec.sizeBytes + 500_000_000L) return invoke.reject("Gemma needs 3 GB of free space. Clear some and try again.")
        val r = DownloadManager.Request(Uri.parse(spec.url))
            .setTitle("Gemma for Ultron")
            .setDestinationInExternalFilesDir(activity, null, "models/${spec.filename}.part")
            .setAllowedOverMetered(false)
        val dlId = downloads.enqueue(r)
        modelPrefs.edit().putLong(downloadIdKey(spec.id), dlId).remove(failedKey(spec.id)).commit()
        legacyPrefs.edit().putLong(ID, dlId).remove(GPU_STRIKES).remove(FAILED).commit()
        invoke.resolve()
    }

    @Command
    fun gemmastatus(invoke: Invoke) {
        val spec = ModelCatalog.byId("gemma-4-e2b")!!
        val st = presetState(spec, memInfo(), contextTokens())
        val out = JSObject().apply {
            put("lowMemory", memInfo().totalMem < 5_500_000_000L)
            put("done", st.optDouble("progress", 0.0))
            put("state", st.optString("state", "none"))
        }
        invoke.resolve(out)
    }

    @Command
    fun gemmadelete(invoke: Invoke) {
        val spec = ModelCatalog.byId("gemma-4-e2b")!!
        work.execute {
            synchronized(lock) {
                unloadAllLocked()
                val dlId = modelPrefs.getLong(downloadIdKey(spec.id), -1L)
                if (dlId >= 0) downloads.remove(dlId)
                clearPartsFor(spec)
                modelFileFor(spec).delete()
                legacyGemmaFile().delete()
                legacyPrefs.edit().clear().commit()
                modelPrefs.edit().remove(downloadIdKey(spec.id)).remove(failedKey(spec.id)).commit()
            }
            invoke.resolve()
        }
    }

    // ------------------------------------------------------- getting a key
    @Command
    fun open(invoke: Invoke) {
        val url = PAGES[invoke.parseArgs(OpenArgs::class.java).page] ?: return invoke.reject("Unknown page")
        try {
            activity.startActivity(Intent(Intent.ACTION_VIEW, Uri.parse(url)))
            invoke.resolve()
        } catch (_: Exception) {
            invoke.reject("No browser on this phone. Open $url on another device.")
        }
    }

    @Command
    fun saveqr(invoke: Invoke) {
        val png = Base64.decode(invoke.parseArgs(SaveQrArgs::class.java).png, Base64.DEFAULT)
        if (Build.VERSION.SDK_INT < 29) return invoke.reject("This Android can't save it from here. Take a screenshot instead.")
        work.execute {
            val gallery = activity.contentResolver
            val about = ContentValues().apply {
                put(MediaStore.Images.Media.DISPLAY_NAME, "Ultron-UPI-QR.png")
                put(MediaStore.Images.Media.MIME_TYPE, "image/png")
                put(MediaStore.Images.Media.RELATIVE_PATH, "Pictures/Ultron")
            }
            var file: Uri? = null
            try {
                file = gallery.insert(MediaStore.Images.Media.EXTERNAL_CONTENT_URI, about)!!
                gallery.openOutputStream(file)!!.use { it.write(png) }
                invoke.resolve()
            } catch (e: Exception) {
                Log.w("Ultron", "Saving the QR code", e)
                file?.let { gallery.delete(it, null, null) }
                invoke.reject("I couldn't save it. Take a screenshot instead.")
            }
        }
    }

    @Command
    fun paste(invoke: Invoke) {
        activity.runOnUiThread {
            val clip = (activity.getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager).primaryClip
            val out = JSObject()
            out.put("text", clip?.takeIf { it.itemCount > 0 }?.getItemAt(0)?.coerceToText(activity)?.toString() ?: "")
            invoke.resolve(out)
        }
    }

    // ------------------------------------------------------- encrypted key vault
    private val vaultPrefs by lazy { activity.getSharedPreferences("ultron_vault", Context.MODE_PRIVATE) }
    private val vaultLock = Any()

    private fun vaultKey(): SecretKey {
        val ks = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        (ks.getKey(VAULT_ALIAS, null) as? SecretKey)?.let { return it }
        val gen = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        gen.init(
            KeyGenParameterSpec.Builder(VAULT_ALIAS, KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT)
                .setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setKeySize(256)
                .build(),
        )
        return gen.generateKey()
    }

    @Command
    fun vaultget(invoke: Invoke) {
        work.execute {
            synchronized(vaultLock) {
                val out = JSObject()
                try {
                    val ivB64 = vaultPrefs.getString(VAULT_IV, null)
                    val ctB64 = vaultPrefs.getString(VAULT_CT, null)
                    if (ivB64.isNullOrEmpty() || ctB64.isNullOrEmpty()) {
                        out.put("data", "")
                    } else {
                        val iv = Base64.decode(ivB64, Base64.NO_WRAP)
                        val ct = Base64.decode(ctB64, Base64.NO_WRAP)
                        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
                        cipher.init(Cipher.DECRYPT_MODE, vaultKey(), GCMParameterSpec(128, iv))
                        out.put("data", String(cipher.doFinal(ct), Charsets.UTF_8))
                    }
                    invoke.resolve(out)
                } catch (e: Exception) {
                    Log.w("Ultron", "Vault read", e)
                    out.put("data", "")
                    invoke.resolve(out)
                }
            }
        }
    }

    @Command
    fun vaultset(invoke: Invoke) {
        val args = invoke.parseArgs(VaultArgs::class.java)
        work.execute {
            synchronized(vaultLock) {
                try {
                    if (args.data.isEmpty()) {
                        vaultPrefs.edit().clear().commit()
                    } else {
                        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
                        cipher.init(Cipher.ENCRYPT_MODE, vaultKey())
                        val ct = cipher.doFinal(args.data.toByteArray(Charsets.UTF_8))
                        vaultPrefs.edit()
                            .putString(VAULT_IV, Base64.encodeToString(cipher.iv, Base64.NO_WRAP))
                            .putString(VAULT_CT, Base64.encodeToString(ct, Base64.NO_WRAP))
                            .commit()
                    }
                    invoke.resolve()
                } catch (e: Exception) {
                    Log.w("Ultron", "Vault write", e)
                    invoke.reject(e.javaClass.simpleName)
                }
            }
        }
    }

    override fun onDestroy() {
        if (onGpu) clearStrikes()
        work.execute {
            synchronized(lock) {
                unloadAllLocked()
                runCatching { llamaEngine.shutdown() }
            }
        }
        super.onDestroy()
    }

    private companion object {
        val CLOUDS = setOf("integrate.api.nvidia.com", "api.anthropic.com", "api.z.ai")
        val PAGES = mapOf(
            "openrouter" to "https://openrouter.ai/settings/keys",
            "nvidia" to "https://build.nvidia.com/settings/api-keys",
            "google" to "https://aistudio.google.com/apikey",
            "claude" to "https://platform.claude.com/settings/keys",
            "openai" to "https://platform.openai.com/api-keys",
            "star" to "https://github.com/codeWithNitish01/OpenUltron",
            "problem" to "https://github.com/codeWithNitish01/OpenUltron/issues/new",
            "releases" to "https://github.com/codeWithNitish01/OpenUltron/releases",
            "privacy" to "https://github.com/codeWithNitish01/OpenUltron#privacy",
            "credits" to "https://github.com/codeWithNitish01/OpenUltron/blob/main/android/CREDITS.md",
        )
        const val ID = "download"
        const val FAILED = "failed"
        const val GPU_STRIKES = "gpu_strikes"
        const val KEY_ACTIVE_MODEL = "active_model"
        const val KEY_CONTEXT_TOKENS = "context_tokens"
        const val KEY_IMPORTED = "imported_models"
        const val KEY_ACCEL_MODE = "accel_mode"
        const val KEY_CPU_THREADS = "cpu_threads"
        const val VAULT_ALIAS = "com.ultron.phone.vault"
        const val VAULT_IV = "iv"
        const val VAULT_CT = "ct"
    }
}
