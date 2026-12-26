package com.ultron.phone

import kotlin.math.roundToLong

enum class ModelBackend(val wireName: String) {
    LLAMACPP("llamacpp"),
    LITERTLM("litertlm"),
}

enum class MemoryRisk(val wireName: String) {
    OK("ok"),
    TIGHT("tight"),
    INSUFFICIENT("insufficient"),
}

data class LocalModelSpec(
    val id: String,
    val name: String,
    val family: String,
    val quantization: String,
    val backend: ModelBackend,
    val repo: String,
    val filename: String,
    val url: String,
    val sizeBytes: Long,
    val sha256: String,
    val license: String,
    val recommendedMinRamGb: Int,
    val estimatedRamMb: Int,
    val experimental: Boolean = false,
    val isDefault: Boolean = false,
    val supportsVision: Boolean = false,
    val warning: String = "",
)

object ModelCatalog {
    const val DEFAULT_MODEL_ID = "qwen3-8b"
    const val DEFAULT_CONTEXT_TOKENS = 2048
    const val MIN_CONTEXT_TOKENS = 2048
    const val MAX_CONTEXT_TOKENS = 8192

    val CONTEXT_OPTIONS = listOf(2048, 3072, 4096, 6144, 8192)

    val PRESETS: List<LocalModelSpec> = listOf(
        LocalModelSpec(
            id = "qwen3-8b",
            name = "Qwen3 8B",
            family = "Qwen3",
            quantization = "Q4_K_M",
            backend = ModelBackend.LLAMACPP,
            repo = "Qwen/Qwen3-8B-GGUF",
            filename = "Qwen3-8B-Q4_K_M.gguf",
            url = "https://huggingface.co/Qwen/Qwen3-8B-GGUF/resolve/7c41481f57cb95916b40956ab2f0b139b296d974/Qwen3-8B-Q4_K_M.gguf",
            sizeBytes = 5_027_783_488L,
            sha256 = "d98cdcbd03e17ce47681435b5150e34c1417f50b5c0019dd560e4882c5745785",
            license = "Apache-2.0",
            recommendedMinRamGb = 8,
            estimatedRamMb = 5800,
            isDefault = true,
            supportsVision = false,
        ),
        LocalModelSpec(
            id = "qwen3-4b",
            name = "Qwen3 4B",
            family = "Qwen3",
            quantization = "Q4_K_M",
            backend = ModelBackend.LLAMACPP,
            repo = "Qwen/Qwen3-4B-GGUF",
            filename = "Qwen3-4B-Q4_K_M.gguf",
            url = "https://huggingface.co/Qwen/Qwen3-4B-GGUF/resolve/bc640142c66e1fdd12af0bd68f40445458f3869b/Qwen3-4B-Q4_K_M.gguf",
            sizeBytes = 2_497_280_256L,
            sha256 = "7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5",
            license = "Apache-2.0",
            recommendedMinRamGb = 6,
            estimatedRamMb = 3200,
            supportsVision = false,
        ),
        LocalModelSpec(
            id = "qwen3-14b",
            name = "Qwen3 14B",
            family = "Qwen3",
            quantization = "Q4_K_M",
            backend = ModelBackend.LLAMACPP,
            repo = "Qwen/Qwen3-14B-GGUF",
            filename = "Qwen3-14B-Q4_K_M.gguf",
            url = "https://huggingface.co/Qwen/Qwen3-14B-GGUF/resolve/530227a7d994db8eca5ab5ced2fb692b614357fd/Qwen3-14B-Q4_K_M.gguf",
            sizeBytes = 9_001_752_960L,
            sha256 = "500a8806e85ee9c83f3ae08420295592451379b4f8cf2d0f41c15dffeb6b81f0",
            license = "Apache-2.0",
            recommendedMinRamGb = 12,
            estimatedRamMb = 10200,
            experimental = true,
            supportsVision = false,
            warning = "Experimental: ~9.0 GB file (~10.2 GB RAM). On 12 GB phones, close background apps and keep context at 2,048 tokens.",
        ),
        LocalModelSpec(
            id = "gemma-3-12b",
            name = "Gemma 3 12B",
            family = "Gemma 3",
            quantization = "Q4_K_M",
            backend = ModelBackend.LLAMACPP,
            repo = "ggml-org/gemma-3-12b-it-GGUF",
            filename = "gemma-3-12b-it-Q4_K_M.gguf",
            url = "https://huggingface.co/ggml-org/gemma-3-12b-it-GGUF/resolve/ec0cbabd8dbff316f659876a50202295c3c4a314/gemma-3-12b-it-Q4_K_M.gguf",
            sizeBytes = 7_300_574_976L,
            sha256 = "7bb69bff3f48a7b642355d64a90e481182a7794707b3133890646b1efa778ff5",
            license = "Gemma Terms of Use",
            recommendedMinRamGb = 10,
            estimatedRamMb = 8400,
            supportsVision = false,
            warning = "Large model (~7.3 GB, text-only without visual projector). Close background apps before loading.",
        ),
        LocalModelSpec(
            id = "gemma-4-e2b",
            name = "Gemma 4 E2B",
            family = "Gemma 4",
            quantization = "LiteRT-LM",
            backend = ModelBackend.LITERTLM,
            repo = "litert-community/gemma-4-E2B-it-litert-lm",
            filename = "gemma-4-E2B-it.litertlm",
            url = "https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/c6a1202a829ddd234650c1adaebfa7215c935c8b/gemma-4-E2B-it.litertlm",
            sizeBytes = 2_481_831_936L,
            sha256 = "3bbd6af6e175fec302cf1a0ebbbf13a0dd15a446215e20abec980042d9f27415",
            license = "Apache-2.0",
            recommendedMinRamGb = 6,
            estimatedRamMb = 3000,
            supportsVision = true,
        ),
        LocalModelSpec(
            id = "gemma-4-e4b",
            name = "Gemma 4 E4B",
            family = "Gemma 4",
            quantization = "LiteRT-LM",
            backend = ModelBackend.LITERTLM,
            repo = "litert-community/gemma-4-E4B-it-litert-lm",
            filename = "gemma-4-E4B-it.litertlm",
            url = "https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/resolve/b36a48015f01c40eb6f973fc4dd3b7e67d1f734e/gemma-4-E4B-it.litertlm",
            sizeBytes = 3_486_040_064L,
            sha256 = "5fe10535721076d52470ace26f54952b1648fbbaf5e56f707e5432a74dc5bd1d",
            license = "Apache-2.0",
            recommendedMinRamGb = 8,
            estimatedRamMb = 3800,
            supportsVision = true,
        ),
        LocalModelSpec(
            id = "qwen3.5-4b-litert",
            name = "Qwen3.5 4B (LiteRT-LM)",
            family = "Qwen3.5",
            quantization = "LiteRT-LM INT4",
            backend = ModelBackend.LITERTLM,
            repo = "litert-community/Qwen3.5-4B",
            filename = "Qwen3.5-4B_mixed_int4.litertlm",
            url = "https://huggingface.co/litert-community/Qwen3.5-4B/resolve/598393e9548d831df216fe6b528be305769f1119/Qwen3.5-4B_mixed_int4.litertlm",
            sizeBytes = 2_754_166_784L,
            sha256 = "878e5d1926ecc4930e24c62de43a7038edeeb0c57446231086b139892984a5fd",
            license = "Apache-2.0",
            recommendedMinRamGb = 6,
            estimatedRamMb = 3600,
            supportsVision = false,
        ),
        LocalModelSpec(
            id = "qwen3-1.7b-litert",
            name = "Qwen3 1.7B (LiteRT-LM)",
            family = "Qwen3",
            quantization = "LiteRT-LM INT8",
            backend = ModelBackend.LITERTLM,
            repo = "litert-community/Qwen3-1.7B",
            filename = "Qwen3_1.7B.litertlm",
            url = "https://huggingface.co/litert-community/Qwen3-1.7B/resolve/3e71fdc616e563401dead2e0992fbf39c79390f6/Qwen3_1.7B.litertlm",
            sizeBytes = 1_754_890_240L,
            sha256 = "e40599625f3e446d6522674586a40566d6a3a117af608f6e9ea46ac86d326461",
            license = "Apache-2.0",
            recommendedMinRamGb = 6,
            estimatedRamMb = 2900,
            supportsVision = false,
        ),
        LocalModelSpec(
            id = "qwen2.5-1.5b-litert",
            name = "Qwen2.5 1.5B (LiteRT-LM)",
            family = "Qwen2.5",
            quantization = "LiteRT-LM Q8",
            backend = ModelBackend.LITERTLM,
            repo = "litert-community/Qwen2.5-1.5B-Instruct",
            filename = "Qwen2.5-1.5B-Instruct_multi-prefill-seq_q8_ekv4096.litertlm",
            url = "https://huggingface.co/litert-community/Qwen2.5-1.5B-Instruct/resolve/60257f9f1d00ca1f24cc5ce3b829b4139be1ca2b/Qwen2.5-1.5B-Instruct_multi-prefill-seq_q8_ekv4096.litertlm",
            sizeBytes = 1_597_922_856L,
            sha256 = "c4a9b7289365ab80fe599b844b77ad253eb3c53fb0e5d963d699146a6f01255e",
            license = "Apache-2.0",
            recommendedMinRamGb = 4,
            estimatedRamMb = 2400,
            supportsVision = false,
        ),
        LocalModelSpec(
            id = "phi-4-mini-litert",
            name = "Phi-4 Mini (LiteRT-LM)",
            family = "Phi-4",
            quantization = "LiteRT-LM Q8",
            backend = ModelBackend.LITERTLM,
            repo = "litert-community/Phi-4-mini-instruct",
            filename = "Phi-4-mini-instruct_multi-prefill-seq_q8_ekv4096.litertlm",
            url = "https://huggingface.co/litert-community/Phi-4-mini-instruct/resolve/56afc01737f19f1b3fc9713be1f9cc859e4684b6/Phi-4-mini-instruct_multi-prefill-seq_q8_ekv4096.litertlm",
            sizeBytes = 3_910_090_752L,
            sha256 = "7764d4deb53800578307be33039476b38a6c370fff71bedb3c0552563e23ab02",
            license = "MIT",
            recommendedMinRamGb = 8,
            estimatedRamMb = 4500,
            supportsVision = false,
        ),
    )

    fun byId(id: String): LocalModelSpec? = PRESETS.firstOrNull { it.id == id }

    fun normalizeContextTokens(requested: Int): Int =
        requested.coerceIn(MIN_CONTEXT_TOKENS, MAX_CONTEXT_TOKENS)

    /** Checks the 4-byte "GGUF" file signature so non-GGUF files fail fast on import. */
    fun isGgufMagic(header: ByteArray): Boolean =
        header.size >= 4 &&
            header[0] == 'G'.code.toByte() &&
            header[1] == 'G'.code.toByte() &&
            header[2] == 'U'.code.toByte() &&
            header[3] == 'F'.code.toByte()

    fun sanitizeImportedName(rawName: String): String {
        val base = rawName.substringAfterLast('/').substringAfterLast('\\').trim()
        val clean = base.replace(Regex("""[^A-Za-z0-9._ -]"""), "_").trim()
        val withExt = if (clean.lowercase().endsWith(".gguf")) clean else "${clean.ifEmpty { "model" }}.gguf"
        return withExt.take(96)
    }

    fun kvAndScratchBytes(contextTokens: Int): Long {
        val ctx = normalizeContextTokens(contextTokens)
        val kvAndScratchMb = 380L + (ctx.toLong() * 140L) / 1024L
        return kvAndScratchMb * 1_048_576L
    }

    /**
     * Conservative memory estimate: model weights (mmap-backed pages + runtime buffers) + KV cache scaling with context.
     */
    fun estimateRequiredRamBytes(fileSizeBytes: Long, contextTokens: Int): Long {
        val weightsWithRuntime = (fileSizeBytes * 1.06).roundToLong()
        return weightsWithRuntime + kvAndScratchBytes(contextTokens)
    }

    fun assessMemory(
        totalRamBytes: Long,
        availRamBytes: Long,
        fileSizeBytes: Long,
        contextTokens: Int,
    ): MemoryRisk {
        if (totalRamBytes <= 0L || fileSizeBytes <= 0L) return MemoryRisk.OK
        val needed = estimateRequiredRamBytes(fileSizeBytes, contextTokens)
        val runtimeNeed = kvAndScratchBytes(contextTokens)
        // Hard guard 1: model footprint exceeds 92% of physical device RAM.
        if (needed > (totalRamBytes * 0.92).roundToLong()) return MemoryRisk.INSUFFICIENT
        // Android ActivityManager.availMem excludes reclaimable kernel page cache and cached background apps.
        // Because GGUF weights are mmap-backed, Android reclaims ~35% of total RAM cleanly under memory pressure.
        val reclaimableHeadroom = (totalRamBytes * 0.35).roundToLong().coerceAtLeast(1_600_000_000L)
        if (availRamBytes > 0L && availRamBytes < runtimeNeed + 500_000_000L) return MemoryRisk.INSUFFICIENT
        if (availRamBytes > 0L && needed > availRamBytes + reclaimableHeadroom) return MemoryRisk.INSUFFICIENT
        if (availRamBytes > 0L && needed > availRamBytes) return MemoryRisk.TIGHT
        if (needed > (totalRamBytes * 0.72).roundToLong()) return MemoryRisk.TIGHT
        return MemoryRisk.OK
    }
}
