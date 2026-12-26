package com.ultron.phone

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

class ModelCatalogTest {
    private val gib = 1_073_741_824L

    @Test
    fun `preset catalog has verified metadata and qwen3 8b default`() {
        val ids = ModelCatalog.PRESETS.map { it.id }
        assertEquals(
            listOf(
                "qwen3-8b",
                "qwen3-4b",
                "qwen3-14b",
                "gemma-3-12b",
                "gemma-4-e2b",
                "gemma-4-e4b",
                "qwen3.5-4b-litert",
                "qwen3-1.7b-litert",
                "qwen2.5-1.5b-litert",
                "phi-4-mini-litert",
            ),
            ids,
        )

        val defaultModel = ModelCatalog.byId(ModelCatalog.DEFAULT_MODEL_ID)!!
        assertTrue(defaultModel.isDefault)
        assertEquals("Qwen3 8B", defaultModel.name)
        assertEquals("Q4_K_M", defaultModel.quantization)
        assertEquals(ModelBackend.LLAMACPP, defaultModel.backend)
        assertFalse(defaultModel.supportsVision)

        val qwen14b = ModelCatalog.byId("qwen3-14b")!!
        assertTrue(qwen14b.experimental)
        assertTrue(qwen14b.warning.isNotBlank())

        for (spec in ModelCatalog.PRESETS) {
            assertTrue("Expected HuggingFace URL for ${spec.id}", spec.url.startsWith("https://huggingface.co/${spec.repo}/resolve/"))
            assertEquals("Expected 64-char sha256 for ${spec.id}", 64, spec.sha256.length)
            assertTrue("Expected non-blank license for ${spec.id}", spec.license.isNotBlank())
            if (spec.backend == ModelBackend.LLAMACPP) {
                assertFalse("GGUF preset ${spec.id} without mmproj must not claim vision support", spec.supportsVision)
            } else {
                val expectedVision = spec.id == "gemma-4-e2b" || spec.id == "gemma-4-e4b"
                assertEquals("Vision flag for ${spec.id}", expectedVision, spec.supportsVision)
            }
        }
    }

    @Test
    fun `context normalization enforces 2048 minimum`() {
        assertEquals(2048, ModelCatalog.DEFAULT_CONTEXT_TOKENS)
        assertEquals(2048, ModelCatalog.normalizeContextTokens(512))
        assertEquals(2048, ModelCatalog.normalizeContextTokens(2048))
        assertEquals(4096, ModelCatalog.normalizeContextTokens(4096))
        assertEquals(8192, ModelCatalog.normalizeContextTokens(32768))
    }

    @Test
    fun `gguf magic and imported filename sanitization`() {
        assertTrue(ModelCatalog.isGgufMagic(byteArrayOf('G'.code.toByte(), 'G'.code.toByte(), 'U'.code.toByte(), 'F'.code.toByte(), 3)))
        assertFalse(ModelCatalog.isGgufMagic(byteArrayOf('G'.code.toByte(), 'G'.code.toByte(), 'U'.code.toByte())))
        assertFalse(ModelCatalog.isGgufMagic("ZIP!".toByteArray()))

        assertEquals("my_custom_model.gguf", ModelCatalog.sanitizeImportedName("/storage/emulated/0/Download/my:custom*model"))
        assertEquals("qwen.gguf", ModelCatalog.sanitizeImportedName("C:\\temp\\qwen.gguf"))
    }

    @Test
    fun `memory assessment flags tight and insufficient allocations on 12gb device`() {
        val total12Gb = 12L * gib
        val free7Gb = 7L * gib
        assertEquals(
            MemoryRisk.OK,
            ModelCatalog.assessMemory(total12Gb, free7Gb, 2_500_000_000L, 2048),
        )
        assertEquals(
            MemoryRisk.TIGHT,
            ModelCatalog.assessMemory(total12Gb, 5L * gib, 5_027_783_488L, 4096),
        )
        assertEquals(
            MemoryRisk.INSUFFICIENT,
            ModelCatalog.assessMemory(total12Gb, 3L * gib, 9_001_752_960L, 8192),
        )
        // Regression: 12 GB phone reporting ~3.5 GiB uncached availMem still runs Qwen3 8B via mmap + page cache reclaim.
        val pocoTotal = (11.4 * gib).toLong()
        val pocoAvail = (3.5 * gib).toLong()
        assertEquals(
            MemoryRisk.TIGHT,
            ModelCatalog.assessMemory(pocoTotal, pocoAvail, 5_027_783_488L, 2048),
        )
    }
}
