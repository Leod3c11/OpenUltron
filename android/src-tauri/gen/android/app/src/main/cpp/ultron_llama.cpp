#include <android/log.h>
#include <jni.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <new>
#include <sstream>
#include <string>
#include <vector>

#include "chat.h"
#include "common.h"
#include "llama.h"
#include "sampling.h"

#define LOG_TAG "UltronLlama"
#define LOGi(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGw(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGe(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

constexpr int N_THREADS_MIN = 2;
constexpr int N_THREADS_MAX = 6;
constexpr int N_THREADS_HEADROOM = 2;
constexpr int MIN_CONTEXT_SIZE = 2048;
constexpr int MAX_CONTEXT_SIZE = 32768;
constexpr int BATCH_SIZE = 512;
constexpr int PROMPT_HEADROOM = 64;

std::mutex g_mutex;
std::atomic<bool> g_cancel{false};
bool g_backend_ready = false;

llama_model *g_model = nullptr;
llama_context *g_context = nullptr;
common_batch g_batch;
common_chat_templates_ptr g_chat_templates;
common_sampler *g_sampler = nullptr;
int g_n_ctx = MIN_CONTEXT_SIZE;
std::string g_last_error;

void set_last_error(const std::string &msg) {
    if (!msg.empty()) g_last_error = msg;
}

void android_log_cb(enum ggml_log_level level, const char *text, void *) {
    if (!text) return;
    int prio = ANDROID_LOG_INFO;
    if (level == GGML_LOG_LEVEL_ERROR) {
        prio = ANDROID_LOG_ERROR;
        std::string s(text);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        if (!s.empty()) g_last_error = s;
    } else if (level == GGML_LOG_LEVEL_WARN) prio = ANDROID_LOG_WARN;
    else if (level == GGML_LOG_LEVEL_DEBUG) return;
    __android_log_write(prio, LOG_TAG, text);
}

void unload_locked() {
    if (g_sampler) {
        common_sampler_free(g_sampler);
        g_sampler = nullptr;
    }
    g_chat_templates.reset();
    g_batch = common_batch();
    if (g_context) {
        llama_free(g_context);
        g_context = nullptr;
    }
    if (g_model) {
        llama_model_free(g_model);
        g_model = nullptr;
    }
    g_n_ctx = MIN_CONTEXT_SIZE;
}

bool is_valid_utf8(const char *s) {
    if (!s) return true;
    const auto *b = reinterpret_cast<const unsigned char *>(s);
    while (*b) {
        int n = 0;
        if ((*b & 0x80) == 0x00) n = 1;
        else if ((*b & 0xE0) == 0xC0) n = 2;
        else if ((*b & 0xF0) == 0xE0) n = 3;
        else if ((*b & 0xF8) == 0xF0) n = 4;
        else return false;
        ++b;
        for (int i = 1; i < n; ++i) {
            if ((*b & 0xC0) != 0x80) return false;
            ++b;
        }
    }
    return true;
}

std::string jstring_to_std(JNIEnv *env, jstring js) {
    if (!js) return "";
    const char *raw = env->GetStringUTFChars(js, nullptr);
    if (!raw) return "";
    std::string out(raw);
    env->ReleaseStringUTFChars(js, raw);
    return out;
}

std::string format_fallback_chatml(const std::vector<common_chat_msg> &msgs) {
    std::ostringstream os;
    for (const auto &m : msgs) {
        os << "<|im_start|>" << m.role << "\n" << m.content << "<|im_end|>\n";
    }
    os << "<|im_start|>assistant\n";
    return os.str();
}

std::string format_prompt(
        const std::vector<common_chat_msg> &msgs,
        bool enable_thinking,
        std::vector<std::string> &stops) {
    stops.clear();
    if (g_chat_templates) {
        try {
            common_chat_templates_inputs inputs;
            inputs.messages = msgs;
            inputs.add_generation_prompt = true;
            inputs.use_jinja = true;
            inputs.enable_thinking = enable_thinking;
            auto params = common_chat_templates_apply(g_chat_templates.get(), inputs);
            stops = std::move(params.additional_stops);
            if (!params.prompt.parts.empty()) {
                return params.prompt.str();
            }
        } catch (const std::exception &e) {
            LOGw("Jinja chat template failed (%s); falling back", e.what());
        } catch (...) {
            LOGw("Jinja chat template failed; falling back");
        }
        try {
            common_chat_templates_inputs inputs;
            inputs.messages = msgs;
            inputs.add_generation_prompt = true;
            inputs.use_jinja = false;
            auto params = common_chat_templates_apply(g_chat_templates.get(), inputs);
            stops = std::move(params.additional_stops);
            if (!params.prompt.parts.empty()) {
                return params.prompt.str();
            }
        } catch (...) {
            LOGw("Legacy chat template failed; falling back to ChatML");
        }
    }
    return format_fallback_chatml(msgs);
}

bool ends_with(const std::string &s, const std::string &suffix) {
    return !suffix.empty() && s.size() >= suffix.size() &&
           s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

void ensure_cpu_backend_loaded(const std::string &lib_dir) {
    if (!lib_dir.empty()) {
        LOGi("Loading GGML backends from %s", lib_dir.c_str());
        ggml_backend_load_all_from_path(lib_dir.c_str());
    }
    if (ggml_backend_reg_count() > 0) return;

    // Fallback when native libs are loaded directly from APK without filesystem extraction.
    static constexpr const char *kCpuVariants[] = {
        "libggml-cpu-android_armv9.2_2.so",
        "libggml-cpu-android_armv9.2_1.so",
        "libggml-cpu-android_armv9.0_1.so",
        "libggml-cpu-android_armv8.6_1.so",
        "libggml-cpu-android_armv8.2_2.so",
        "libggml-cpu-android_armv8.2_1.so",
        "libggml-cpu-android_armv8.0_1.so",
        "libggml-cpu.so",
    };
    for (const char *soname : kCpuVariants) {
        if (ggml_backend_load(soname) != nullptr) {
            LOGi("Loaded GGML CPU backend by soname: %s", soname);
            break;
        }
    }
}

} // namespace

extern "C"
JNIEXPORT void JNICALL
Java_com_ultron_phone_LlamaEngine_nativeInit(JNIEnv *env, jobject, jstring jNativeLibDir) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_backend_ready) return;
    g_last_error.clear();
    llama_log_set(android_log_cb, nullptr);
    const std::string lib_dir = jstring_to_std(env, jNativeLibDir);
    ensure_cpu_backend_loaded(lib_dir);
    llama_backend_init();
    g_backend_ready = true;
    LOGi("llama.cpp backend ready (regs=%zu). System info: %s", ggml_backend_reg_count(), llama_print_system_info());
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_ultron_phone_LlamaEngine_nativeLastError(JNIEnv *env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return env->NewStringUTF(g_last_error.c_str());
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_ultron_phone_LlamaEngine_nativeLoad(
        JNIEnv *env,
        jobject,
        jstring jModelPath,
        jint requestedCtx,
        jint requestedThreads) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_cancel.store(false);
    g_last_error.clear();
    unload_locked();

    if (ggml_backend_reg_count() == 0) {
        set_last_error("No GGML CPU backend registered.");
        LOGe("%s", g_last_error.c_str());
        return 3;
    }

    const std::string path = jstring_to_std(env, jModelPath);
    if (path.empty()) {
        set_last_error("Empty model path.");
        return 1;
    }

    try {
        llama_model_params mparams = llama_model_default_params();
        mparams.n_gpu_layers = 0; // CPU-only unless verified GPU backend is explicitly configured

        g_model = llama_model_load_from_file(path.c_str(), mparams);
        if (!g_model) {
            if (g_last_error.empty()) set_last_error("llama_model_load_from_file returned null");
            LOGe("llama_model_load_from_file failed for %s: %s", path.c_str(), g_last_error.c_str());
            return 1;
        }

        const int trained_ctx = llama_model_n_ctx_train(g_model);
        int n_ctx = std::clamp(static_cast<int>(requestedCtx), MIN_CONTEXT_SIZE, MAX_CONTEXT_SIZE);
        if (trained_ctx > 0 && n_ctx > trained_ctx) {
            n_ctx = std::max(512, trained_ctx);
        }

        const int online_cpus = static_cast<int>(sysconf(_SC_NPROCESSORS_ONLN));
        int n_threads = requestedThreads > 0
                ? static_cast<int>(requestedThreads)
                : std::clamp(online_cpus - N_THREADS_HEADROOM, N_THREADS_MIN, N_THREADS_MAX);
        n_threads = std::clamp(n_threads, 1, 8);

        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx = static_cast<uint32_t>(n_ctx);
        cparams.n_batch = BATCH_SIZE;
        cparams.n_ubatch = BATCH_SIZE;
        cparams.n_threads = n_threads;
        cparams.n_threads_batch = n_threads;

        g_context = llama_init_from_model(g_model, cparams);
        if (!g_context) {
            set_last_error("llama_init_from_model returned null (insufficient memory for context)");
            LOGe("llama_init_from_model failed (likely insufficient memory for n_ctx=%d)", n_ctx);
            unload_locked();
            return 2;
        }

        g_n_ctx = n_ctx;
        g_batch = common_batch(g_context);
        g_chat_templates = common_chat_templates_init(g_model, "");

        common_params_sampling sparams;
        sparams.temp = 0.6f;
        sparams.top_k = 40;
        sparams.top_p = 0.95f;
        sparams.penalty_repeat = 1.08f;
        g_sampler = common_sampler_init(g_model, sparams);
        if (!g_sampler) {
            set_last_error("common_sampler_init returned null");
            unload_locked();
            return 2;
        }

        LOGi("Loaded GGUF model=%s n_ctx=%d threads=%d", path.c_str(), g_n_ctx, n_threads);
        return 0;
    } catch (const std::bad_alloc &e) {
        set_last_error(e.what());
        LOGe("OOM loading model: %s", e.what());
        unload_locked();
        return 2;
    } catch (const std::exception &e) {
        set_last_error(e.what());
        LOGe("Exception loading model: %s", e.what());
        unload_locked();
        return 1;
    } catch (...) {
        set_last_error("Unknown native exception loading model");
        LOGe("Unknown native failure loading model");
        unload_locked();
        return 1;
    }
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_ultron_phone_LlamaEngine_nativeContextSize(JNIEnv *, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_context ? g_n_ctx : 0;
}

extern "C"
JNIEXPORT jstring JNICALL
Java_com_ultron_phone_LlamaEngine_nativeModelDesc(JNIEnv *env, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_model) return env->NewStringUTF("");
    char buf[256] = {0};
    llama_model_desc(g_model, buf, sizeof(buf));
    return env->NewStringUTF(buf);
}

extern "C"
JNIEXPORT jint JNICALL
Java_com_ultron_phone_LlamaEngine_nativeGenerate(
        JNIEnv *env,
        jobject,
        jobjectArray jRoles,
        jobjectArray jContents,
        jint maxTokens,
        jboolean enableThinking,
        jobject callback) {
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_model || !g_context || !g_sampler) {
        return 3; // not loaded
    }

    g_cancel.store(false);

    try {
        const jsize count = env->GetArrayLength(jRoles);
        if (count <= 0 || env->GetArrayLength(jContents) != count) {
            return 4;
        }

        std::vector<common_chat_msg> msgs;
        msgs.reserve(static_cast<size_t>(count));
        for (jsize i = 0; i < count; ++i) {
            auto jRole = reinterpret_cast<jstring>(env->GetObjectArrayElement(jRoles, i));
            auto jContent = reinterpret_cast<jstring>(env->GetObjectArrayElement(jContents, i));
            common_chat_msg m;
            m.role = jstring_to_std(env, jRole);
            m.content = jstring_to_std(env, jContent);
            if (jRole) env->DeleteLocalRef(jRole);
            if (jContent) env->DeleteLocalRef(jContent);
            if (!m.role.empty()) {
                msgs.push_back(std::move(m));
            }
        }
        if (msgs.empty()) return 4;

        const int max_prompt_tokens = std::max(128, g_n_ctx - PROMPT_HEADROOM);
        std::vector<std::string> stops;
        std::string prompt = format_prompt(msgs, enableThinking == JNI_TRUE, stops);
        llama_tokens tokens = common_tokenize(g_context, prompt, true, true);

        // Trim oldest non-system conversation turns if prompt exceeds configured context window.
        while (static_cast<int>(tokens.size()) > max_prompt_tokens && msgs.size() > 2) {
            const size_t drop_idx = (msgs[0].role == "system") ? 1 : 0;
            if (drop_idx >= msgs.size() - 1) break;
            msgs.erase(msgs.begin() + static_cast<std::ptrdiff_t>(drop_idx));
            prompt = format_prompt(msgs, enableThinking == JNI_TRUE, stops);
            tokens = common_tokenize(g_context, prompt, true, true);
        }

        if (static_cast<int>(tokens.size()) > max_prompt_tokens) {
            const size_t keep = static_cast<size_t>(max_prompt_tokens);
            tokens.erase(tokens.begin(), tokens.end() - static_cast<std::ptrdiff_t>(keep));
        }

        if (tokens.empty()) return 4;

        llama_memory_clear(llama_get_memory(g_context), false);
        common_sampler_reset(g_sampler);

        for (size_t i = 0; i < tokens.size(); i += BATCH_SIZE) {
            if (g_cancel.load()) return 1;
            const int n_cur = std::min(static_cast<int>(tokens.size() - i), BATCH_SIZE);
            g_batch.clear();
            for (int j = 0; j < n_cur; ++j) {
                const bool want_logits = (i + static_cast<size_t>(j) == tokens.size() - 1);
                g_batch.add(tokens[i + static_cast<size_t>(j)], static_cast<llama_pos>(i) + j, 0, want_logits);
            }
            if (llama_process(g_context, LLAMA_PROCESS_TYPE_DECODE, g_batch.get()) != 0) {
                LOGe("llama_process failed on prompt decode");
                return 2;
            }
        }

        jclass cbClass = env->GetObjectClass(callback);
        jmethodID onTokenMethod = env->GetMethodID(cbClass, "onToken", "(Ljava/lang/String;)V");
        env->DeleteLocalRef(cbClass);
        if (!onTokenMethod) return 4;

        const llama_vocab *vocab = llama_model_get_vocab(g_model);
        const int budget = std::max(1, std::min(static_cast<int>(maxTokens), g_n_ctx - static_cast<int>(tokens.size()) - 4));
        llama_pos cur_pos = static_cast<llama_pos>(tokens.size());
        std::string utf8_buf;
        std::string full_generated;

        for (int step = 0; step < budget; ++step) {
            if (g_cancel.load()) return 1;

            const llama_token tok = common_sampler_sample(g_sampler, g_context, -1);
            common_sampler_accept(g_sampler, tok, true);

            if (llama_vocab_is_eog(vocab, tok)) {
                break;
            }

            std::string piece = common_token_to_piece(g_context, tok);
            utf8_buf += piece;
            full_generated += piece;

            bool hit_stop = false;
            for (const auto &s : stops) {
                if (ends_with(full_generated, s)) {
                    hit_stop = true;
                    break;
                }
            }
            if (hit_stop) {
                break;
            }

            if (is_valid_utf8(utf8_buf.c_str()) && !utf8_buf.empty()) {
                jstring jChunk = env->NewStringUTF(utf8_buf.c_str());
                if (jChunk) {
                    env->CallVoidMethod(callback, onTokenMethod, jChunk);
                    env->DeleteLocalRef(jChunk);
                }
                utf8_buf.clear();
                if (env->ExceptionCheck()) {
                    env->ExceptionClear();
                    return 1;
                }
            }

            g_batch.clear();
            g_batch.add(tok, cur_pos++, 0, true);
            if (llama_process(g_context, LLAMA_PROCESS_TYPE_DECODE, g_batch.get()) != 0) {
                LOGe("llama_process failed during generation");
                return 2;
            }
        }

        if (!utf8_buf.empty() && is_valid_utf8(utf8_buf.c_str())) {
            jstring jChunk = env->NewStringUTF(utf8_buf.c_str());
            if (jChunk) {
                env->CallVoidMethod(callback, onTokenMethod, jChunk);
                env->DeleteLocalRef(jChunk);
            }
        }

        return g_cancel.load() ? 1 : 0;
    } catch (const std::bad_alloc &e) {
        LOGe("OOM during generation: %s", e.what());
        return 2;
    } catch (const std::exception &e) {
        LOGe("Exception during generation: %s", e.what());
        return 2;
    } catch (...) {
        LOGe("Unknown native failure during generation");
        return 2;
    }
}

extern "C"
JNIEXPORT void JNICALL
Java_com_ultron_phone_LlamaEngine_nativeCancel(JNIEnv *, jobject) {
    g_cancel.store(true);
}

extern "C"
JNIEXPORT void JNICALL
Java_com_ultron_phone_LlamaEngine_nativeUnload(JNIEnv *, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_cancel.store(true);
    unload_locked();
}

extern "C"
JNIEXPORT void JNICALL
Java_com_ultron_phone_LlamaEngine_nativeShutdown(JNIEnv *, jobject) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_cancel.store(true);
    unload_locked();
    if (g_backend_ready) {
        llama_backend_free();
        g_backend_ready = false;
    }
}
