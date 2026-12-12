//go:build whisper

package embed

/*
#cgo CFLAGS: -I${SRCDIR}/../../third_party/ai/include
#cgo LDFLAGS: -L${SRCDIR}/../../third_party/ai/lib
#cgo LDFLAGS: -lllama -lggml -lggml-vulkan -lggml-cpu -lggml-base -lvulkan -lstdc++ -lm -lpthread -ldl
#include <stdlib.h>
#include <llama.h>
#include <ggml-backend.h>

static void quiet_log(enum ggml_log_level level, const char *text, void *user) { (void)level; (void)text; (void)user; }
static void init_backend(int quiet) {
	if (quiet) llama_log_set(quiet_log, NULL);
	llama_backend_init();
}

// The first discrete GPU, so a laptop's integrated GPU is not used (or split
// across) when a dedicated one exists. NULL-terminated, as llama.cpp expects.
static ggml_backend_dev_t gpu_devs[2];

static struct llama_model *load_model(const char *path, int use_gpu) {
	struct llama_model_params mp = llama_model_default_params();
	mp.n_gpu_layers = use_gpu ? -1 : 0;
	if (use_gpu) {
		gpu_devs[0] = NULL;
		for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
			ggml_backend_dev_t d = ggml_backend_dev_get(i);
			if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_GPU) { gpu_devs[0] = d; break; }
		}
		gpu_devs[1] = NULL;
		if (gpu_devs[0]) {
			mp.devices = gpu_devs;
			mp.split_mode = LLAMA_SPLIT_MODE_NONE;
			mp.main_gpu = 0;
		}
	}
	return llama_model_load_from_file(path, mp);
}

static struct llama_context *new_context(struct llama_model *m, int n_ctx, int threads) {
	struct llama_context_params cp = llama_context_default_params();
	cp.embeddings = true;
	cp.n_ctx = n_ctx;
	cp.n_batch = n_ctx;
	cp.n_ubatch = n_ctx; // non-causal models need the whole input in one ubatch
	cp.n_seq_max = 1;
	cp.n_threads = threads;
	cp.n_threads_batch = threads;
	return llama_init_from_model(m, cp);
}

// embed runs one text and copies its pooled embedding into out (n_out floats).
// Returns the number of tokens used, or a negative error.
static int embed_one(struct llama_context *ctx, const struct llama_model *m, const char *text, int text_len,
                     int max_tokens, float *out, int n_out) {
	const struct llama_vocab *vocab = llama_model_get_vocab(m);
	llama_token *toks = malloc(sizeof(llama_token) * max_tokens);
	if (!toks) return -1;
	int n = llama_tokenize(vocab, text, text_len, toks, max_tokens, true, true);
	if (n < 0) n = max_tokens; // too long: keep the first max_tokens tokens
	if (n == 0) { free(toks); return -2; }

	llama_memory_clear(llama_get_memory(ctx), true);
	struct llama_batch_ext *b = llama_batch_ext_init(ctx);
	if (!b) { free(toks); return -3; }
	for (int i = 0; i < n; i++) {
		int idx = llama_batch_ext_add_token(b, 0, toks[i]);
		if (idx < 0) { llama_batch_ext_free(b); free(toks); return -4; }
		llama_pos pos = i;
		llama_batch_ext_set_pos(b, idx, &pos);
		llama_batch_ext_set_output_embd(b, idx, true);
	}
	free(toks);
	int rc = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b);
	llama_batch_ext_free(b);
	if (rc < 0) return -5;
	const float *e = llama_get_embeddings_seq(ctx, 0);
	if (!e) return -6;
	for (int i = 0; i < n_out; i++) out[i] = e[i];
	return n;
}
*/
import "C"

import (
	"fmt"
	"os"
	"runtime"
	"sync"
	"time"
	"unsafe"
)

const maxTokens = 1024 // longer chunks are cut; chunks are built well under this

// Available reports whether the local engine is compiled in.
func Available() bool { return true }

var (
	mu        sync.Mutex
	initOnce  sync.Once
	model     *C.struct_llama_model
	lctx      *C.struct_llama_context
	loadedFor string
	nEmbd     int
	idleTimer *time.Timer
)

func load(path string) error {
	initOnce.Do(func() {
		quiet := C.int(1)
		if os.Getenv("WHATSAPP_MCP_EMBED_DEBUG") == "1" {
			quiet = 0
		}
		C.init_backend(quiet)
	})
	if model != nil && loadedFor == path {
		return nil
	}
	unloadLocked()
	if _, err := os.Stat(path); err != nil {
		return fmt.Errorf("embedding model: %w", err)
	}
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	gpu := C.int(1)
	if os.Getenv("WHATSAPP_MCP_EMBED_CPU") == "1" {
		gpu = 0
	}
	m := C.load_model(cpath, gpu)
	if m == nil && gpu == 1 {
		m = C.load_model(cpath, 0)
	}
	if m == nil {
		return fmt.Errorf("embedding model: failed to load %s", path)
	}
	threads := runtime.NumCPU() / 2
	if threads < 1 {
		threads = 1
	}
	c := C.new_context(m, maxTokens, C.int(threads))
	if c == nil {
		C.llama_model_free(m)
		return fmt.Errorf("embedding model: failed to create context")
	}
	model, lctx, loadedFor = m, c, path
	nEmbd = int(C.llama_model_n_embd_out(m))
	if nEmbd <= 0 {
		nEmbd = int(C.llama_model_n_embd(m))
	}
	return nil
}

func unloadLocked() {
	if lctx != nil {
		C.llama_free(lctx)
		lctx = nil
	}
	if model != nil {
		C.llama_model_free(model)
		model = nil
	}
	loadedFor = ""
}

// Unload frees the model and its GPU memory.
func Unload() {
	mu.Lock()
	defer mu.Unlock()
	if idleTimer != nil {
		idleTimer.Stop()
		idleTimer = nil
	}
	unloadLocked()
}

// Loaded reports whether a model is in memory.
func Loaded() bool {
	mu.Lock()
	defer mu.Unlock()
	return model != nil
}

// Embed returns one normalised Dim-sized vector per text. Texts should already
// carry their task prompt (see Prompt).
func Embed(modelPath string, texts []string) ([][]float32, error) {
	mu.Lock()
	defer mu.Unlock()
	defer func() {
		if d := idleUnloadAfter(); d > 0 {
			if idleTimer != nil {
				idleTimer.Stop()
			}
			idleTimer = time.AfterFunc(d, Unload)
		}
	}()
	if err := load(modelPath); err != nil {
		return nil, err
	}
	out := make([][]float32, len(texts))
	buf := make([]float32, nEmbd)
	for i, t := range texts {
		if t == "" {
			t = " "
		}
		ct := C.CString(t)
		n := C.embed_one(lctx, model, ct, C.int(len(t)), maxTokens, (*C.float)(unsafe.Pointer(&buf[0])), C.int(nEmbd))
		C.free(unsafe.Pointer(ct))
		if n < 0 {
			return nil, fmt.Errorf("embedding failed (code %d)", int(n))
		}
		v := make([]float32, nEmbd)
		copy(v, buf)
		out[i] = Truncate(v)
	}
	return out, nil
}
