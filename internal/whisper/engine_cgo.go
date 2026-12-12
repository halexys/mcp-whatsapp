//go:build whisper

package whisper

/*
#cgo CFLAGS: -I${SRCDIR}/../../third_party/ai/include
#cgo LDFLAGS: -L${SRCDIR}/../../third_party/ai/lib
#cgo LDFLAGS: -lwhisper -lggml -lggml-vulkan -lggml-cpu -lggml-base -lvulkan /usr/lib/x86_64-linux-gnu/libopus.a -lstdc++ -lm -lpthread -ldl
#include <stdlib.h>
#include <opus/opus.h>
#include <whisper.h>
#include <ggml-backend.h>

static void quiet_log(enum ggml_log_level level, const char *text, void *user) { (void)level; (void)text; (void)user; }
static void set_quiet_log(void) { whisper_log_set(quiet_log, NULL); }

// pick_gpu returns whisper's gpu_device index for the first discrete GPU, so a
// laptop with an integrated GPU listed first still uses the dedicated one.
static int pick_gpu(void) {
	int cnt = 0;
	for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
		enum ggml_backend_dev_type t = ggml_backend_dev_type(ggml_backend_dev_get(i));
		if (t == GGML_BACKEND_DEVICE_TYPE_GPU) return cnt;
		if (t == GGML_BACKEND_DEVICE_TYPE_IGPU) cnt++;
	}
	return 0;
}

static struct whisper_context *load_model(const char *path, int use_gpu, int gpu_device) {
	struct whisper_context_params p = whisper_context_default_params();
	p.use_gpu = use_gpu ? true : false;
	p.gpu_device = gpu_device >= 0 ? gpu_device : pick_gpu();
	p.flash_attn = use_gpu ? true : false;
	return whisper_init_from_file_with_params(path, p);
}

static int run_full(struct whisper_context *ctx, const float *pcm, int n, const char *lang, int threads) {
	struct whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_BEAM_SEARCH);
	p.beam_search.beam_size = 5;
	p.n_threads = threads;
	p.language = lang;
	p.translate = false;
	p.no_timestamps = true;
	p.print_progress = false;
	p.print_realtime = false;
	p.print_special = false;
	p.print_timestamps = false;
	p.suppress_blank = true;
	return whisper_full(ctx, p, pcm, n);
}
*/
import "C"

import (
	"bytes"
	"context"
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"time"
	"unsafe"
)

// Available reports whether the local engine is compiled in.
func Available() bool { return true }

var (
	mu        sync.Mutex // whisper_full is not safe for concurrent use of one context
	loaded    *C.struct_whisper_context
	loadedFor string
	logOnce   sync.Once
	idleTimer *time.Timer
)

// defaultIdleUnload is how long the model stays in (V)RAM after the last
// transcription. WHATSAPP_MCP_WHISPER_IDLE takes a Go duration ("10m", "30s");
// "0" keeps the model loaded for good.
const defaultIdleUnload = 10 * time.Minute

func idleUnloadAfter() time.Duration {
	v := strings.TrimSpace(os.Getenv("WHATSAPP_MCP_WHISPER_IDLE"))
	if v == "" {
		return defaultIdleUnload
	}
	if v == "0" {
		return 0
	}
	if d, err := time.ParseDuration(v); err == nil && d > 0 {
		return d
	}
	return defaultIdleUnload
}

// scheduleUnload (re)starts the idle timer; mu must be held.
func scheduleUnload() {
	d := idleUnloadAfter()
	if d == 0 {
		return
	}
	if idleTimer != nil {
		idleTimer.Stop()
	}
	idleTimer = time.AfterFunc(d, Unload)
}

// Unload frees the model and its GPU memory; the next transcription loads it
// again. It waits for a transcription in progress to finish.
func Unload() {
	mu.Lock()
	defer mu.Unlock()
	if idleTimer != nil {
		idleTimer.Stop()
		idleTimer = nil
	}
	if loaded != nil {
		C.whisper_free(loaded)
		loaded, loadedFor = nil, ""
	}
}

// Loaded reports whether a model is currently in memory.
func Loaded() bool {
	mu.Lock()
	defer mu.Unlock()
	return loaded != nil
}

func model(path string) (*C.struct_whisper_context, error) {
	logOnce.Do(func() {
		if os.Getenv("WHATSAPP_MCP_WHISPER_DEBUG") != "1" {
			C.set_quiet_log()
		}
	})
	if loaded != nil && loadedFor == path {
		return loaded, nil
	}
	if loaded != nil {
		C.whisper_free(loaded)
		loaded = nil
	}
	if _, err := os.Stat(path); err != nil {
		return nil, fmt.Errorf("whisper model: %w", err)
	}
	cpath := C.CString(path)
	defer C.free(unsafe.Pointer(cpath))
	gpu := C.int(1)
	if os.Getenv("WHATSAPP_MCP_WHISPER_CPU") == "1" {
		gpu = 0
	}
	dev := -1 // auto: first discrete GPU
	if v, err := strconv.Atoi(os.Getenv("WHATSAPP_MCP_WHISPER_GPU")); err == nil && v >= 0 {
		dev = v
	}
	ctx := C.load_model(cpath, gpu, C.int(dev))
	if ctx == nil && gpu == 1 {
		ctx = C.load_model(cpath, 0, 0) // no usable GPU: fall back to CPU
	}
	if ctx == nil {
		return nil, fmt.Errorf("whisper model: failed to load %s", path)
	}
	loaded, loadedFor = ctx, path
	return ctx, nil
}

// Transcribe decodes the audio file and runs it through whisper.cpp. language
// is an ISO 639-1 code or "" to autodetect. It returns the text, the detected
// (or forced) language and the audio length in seconds.
func Transcribe(ctx context.Context, modelPath, audioPath, language string) (string, string, float64, error) {
	pcm, err := decode(ctx, audioPath)
	if err != nil {
		return "", "", 0, err
	}
	if len(pcm) < SampleRate/10 {
		return "", "", 0, fmt.Errorf("audio is too short to transcribe")
	}
	if err := ctx.Err(); err != nil {
		return "", "", 0, err
	}

	mu.Lock()
	defer mu.Unlock()
	defer scheduleUnload()
	wctx, err := model(modelPath)
	if err != nil {
		return "", "", 0, err
	}
	lang := strings.ToLower(strings.TrimSpace(language))
	if lang == "" {
		lang = "auto"
	}
	clang := C.CString(lang)
	defer C.free(unsafe.Pointer(clang))
	threads := runtime.NumCPU() / 2
	if threads < 1 {
		threads = 1
	}
	if threads > 8 {
		threads = 8
	}
	if rc := C.run_full(wctx, (*C.float)(unsafe.Pointer(&pcm[0])), C.int(len(pcm)), clang, C.int(threads)); rc != 0 {
		return "", "", 0, fmt.Errorf("whisper failed (code %d)", int(rc))
	}
	var b strings.Builder
	n := int(C.whisper_full_n_segments(wctx))
	for i := 0; i < n; i++ {
		b.WriteString(C.GoString(C.whisper_full_get_segment_text(wctx, C.int(i))))
	}
	detected := C.GoString(C.whisper_lang_str(C.whisper_full_lang_id(wctx)))
	return strings.TrimSpace(b.String()), detected, float64(len(pcm)) / SampleRate, nil
}

// decode returns 16 kHz mono float PCM. Ogg/Opus (every WhatsApp voice note)
// is decoded in-process with libopus; anything else goes through ffmpeg if it
// is installed.
func decode(ctx context.Context, path string) ([]float32, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read audio: %w", err)
	}
	if bytes.HasPrefix(data, []byte("OggS")) {
		if pcm, err := decodeOggOpus(data); err == nil {
			return pcm, nil
		} else if _, lookErr := exec.LookPath("ffmpeg"); lookErr != nil {
			return nil, err
		}
	}
	return decodeFFmpeg(ctx, path)
}

func decodeOggOpus(data []byte) ([]float32, error) {
	packets, err := oggPackets(data)
	if err != nil {
		return nil, err
	}
	head, err := parseOpusHead(packets[0])
	if err != nil {
		return nil, err
	}
	var cerr C.int
	dec := C.opus_decoder_create(SampleRate, 1, &cerr) // libopus downmixes stereo to mono
	if cerr != C.OPUS_OK || dec == nil {
		return nil, fmt.Errorf("opus decoder: error %d", int(cerr))
	}
	defer C.opus_decoder_destroy(dec)

	const maxFrame = SampleRate * 120 / 1000 // 120 ms, the longest Opus packet
	buf := make([]float32, maxFrame)
	var pcm []float32
	for _, p := range packets[2:] { // [0] OpusHead, [1] OpusTags
		if len(p) == 0 {
			continue
		}
		n := C.opus_decode_float(dec, (*C.uchar)(unsafe.Pointer(&p[0])), C.opus_int32(len(p)),
			(*C.float)(unsafe.Pointer(&buf[0])), C.int(maxFrame), 0)
		if n < 0 {
			continue // skip a corrupt packet rather than lose the whole note
		}
		pcm = append(pcm, buf[:int(n)]...)
	}
	skip := head.preSkip / 3 // pre-skip is counted at 48 kHz
	if skip < len(pcm) {
		pcm = pcm[skip:]
	}
	if len(pcm) == 0 {
		return nil, fmt.Errorf("opus stream decoded to no audio")
	}
	return pcm, nil
}

func decodeFFmpeg(ctx context.Context, path string) ([]float32, error) {
	if _, err := exec.LookPath("ffmpeg"); err != nil {
		return nil, fmt.Errorf("audio is not Ogg/Opus and ffmpeg is not installed to convert it")
	}
	cmd := exec.CommandContext(ctx, "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
		"-i", "file:"+path, "-ac", "1", "-ar", "16000", "-f", "f32le", "pipe:1")
	var out, stderr bytes.Buffer
	cmd.Stdout, cmd.Stderr = &out, &stderr
	if err := cmd.Run(); err != nil {
		return nil, fmt.Errorf("ffmpeg: %v: %s", err, strings.TrimSpace(stderr.String()))
	}
	raw := out.Bytes()
	n := len(raw) / 4
	if n == 0 {
		return nil, fmt.Errorf("ffmpeg produced no audio")
	}
	pcm := make([]float32, n)
	copy(pcm, unsafe.Slice((*float32)(unsafe.Pointer(&raw[0])), n))
	return pcm, nil
}
