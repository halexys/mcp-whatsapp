//go:build whisper

package whisper

import (
	"context"
	"os"
	"testing"
	"time"
)

// Set WHISPER_TEST_MODEL and WHISPER_TEST_AUDIO to run against a real model.
func TestTranscribeReal(t *testing.T) {
	model, audio := os.Getenv("WHISPER_TEST_MODEL"), os.Getenv("WHISPER_TEST_AUDIO")
	if model == "" || audio == "" {
		t.Skip("WHISPER_TEST_MODEL / WHISPER_TEST_AUDIO not set")
	}
	for i := 0; i < 2; i++ {
		start := time.Now()
		text, lang, dur, err := Transcribe(context.Background(), model, audio, os.Getenv("WHISPER_TEST_LANG"))
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("run %d: %.1fs audio in %s, lang=%s: %q", i, dur, time.Since(start).Round(time.Millisecond), lang, text)
		if text == "" {
			t.Fatal("empty transcript")
		}
	}
	if !Loaded() {
		t.Fatal("model should stay loaded until the idle timeout")
	}
	Unload()
	if Loaded() {
		t.Fatal("model still loaded after Unload")
	}
}

func TestIdleUnloadAfter(t *testing.T) {
	for v, want := range map[string]time.Duration{"": defaultIdleUnload, "0": 0, "30s": 30 * time.Second, "bogus": defaultIdleUnload, "-1m": defaultIdleUnload} {
		t.Setenv("WHATSAPP_MCP_WHISPER_IDLE", v)
		if got := idleUnloadAfter(); got != want {
			t.Errorf("WHATSAPP_MCP_WHISPER_IDLE=%q: %v, want %v", v, got, want)
		}
	}
}
