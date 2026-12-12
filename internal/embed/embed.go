// Package embed turns text into vectors for semantic search, running a GGUF
// embedding model (EmbeddingGemma by default) in-process with llama.cpp
// (build tag "whisper", which links the local AI engines). Without the tag
// every call reports ErrUnavailable.
package embed

import (
	"errors"
	"math"
	"os"
	"strings"
	"time"
)

// Dim is the stored vector size. EmbeddingGemma is trained with Matryoshka
// representation learning, so its 768-d output keeps most of its quality when
// cut to the first 256 dimensions and renormalised.
const Dim = 256

// ErrUnavailable means the binary was built without the local engine.
var ErrUnavailable = errors.New("local embedding engine not compiled in: rebuild with `make build-whisper`")

// Kind selects the task prompt EmbeddingGemma expects.
type Kind int

const (
	Document Kind = iota
	Query
)

// Prompt wraps text in EmbeddingGemma's retrieval prompt.
func Prompt(kind Kind, text string) string {
	if kind == Query {
		return "task: search result | query: " + text
	}
	return "title: none | text: " + text
}

// Truncate cuts v to Dim dimensions and L2-normalises it in place.
func Truncate(v []float32) []float32 {
	if len(v) > Dim {
		v = v[:Dim]
	}
	var sum float64
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	if sum == 0 {
		return v
	}
	inv := float32(1 / math.Sqrt(sum))
	for i := range v {
		v[i] *= inv
	}
	return v
}

// Dot is the cosine similarity of two normalised vectors.
func Dot(a, b []float32) float32 {
	n := len(a)
	if len(b) < n {
		n = len(b)
	}
	var s float32
	for i := 0; i < n; i++ {
		s += a[i] * b[i]
	}
	return s
}

// ModelPath is the configured model file (WHATSAPP_MCP_EMBED_MODEL), or "".
func ModelPath() string { return strings.TrimSpace(os.Getenv("WHATSAPP_MCP_EMBED_MODEL")) }

// idleUnloadAfter mirrors the whisper engine: WHATSAPP_MCP_EMBED_IDLE as a Go
// duration, "0" to keep the model loaded, default 10 minutes.
func idleUnloadAfter() time.Duration {
	const def = 10 * time.Minute
	v := strings.TrimSpace(os.Getenv("WHATSAPP_MCP_EMBED_IDLE"))
	switch {
	case v == "":
		return def
	case v == "0":
		return 0
	}
	if d, err := time.ParseDuration(v); err == nil && d > 0 {
		return d
	}
	return def
}
