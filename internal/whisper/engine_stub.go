//go:build !whisper

package whisper

import "context"

// Available reports whether the local engine is compiled in.
func Available() bool { return false }

// Unload is a no-op without the local engine.
func Unload() {}

// Loaded is always false without the local engine.
func Loaded() bool { return false }

// Transcribe always fails in a build without the "whisper" tag.
func Transcribe(context.Context, string, string, string) (string, string, float64, error) {
	return "", "", 0, ErrUnavailable
}
