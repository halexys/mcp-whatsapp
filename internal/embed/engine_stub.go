//go:build !whisper

package embed

// Available reports whether the local engine is compiled in.
func Available() bool { return false }

// Unload is a no-op without the local engine.
func Unload() {}

// Loaded is always false without the local engine.
func Loaded() bool { return false }

// Embed always fails in a build without the "whisper" tag.
func Embed(string, []string) ([][]float32, error) { return nil, ErrUnavailable }
