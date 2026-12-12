// Package whisper runs speech-to-text locally with whisper.cpp, linked into
// the binary (build tag "whisper"). Without the tag every call reports
// ErrUnavailable, so the default build needs no C toolchain beyond SQLite's.
package whisper

import (
	"encoding/binary"
	"errors"
	"fmt"
)

// SampleRate is the PCM rate whisper.cpp expects.
const SampleRate = 16000

// ErrUnavailable means the binary was built without the local engine.
var ErrUnavailable = errors.New("local whisper engine not compiled in: rebuild with `make build-whisper`")

// opusHead is the part of the Ogg/Opus identification header we need.
type opusHead struct {
	channels int
	preSkip  int // samples at 48 kHz to drop from the start
}

// oggPackets splits an Ogg stream into its packets (first logical stream
// only), joining packets that span pages.
func oggPackets(data []byte) ([][]byte, error) {
	var (
		packets [][]byte
		cur     []byte
		serial  uint32
		first   = true
	)
	for off := 0; off < len(data); {
		if len(data)-off < 27 || string(data[off:off+4]) != "OggS" {
			if len(packets) > 0 {
				break // trailing garbage after valid pages
			}
			return nil, errors.New("not an Ogg stream")
		}
		hdr := data[off:]
		pageSerial := binary.LittleEndian.Uint32(hdr[14:18])
		nseg := int(hdr[26])
		if len(hdr) < 27+nseg {
			break // truncated page
		}
		segs := hdr[27 : 27+nseg]
		body := 27 + nseg
		total := 0
		for _, s := range segs {
			total += int(s)
		}
		if len(hdr) < body+total {
			break // truncated page
		}
		if first {
			serial, first = pageSerial, false
		}
		if pageSerial == serial {
			pos := body
			for _, s := range segs {
				cur = append(cur, hdr[pos:pos+int(s)]...)
				pos += int(s)
				if s < 255 {
					packets = append(packets, cur)
					cur = nil
				}
			}
		}
		off += body + total
	}
	if len(packets) < 2 {
		return nil, errors.New("Ogg stream has no audio packets")
	}
	return packets, nil
}

func parseOpusHead(p []byte) (opusHead, error) {
	if len(p) < 19 || string(p[:8]) != "OpusHead" {
		return opusHead{}, errors.New("Ogg stream is not Opus")
	}
	h := opusHead{channels: int(p[9]), preSkip: int(binary.LittleEndian.Uint16(p[10:12]))}
	if h.channels < 1 || h.channels > 2 {
		return opusHead{}, fmt.Errorf("unsupported Opus channel count %d", h.channels)
	}
	return h, nil
}
