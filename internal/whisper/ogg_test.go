package whisper

import (
	"encoding/binary"
	"testing"
)

// page builds one Ogg page holding the given lacing values and body.
func page(serial uint32, segs []byte, body []byte) []byte {
	h := make([]byte, 27)
	copy(h, "OggS")
	binary.LittleEndian.PutUint32(h[14:], serial)
	h[26] = byte(len(segs))
	return append(append(h, segs...), body...)
}

func TestOggPackets_JoinsAcrossPages(t *testing.T) {
	head := append([]byte("OpusHead"), 1, 1, 0x38, 0x01, 0, 0, 0, 0, 0, 0, 0)
	tags := []byte("OpusTags")
	big := make([]byte, 300)
	data := page(7, []byte{byte(len(head)), byte(len(tags))}, append(append([]byte{}, head...), tags...))
	data = append(data, page(9, []byte{3}, []byte{1, 2, 3})...) // other stream: ignored
	data = append(data, page(7, []byte{255}, big[:255])...)     // packet continues…
	tail := append(append([]byte{}, big[255:]...), 8, 9)
	data = append(data, page(7, []byte{45, 2}, tail)...) // …and ends here
	pk, err := oggPackets(data)
	if err != nil {
		t.Fatal(err)
	}
	if len(pk) != 4 || len(pk[2]) != 300 || len(pk[3]) != 2 {
		t.Fatalf("packets: %d, sizes %v", len(pk), func() []int {
			var n []int
			for _, p := range pk {
				n = append(n, len(p))
			}
			return n
		}())
	}
	h, err := parseOpusHead(pk[0])
	if err != nil || h.channels != 1 || h.preSkip != 312 {
		t.Fatalf("head = %+v, %v", h, err)
	}
}

func TestOggPackets_RejectsNonOgg(t *testing.T) {
	if _, err := oggPackets([]byte("RIFF....WAVE")); err == nil {
		t.Fatal("expected error")
	}
	if _, err := parseOpusHead([]byte("OpusTags")); err == nil {
		t.Fatal("expected error")
	}
}
