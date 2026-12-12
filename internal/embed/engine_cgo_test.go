//go:build whisper

package embed

import (
	"os"
	"testing"
	"time"
)

// Set EMBED_TEST_MODEL to run against a real GGUF embedding model.
func TestEmbedReal(t *testing.T) {
	model := os.Getenv("EMBED_TEST_MODEL")
	if model == "" {
		t.Skip("EMBED_TEST_MODEL not set")
	}
	docs := []string{
		"Tengo abanico de batería, carga en 4 horas y dura toda la noche",
		"Vendo pasaje La Habana - Santiago para el viernes",
		"Mañana te paso la transferencia del dinero",
	}
	var texts []string
	for _, d := range docs {
		texts = append(texts, Prompt(Document, d))
	}
	texts = append(texts, Prompt(Query, "¿quién vende un ventilador recargable?"))
	start := time.Now()
	vs, err := Embed(model, texts)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%d texts in %s", len(texts), time.Since(start).Round(time.Millisecond))
	q := vs[len(vs)-1]
	best, bestScore := -1, float32(-2)
	for i := range docs {
		s := Dot(q, vs[i])
		t.Logf("%.3f  %s", s, docs[i])
		if s > bestScore {
			best, bestScore = i, s
		}
	}
	if best != 0 {
		t.Fatalf("query matched %q, want the fan", docs[best])
	}
	if len(q) != Dim {
		t.Fatalf("dim %d, want %d", len(q), Dim)
	}
	Unload()
	if Loaded() {
		t.Fatal("still loaded after Unload")
	}
}
