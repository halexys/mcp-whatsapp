package store

import (
	"context"
	"hash/fnv"
	"math"
	"strings"
	"testing"
	"time"
	"unicode"
)

// fakeEmbed is a bag-of-words hash embedding: texts sharing words are close.
// It counts how many texts it embedded so tests can see what was re-indexed.
type fakeEmbed struct{ calls, texts int }

func (f *fakeEmbed) embed(texts []string) ([][]float32, error) {
	f.calls++
	f.texts += len(texts)
	out := make([][]float32, len(texts))
	for i, t := range texts {
		out[i] = bow(t)
	}
	return out, nil
}

func bow(t string) []float32 {
	v := make([]float32, 64)
	for _, w := range strings.FieldsFunc(strings.ToLower(t), func(r rune) bool { return !unicode.IsLetter(r) }) {
		if w == "chat" || len(w) < 3 {
			continue
		}
		h := fnv.New32a()
		h.Write([]byte(w))
		v[h.Sum32()%64]++
	}
	var n float64
	for _, x := range v {
		n += float64(x * x)
	}
	if n > 0 {
		for i := range v {
			v[i] /= float32(math.Sqrt(n))
		}
	}
	return v
}

func dot(a, b []float32) float32 {
	var s float32
	for i := range a {
		s += a[i] * b[i]
	}
	return s
}

func addMsg(t *testing.T, s *Store, id, chat, content string, ts time.Time) {
	t.Helper()
	if err := s.StoreMessage(context.Background(), Message{ID: id, ChatJID: chat, Sender: "447700000001", Content: content, Timestamp: ts}, nil, nil, nil, 0); err != nil {
		t.Fatal(err)
	}
}

func TestBuildChunks_SplitsOnSizeAndGaps(t *testing.T) {
	base := time.Date(2026, 1, 1, 10, 0, 0, 0, time.UTC)
	var msgs []chunkMsg
	for i := 0; i < 10; i++ { // 10 messages a minute apart: 8 + 2
		msgs = append(msgs, chunkMsg{key: utcTimestampText(base.Add(time.Duration(i) * time.Minute))[:29], id: "x", line: "a: hola"})
	}
	msgs = append(msgs, chunkMsg{key: utcTimestampText(base.Add(3 * time.Hour))[:29], id: "y", line: "a: otra charla"})
	got := buildChunks(msgs)
	if len(got) != 3 || len(got[0]) != 8 || len(got[1]) != 2 || len(got[2]) != 1 {
		var sizes []int
		for _, c := range got {
			sizes = append(sizes, len(c))
		}
		t.Fatalf("chunk sizes %v, want [8 2 1]", sizes)
	}
}

func TestIndexPending_IncrementalAndSearch(t *testing.T) {
	s := ftsStore(t)
	ctx := context.Background()
	f := &fakeEmbed{}
	n, err := s.IndexPending(ctx, "m1", f.embed)
	if err != nil || n == 0 {
		t.Fatalf("initial index: %d chunks, err %v", n, err)
	}
	if n2, _ := s.IndexPending(ctx, "m1", f.embed); n2 != 0 {
		t.Fatalf("second pass re-embedded %d chunks", n2)
	}

	const chat = "447700000001@s.whatsapp.net"
	ts := time.Date(2026, 3, 1, 10, 0, 0, 0, time.UTC)
	addMsg(t, s, "f1", chat, "tengo abanico recargable de bateria", ts)
	if n, _ := s.IndexPending(ctx, "m1", f.embed); n != 1 {
		t.Fatalf("new message: %d chunks, want 1", n)
	}
	// A reply a minute later continues the same (unfinished) chunk.
	addMsg(t, s, "f2", chat, "cuanto cuesta el abanico", ts.Add(time.Minute))
	if n, _ := s.IndexPending(ctx, "m1", f.embed); n != 1 {
		t.Fatalf("continuation: %d chunks, want 1", n)
	}
	var inChat int
	_ = s.db.QueryRow("SELECT count(*) FROM embed_chunks WHERE chat_jid = ? AND start_key >= ?", chat, utcTimestampText(ts)[:29]).Scan(&inChat)
	if inChat != 1 {
		t.Fatalf("continuation split into %d chunks, want 1", inChat)
	}

	hits, err := s.SemanticSearch(ctx, SearchParams{Query: "abanico bateria"}, bow("abanico bateria recargable"), dot)
	if err != nil || len(hits) == 0 {
		t.Fatalf("search: %v %v", hits, err)
	}
	top := hits[0]
	if top.ChatJID != chat || len(top.Messages) != 2 || !top.KeywordHit {
		t.Fatalf("top hit = %+v", top)
	}
	// Filters apply.
	if hits, _ := s.SemanticSearch(ctx, SearchParams{ChatJID: "123456789@g.us"}, bow("abanico"), dot); len(hits) > 0 && hits[0].ChatJID != "123456789@g.us" {
		t.Fatalf("chat filter leaked %s", hits[0].ChatJID)
	}
	if hits, _ := s.SemanticSearch(ctx, SearchParams{Before: ts.Add(-time.Hour)}, bow("abanico"), dot); len(hits) > 0 {
		for _, h := range hits {
			for _, m := range h.Messages {
				if m.ID == "f1" {
					t.Fatal("before filter returned a later chunk")
				}
			}
		}
	}
}

func TestIndexPending_ReindexesOnEditTranscriptAndDeletion(t *testing.T) {
	s := ftsStore(t)
	ctx := context.Background()
	f := &fakeEmbed{}
	if _, err := s.IndexPending(ctx, "m1", f.embed); err != nil {
		t.Fatal(err)
	}
	const chat = "447700000001@s.whatsapp.net"
	ts := time.Date(2026, 3, 1, 10, 0, 0, 0, time.UTC)
	if err := s.StoreMessage(ctx, Message{ID: "v1", ChatJID: chat, Sender: "447700000001", MediaType: "audio", Timestamp: ts}, nil, nil, nil, 0); err != nil {
		t.Fatal(err)
	}
	if n, _ := s.IndexPending(ctx, "m1", f.embed); n != 0 {
		t.Fatalf("a voice note without transcript has nothing to index, got %d chunks", n)
	}
	if err := s.PutTranscript(ctx, Transcript{MessageID: "v1", ChatJID: chat, Text: "el pasaje para santiago sale el viernes"}); err != nil {
		t.Fatal(err)
	}
	if n, _ := s.IndexPending(ctx, "m1", f.embed); n != 1 {
		t.Fatalf("transcript: %d chunks, want 1", n)
	}
	hits, _ := s.SemanticSearch(ctx, SearchParams{}, bow("pasaje santiago viernes"), dot)
	if len(hits) == 0 || hits[0].Messages[len(hits[0].Messages)-1].ID != "v1" {
		t.Fatalf("transcribed note not found: %+v", hits)
	}
	// Deleting it for me hides it from results even before re-indexing.
	if _, err := s.db.Exec("UPDATE messages SET deleted_for_me_at = '2026-03-02 00:00:00' WHERE id = 'v1'"); err != nil {
		t.Fatal(err)
	}
	for _, h := range mustSearch(t, s, bow("pasaje santiago viernes")) {
		for _, m := range h.Messages {
			if m.ID == "v1" {
				t.Fatal("deleted-for-me message returned")
			}
		}
	}
	if _, err := s.IndexPending(ctx, "m1", f.embed); err != nil {
		t.Fatal(err)
	}
	// A model change rebuilds everything.
	before := f.texts
	if _, err := s.IndexPending(ctx, "m2", f.embed); err != nil {
		t.Fatal(err)
	}
	if f.texts == before {
		t.Fatal("model change did not re-embed")
	}
	var stale int
	_ = s.db.QueryRow("SELECT count(*) FROM embed_chunks WHERE model <> 'm2'").Scan(&stale)
	if stale != 0 {
		t.Fatalf("%d chunks left from the old model", stale)
	}
}

func mustSearch(t *testing.T, s *Store, q []float32) []ConversationHit {
	t.Helper()
	hits, err := s.SemanticSearch(context.Background(), SearchParams{}, q, dot)
	if err != nil {
		t.Fatal(err)
	}
	return hits
}
