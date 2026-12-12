package store

import (
	"context"
	"strings"
	"testing"
	"time"
)

func ftsStore(t *testing.T) *Store {
	t.Helper()
	s := openTestStore(t)
	if !s.FTSEnabled() {
		t.Skip("SQLite built without FTS5 (run with -tags sqlite_fts5)")
	}
	return s
}

func ids(hits []SearchHit) []string {
	var out []string
	for _, h := range hits {
		out = append(out, h.ID)
	}
	return out
}

func TestSearchMessages_BackfillsAndRanks(t *testing.T) {
	s := ftsStore(t)
	ctx := context.Background()
	hits, err := s.SearchMessages(ctx, SearchParams{Query: "alice"})
	if err != nil {
		t.Fatal(err)
	}
	if strings.Join(ids(hits), ",") != "a1" {
		t.Fatalf("hits = %v, want [a1]", ids(hits))
	}
	if !strings.Contains(hits[0].Snippet, "«alice»") {
		t.Fatalf("snippet = %q", hits[0].Snippet)
	}
}

func TestSearchMessages_AccentsAndCase(t *testing.T) {
	s := ftsStore(t)
	ctx := context.Background()
	if err := s.StoreMessage(ctx, Message{ID: "n1", ChatJID: "447700000001@s.whatsapp.net", Sender: "447700000001",
		Content: "Mañana te mando la CANCIÓN", Timestamp: time.Date(2026, 2, 1, 10, 0, 0, 0, time.UTC)}, nil, nil, nil, 0); err != nil {
		t.Fatal(err)
	}
	for _, q := range []string{"cancion", "manana", "Canción", "canc*"} {
		hits, err := s.SearchMessages(ctx, SearchParams{Query: q})
		if err != nil || len(hits) != 1 || hits[0].ID != "n1" {
			t.Fatalf("%q: hits %v, err %v", q, ids(hits), err)
		}
	}
}

func TestSearchMessages_FollowsEditsAndTranscripts(t *testing.T) {
	s := ftsStore(t)
	ctx := context.Background()
	const chat = "447700000001@s.whatsapp.net"
	if err := s.StoreMessage(ctx, Message{ID: "v1", ChatJID: chat, Sender: "447700000001", MediaType: "audio",
		Timestamp: time.Date(2026, 2, 2, 10, 0, 0, 0, time.UTC)}, nil, nil, nil, 0); err != nil {
		t.Fatal(err)
	}
	if hits, _ := s.SearchMessages(ctx, SearchParams{Query: "ventilador"}); len(hits) != 0 {
		t.Fatalf("matched before transcript: %v", ids(hits))
	}
	if err := s.PutTranscript(ctx, Transcript{MessageID: "v1", ChatJID: chat, Text: "tengo un ventilador recargable"}); err != nil {
		t.Fatal(err)
	}
	if hits, _ := s.SearchMessages(ctx, SearchParams{Query: "ventilador"}); len(hits) != 1 || hits[0].ID != "v1" {
		t.Fatalf("transcript not indexed: %v", ids(hits))
	}
	// A replaced transcript replaces the indexed text.
	if err := s.PutTranscript(ctx, Transcript{MessageID: "v1", ChatJID: chat, Text: "tengo un abanico"}); err != nil {
		t.Fatal(err)
	}
	if hits, _ := s.SearchMessages(ctx, SearchParams{Query: "ventilador"}); len(hits) != 0 {
		t.Fatalf("stale transcript still matches: %v", ids(hits))
	}
	// Edits change what matches.
	if _, err := s.db.Exec("UPDATE messages SET content = 'nuevo texto' WHERE id = 'a1'"); err != nil {
		t.Fatal(err)
	}
	if hits, _ := s.SearchMessages(ctx, SearchParams{Query: "alice"}); len(hits) != 0 {
		t.Fatalf("edited-away text still matches: %v", ids(hits))
	}
	if hits, _ := s.SearchMessages(ctx, SearchParams{Query: "nuevo"}); len(hits) != 1 {
		t.Fatalf("edited text not indexed: %v", ids(hits))
	}
}

func TestSearchMessages_FiltersAndSyntaxFallback(t *testing.T) {
	s := ftsStore(t)
	ctx := context.Background()
	hits, err := s.SearchMessages(ctx, SearchParams{Query: "bob OR team", ChatJID: "123456789@g.us"})
	if err != nil || strings.Join(ids(hits), ",") != "g1" {
		t.Fatalf("chat filter: %v %v", ids(hits), err)
	}
	// Unbalanced quotes and stray operators are searched as plain words.
	hits, err = s.SearchMessages(ctx, SearchParams{Query: `"hello alice`})
	if err != nil || strings.Join(ids(hits), ",") != "a1" {
		t.Fatalf("fallback: %v %v", ids(hits), err)
	}
	if _, err := s.SearchMessages(ctx, SearchParams{Query: "  "}); err == nil {
		t.Fatal("empty query must fail")
	}
}

func TestSearchMessages_HidesDeletedForMe(t *testing.T) {
	s := ftsStore(t)
	ctx := context.Background()
	if _, err := s.db.Exec("UPDATE messages SET deleted_for_me_at = '2026-03-01 00:00:00' WHERE id = 'a1'"); err != nil {
		t.Fatal(err)
	}
	if hits, _ := s.SearchMessages(ctx, SearchParams{Query: "alice"}); len(hits) != 0 {
		t.Fatalf("deleted-for-me message returned: %v", ids(hits))
	}
}
