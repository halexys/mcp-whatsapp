package store

import (
	"context"
	"strings"
	"testing"
)

func TestTranscripts_RoundTrip(t *testing.T) {
	s := openTestStore(t)
	if _, err := s.db.Exec(transcriptsSchema); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	if got, err := s.GetTranscript(ctx, "m1", "c1"); err != nil || got != nil {
		t.Fatalf("missing: %+v %v", got, err)
	}
	if err := s.PutTranscript(ctx, Transcript{MessageID: "m1", ChatJID: "c1", Text: "hola", Language: "es", Model: "small", Duration: 4.2}); err != nil {
		t.Fatal(err)
	}
	got, err := s.GetTranscript(ctx, "m1", "c1")
	if err != nil || got == nil || got.Text != "hola" || got.Language != "es" || got.Duration != 4.2 || got.CreatedAt.IsZero() {
		t.Fatalf("got %+v %v", got, err)
	}
	// replace, and the same id in another chat is independent
	_ = s.PutTranscript(ctx, Transcript{MessageID: "m1", ChatJID: "c1", Text: "adiós"})
	_ = s.PutTranscript(ctx, Transcript{MessageID: "m1", ChatJID: "c2", Text: "otro"})
	if g, _ := s.GetTranscript(ctx, "m1", "c1"); g.Text != "adiós" {
		t.Fatalf("not replaced: %+v", g)
	}
	if g, _ := s.GetTranscript(ctx, "m1", "c2"); g.Text != "otro" {
		t.Fatalf("chats must be independent: %+v", g)
	}
}

func TestListMessages_IncludesAndSearchesTranscript(t *testing.T) {
	s := openTestStore(t)
	ctx := context.Background()
	const chat = "447700000001@s.whatsapp.net"
	if err := s.PutTranscript(ctx, Transcript{MessageID: "a4", ChatJID: chat, Text: "te mando el pago mañana\n\"ok\""}); err != nil {
		t.Fatal(err)
	}

	got, err := s.ListMessages(ctx, ListMessagesParams{Query: "PAGO"})
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != 1 || got[0].ID != "a4" || got[0].Transcript == "" {
		t.Fatalf("search by transcript = %+v", got)
	}

	all, err := s.ListMessages(ctx, ListMessagesParams{ChatJID: chat, Limit: 50})
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range all {
		if m.ID != "a4" && m.Transcript != "" {
			t.Fatalf("transcript leaked onto %s", m.ID)
		}
	}

	line := s.FormatMessage(ctx, got[0], false)
	if !strings.Contains(line, `[transcript: "te mando el pago mañana\n\"ok\""]`) || strings.Count(line, "\n") != 1 {
		t.Fatalf("formatted line = %q", line)
	}
}
