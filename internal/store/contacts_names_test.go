package store

import (
	"context"
	"testing"
)

func TestIsPlaceholderChatName(t *testing.T) {
	for name, want := range map[string]bool{
		"": true, "12345678901234": true, "+15550001111": true,
		"Alice": false, "Grupo 2": false, "Tienda HM": false,
	} {
		if got := IsPlaceholderChatName(name); got != want {
			t.Errorf("IsPlaceholderChatName(%q) = %v, want %v", name, got, want)
		}
	}
}

func TestRepairPlaceholderChatNames(t *testing.T) {
	s := openTestStore(t)
	ctx := context.Background()
	// A chat stored under a LID user part before the contact synced gets the
	// contact's name; one with no known contact gets its phone number in place
	// of a LID; real names and phone numbers stay.
	if _, err := s.db.Exec(`INSERT INTO chats (jid, name, last_message_time) VALUES
		('919900000000@s.whatsapp.net', '11223344', '2026-01-11 10:00:00'),
		('15550000000@s.whatsapp.net', '15550000000', '2026-01-11 10:00:00'),
		('15551111111@s.whatsapp.net', '424242', '2026-01-11 10:00:00')`); err != nil {
		t.Fatal(err)
	}
	n, err := s.RepairPlaceholderChatNames(ctx)
	if err != nil || n != 2 {
		t.Fatalf("renamed %d, err %v; want 2", n, err)
	}
	for jid, want := range map[string]string{
		"919900000000@s.whatsapp.net": "Jane Smith Delhi",
		"15550000000@s.whatsapp.net":  "15550000000",
		"15551111111@s.whatsapp.net":  "15551111111",
		"447700000001@s.whatsapp.net": "Alice",
	} {
		if got := s.FindChatName(jid); got != want {
			t.Errorf("%s name = %q, want %q", jid, got, want)
		}
	}
}
