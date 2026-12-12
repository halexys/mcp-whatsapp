package store

import (
	"context"
	"database/sql"
	"fmt"
	"strings"
	"time"
	"unicode"
)

// ftsSchema is a full-text index over message text and voice-note
// transcripts. unicode61 with remove_diacritics folds case and accents, so
// "cancion" finds "Canción". Triggers keep it in step with the messages and
// transcripts tables; the index row shares the message's rowid.
const ftsSchema = `
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
	content, transcript, tokenize = 'unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS messages_fts_ai AFTER INSERT ON messages BEGIN
	INSERT INTO messages_fts (rowid, content, transcript) VALUES (
		new.rowid, coalesce(new.content, ''),
		coalesce((SELECT t.text FROM transcripts AS t WHERE t.message_id = new.id AND t.chat_jid = new.chat_jid), ''));
END;
CREATE TRIGGER IF NOT EXISTS messages_fts_au AFTER UPDATE OF content ON messages BEGIN
	UPDATE messages_fts SET content = coalesce(new.content, '') WHERE rowid = new.rowid;
END;
CREATE TRIGGER IF NOT EXISTS messages_fts_ad AFTER DELETE ON messages BEGIN
	DELETE FROM messages_fts WHERE rowid = old.rowid;
END;
CREATE TRIGGER IF NOT EXISTS transcripts_fts_ai AFTER INSERT ON transcripts BEGIN
	UPDATE messages_fts SET transcript = new.text
	WHERE rowid = (SELECT m.rowid FROM messages AS m WHERE m.id = new.message_id AND m.chat_jid = new.chat_jid);
END;
CREATE TRIGGER IF NOT EXISTS transcripts_fts_au AFTER UPDATE OF text ON transcripts BEGIN
	UPDATE messages_fts SET transcript = new.text
	WHERE rowid = (SELECT m.rowid FROM messages AS m WHERE m.id = new.message_id AND m.chat_jid = new.chat_jid);
END;
`

// setupFTS creates the full-text index and fills it when it is new or out of
// step with the messages table. It reports false when this SQLite build lacks
// FTS5 (built without the sqlite_fts5 tag); search then falls back to LIKE.
func setupFTS(db *sql.DB) (bool, error) {
	if _, err := db.Exec(ftsSchema); err != nil {
		if strings.Contains(err.Error(), "no such module") {
			return false, nil
		}
		return false, fmt.Errorf("apply fts schema: %w", err)
	}
	var indexed, total int
	if err := db.QueryRow("SELECT count(*) FROM messages_fts").Scan(&indexed); err != nil {
		return false, err
	}
	if err := db.QueryRow("SELECT count(*) FROM messages").Scan(&total); err != nil {
		return false, err
	}
	if indexed == total {
		return true, nil
	}
	tx, err := db.Begin()
	if err != nil {
		return false, err
	}
	defer tx.Rollback()
	if _, err := tx.Exec("DELETE FROM messages_fts"); err != nil {
		return false, err
	}
	if _, err := tx.Exec(`
		INSERT INTO messages_fts (rowid, content, transcript)
		SELECT m.rowid, coalesce(m.content, ''), coalesce(t.text, '')
		FROM messages AS m
		LEFT JOIN transcripts AS t ON t.message_id = m.id AND t.chat_jid = m.chat_jid`); err != nil {
		return false, fmt.Errorf("fill fts index: %w", err)
	}
	return true, tx.Commit()
}

// SearchParams filters SearchMessages. Zero values mean unset; Limit defaults
// to 20.
type SearchParams struct {
	Query   string
	ChatJID string
	After   time.Time
	Before  time.Time
	Limit   int
}

// SearchHit is a ranked full-text match.
type SearchHit struct {
	Message
	// Snippet is the matching passage with hits wrapped in «».
	Snippet string `json:"snippet"`
}

// FTSEnabled reports whether the full-text index is available.
func (s *Store) FTSEnabled() bool { return s.fts }

// SearchMessages runs a ranked full-text search over message text and
// transcripts, best match first. The query accepts FTS5 syntax ("exact
// phrase", prefix*, OR, NOT); anything that does not parse as such is searched
// as plain words that must all appear.
func (s *Store) SearchMessages(ctx context.Context, p SearchParams) ([]SearchHit, error) {
	if strings.TrimSpace(p.Query) == "" {
		return nil, fmt.Errorf("query is required")
	}
	if !s.fts {
		return s.searchMessagesLike(ctx, p)
	}
	hits, err := s.searchFTS(ctx, p, p.Query)
	if err != nil && isFTSSyntaxError(err) {
		hits, err = s.searchFTS(ctx, p, plainFTSQuery(p.Query))
	}
	return hits, err
}

func (s *Store) searchFTS(ctx context.Context, p SearchParams, match string) ([]SearchHit, error) {
	if match == "" {
		return nil, nil
	}
	limit := p.Limit
	if limit <= 0 {
		limit = 20
	}
	where := []string{"messages_fts MATCH ?", visibleMessage}
	args := []any{match}
	if p.ChatJID != "" {
		where = append(where, "messages.chat_jid = ?")
		args = append(args, p.ChatJID)
	}
	if !p.After.IsZero() {
		where = append(where, listMessageTimeKey+" > ?")
		args = append(args, utcTimestampText(p.After)[:29])
	}
	if !p.Before.IsZero() {
		where = append(where, listMessageTimeKey+" < ?")
		args = append(args, utcTimestampText(p.Before)[:29])
	}
	args = append(args, limit)
	q := "SELECT " + listMessageColumns + `,
		snippet(messages_fts, -1, '«', '»', '…', 16)
		FROM messages_fts
		JOIN messages ON messages.rowid = messages_fts.rowid
		JOIN chats ON messages.chat_jid = chats.jid
		WHERE ` + strings.Join(where, " AND ") + `
		ORDER BY bm25(messages_fts) LIMIT ?`
	rows, err := s.db.QueryContext(ctx, q, args...)
	if err != nil {
		return nil, fmt.Errorf("search messages: %w", err)
	}
	defer rows.Close()
	var out []SearchHit
	for rows.Next() {
		var snippet sql.NullString
		m, err := s.scanListMessageRow(extraScan{rows, []any{&snippet}})
		if err != nil {
			return nil, err
		}
		out = append(out, SearchHit{Message: m, Snippet: snippet.String})
	}
	if err := rows.Err(); err != nil {
		return nil, fmt.Errorf("search messages: %w", err)
	}
	return out, nil
}

// searchMessagesLike is the fallback for a SQLite build without FTS5.
func (s *Store) searchMessagesLike(ctx context.Context, p SearchParams) ([]SearchHit, error) {
	msgs, err := s.ListMessages(ctx, ListMessagesParams{
		Query: p.Query, ChatJID: p.ChatJID, After: p.After, Before: p.Before, Limit: p.Limit,
	})
	if err != nil {
		return nil, err
	}
	out := make([]SearchHit, len(msgs))
	for i, m := range msgs {
		out[i] = SearchHit{Message: m}
	}
	return out, nil
}

// extraScan scans the shared message projection followed by extra columns.
type extraScan struct {
	row interface {
		Scan(dest ...any) error
	}
	extra []any
}

func (e extraScan) Scan(dest ...any) error { return e.row.Scan(append(dest, e.extra...)...) }

func isFTSSyntaxError(err error) bool {
	msg := err.Error()
	return strings.Contains(msg, "fts5: syntax error") || strings.Contains(msg, "unterminated string") ||
		strings.Contains(msg, "no such column") || strings.Contains(msg, "unknown special query")
}

// plainFTSQuery turns free text into an FTS5 query where every word must
// appear: each word is quoted, so punctuation and operators lose meaning.
func plainFTSQuery(q string) string {
	words := strings.FieldsFunc(q, func(r rune) bool { return !unicode.IsLetter(r) && !unicode.IsNumber(r) })
	for i, w := range words {
		words[i] = `"` + w + `"`
	}
	return strings.Join(words, " ")
}
