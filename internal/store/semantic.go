package store

import (
	"context"
	"database/sql"
	"encoding/binary"
	"fmt"
	"math"
	"sort"
	"strings"
	"sync"
	"time"
)

// Semantic search indexes stretches of conversation ("chunks": up to
// chunkMaxMessages consecutive messages of one chat with no long pause
// between them) rather than single messages, because "ok" or "dale" mean
// nothing on their own. Each chunk stores one embedding; search ranks chunks
// by cosine similarity and fuses that with the full-text ranking.
const semanticSchema = `
CREATE TABLE IF NOT EXISTS embed_chunks (
	id INTEGER PRIMARY KEY,
	chat_jid TEXT NOT NULL,
	start_key TEXT NOT NULL,
	end_key TEXT NOT NULL,
	last_msg_id TEXT NOT NULL,
	n_messages INTEGER NOT NULL,
	model TEXT NOT NULL,
	vec BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS embed_chunks_chat ON embed_chunks (chat_jid, end_key);
CREATE TABLE IF NOT EXISTS embed_state (
	chat_jid TEXT PRIMARY KEY,
	max_rowid INTEGER NOT NULL DEFAULT 0,
	dirty_from TEXT
);
`

const (
	chunkMaxMessages = 8
	chunkMaxChars    = 1200
	chunkMaxGap      = 30 * time.Minute
	messageMaxChars  = 600 // one long message cannot crowd out the rest
)

// EmbedFunc embeds document texts (already wrapped in the model's prompt) into
// normalised vectors.
type EmbedFunc func(texts []string) ([][]float32, error)

type chunkMeta struct {
	id       int64
	chatJID  string
	startKey string
	endKey   string
	vec      []float32
}

// vectorCache holds every chunk vector in memory for brute-force search; it
// is rebuilt lazily after the index changes.
type vectorCache struct {
	mu     sync.Mutex
	valid  bool
	chunks []chunkMeta
}

// semanticTriggers mark a chat for re-indexing from the changed message on
// whenever what a chunk shows changes: an edit, a deletion for me, or a
// transcript arriving for a voice note.
func semanticTriggers() string {
	key := strings.ReplaceAll(listMessageTimeKey, "messages.", "m.")
	mark := func(where string) string {
		return `INSERT INTO embed_state (chat_jid, max_rowid, dirty_from)
			SELECT m.chat_jid, 0, ` + key + ` FROM messages AS m WHERE ` + where + ` AND true
			ON CONFLICT (chat_jid) DO UPDATE SET dirty_from =
				CASE WHEN dirty_from IS NULL OR excluded.dirty_from < dirty_from THEN excluded.dirty_from ELSE dirty_from END;`
	}
	return `
CREATE TRIGGER IF NOT EXISTS embed_dirty_edit AFTER UPDATE OF content, deleted_for_me_at ON messages BEGIN
	` + mark("m.rowid = new.rowid") + `
END;
CREATE TRIGGER IF NOT EXISTS embed_dirty_dfm AFTER INSERT ON deleted_for_me BEGIN
	` + mark("m.id = new.message_id") + `
END;
CREATE TRIGGER IF NOT EXISTS embed_dirty_transcript_ai AFTER INSERT ON transcripts BEGIN
	` + mark("m.id = new.message_id AND m.chat_jid = new.chat_jid") + `
END;
CREATE TRIGGER IF NOT EXISTS embed_dirty_transcript_au AFTER UPDATE OF text ON transcripts BEGIN
	` + mark("m.id = new.message_id AND m.chat_jid = new.chat_jid") + `
END;
`
}

func setupSemantic(db *sql.DB) error {
	if _, err := db.Exec(semanticSchema); err != nil {
		return fmt.Errorf("apply semantic schema: %w", err)
	}
	if _, err := db.Exec(semanticTriggers()); err != nil {
		return fmt.Errorf("apply semantic triggers: %w", err)
	}
	return nil
}

// MarkEmbedDirty asks the indexer to rebuild a chat's chunks from the given
// message time on (after an edit, a deletion for me or a new transcript).
func (s *Store) MarkEmbedDirty(ctx context.Context, chatJID string, at time.Time) error {
	key := utcTimestampText(at)[:29]
	_, err := s.db.ExecContext(ctx, `
		INSERT INTO embed_state (chat_jid, max_rowid, dirty_from) VALUES (?, 0, ?)
		ON CONFLICT (chat_jid) DO UPDATE SET dirty_from =
			CASE WHEN dirty_from IS NULL OR excluded.dirty_from < dirty_from THEN excluded.dirty_from ELSE dirty_from END`,
		chatJID, key)
	return err
}

// IndexStats reports how much of the cache the semantic index covers.
type IndexStats struct {
	Chunks       int `json:"chunks"`
	ChatsPending int `json:"chats_pending"`
}

// SemanticStats counts indexed chunks and chats still waiting.
func (s *Store) SemanticStats(ctx context.Context) (IndexStats, error) {
	var st IndexStats
	if err := s.db.QueryRowContext(ctx, "SELECT count(*) FROM embed_chunks").Scan(&st.Chunks); err != nil {
		return st, err
	}
	pending, err := s.chatsNeedingIndex(ctx)
	st.ChatsPending = len(pending)
	return st, err
}

type pendingChat struct {
	chatJID   string
	maxRowid  int64
	fromRowid int64
	dirtyFrom sql.NullString
}

func (s *Store) chatsNeedingIndex(ctx context.Context) ([]pendingChat, error) {
	rows, err := s.db.QueryContext(ctx, `
		SELECT m.chat_jid, max(m.rowid), coalesce(e.max_rowid, 0), e.dirty_from
		FROM messages AS m LEFT JOIN embed_state AS e ON e.chat_jid = m.chat_jid
		GROUP BY m.chat_jid
		HAVING max(m.rowid) > coalesce(e.max_rowid, 0) OR e.dirty_from IS NOT NULL`)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []pendingChat
	for rows.Next() {
		var p pendingChat
		if err := rows.Scan(&p.chatJID, &p.maxRowid, &p.fromRowid, &p.dirtyFrom); err != nil {
			return nil, err
		}
		out = append(out, p)
	}
	return out, rows.Err()
}

// IndexPending brings the semantic index up to date, one chat at a time, and
// returns how many chunks it embedded. A change of model rebuilds everything.
func (s *Store) IndexPending(ctx context.Context, model string, embed EmbedFunc) (int, error) {
	var stale int
	if err := s.db.QueryRowContext(ctx, "SELECT count(*) FROM embed_chunks WHERE model <> ?", model).Scan(&stale); err != nil {
		return 0, err
	}
	if stale > 0 {
		if _, err := s.db.ExecContext(ctx, "DELETE FROM embed_chunks; DELETE FROM embed_state;"); err != nil {
			return 0, err
		}
		s.vectors.invalidate()
	}
	pending, err := s.chatsNeedingIndex(ctx)
	if err != nil {
		return 0, err
	}
	total := 0
	for _, p := range pending {
		if err := ctx.Err(); err != nil {
			return total, err
		}
		n, err := s.indexChat(ctx, p, model, embed)
		total += n
		if err != nil {
			return total, fmt.Errorf("index %s: %w", p.chatJID, err)
		}
	}
	return total, nil
}

type chunkMsg struct {
	key, id, line string
}

func (s *Store) indexChat(ctx context.Context, p pendingChat, model string, embed EmbedFunc) (int, error) {
	// Rebuild from the earliest of: the first new message, the dirty mark.
	var from sql.NullString
	if err := s.db.QueryRowContext(ctx, "SELECT min("+listMessageTimeKey+") FROM messages WHERE chat_jid = ? AND rowid > ?",
		p.chatJID, p.fromRowid).Scan(&from); err != nil {
		return 0, err
	}
	if p.dirtyFrom.Valid && (!from.Valid || p.dirtyFrom.String < from.String) {
		from = p.dirtyFrom
	}
	if p.fromRowid == 0 && !p.dirtyFrom.Valid {
		from = sql.NullString{} // never indexed: start from the beginning
	}

	// Drop chunks that reach the rebuild point, and an unfinished chunk just
	// before it that new messages may continue.
	startAfterKey, startAfterID := "", ""
	if from.Valid {
		if _, err := s.db.ExecContext(ctx, "DELETE FROM embed_chunks WHERE chat_jid = ? AND end_key >= ?", p.chatJID, from.String); err != nil {
			return 0, err
		}
		var (
			id       int64
			endKey   string
			lastID   string
			nMsgs    int
			startKey string
		)
		err := s.db.QueryRowContext(ctx, `SELECT id, start_key, end_key, last_msg_id, n_messages FROM embed_chunks
			WHERE chat_jid = ? ORDER BY end_key DESC LIMIT 1`, p.chatJID).Scan(&id, &startKey, &endKey, &lastID, &nMsgs)
		switch {
		case err == sql.ErrNoRows:
		case err != nil:
			return 0, err
		default:
			endT, _ := time.Parse("2006-01-02 15:04:05.000000000", endKey)
			fromT, _ := time.Parse("2006-01-02 15:04:05.000000000", from.String)
			if nMsgs < chunkMaxMessages && fromT.Sub(endT) < chunkMaxGap {
				if _, err := s.db.ExecContext(ctx, "DELETE FROM embed_chunks WHERE id = ?", id); err != nil {
					return 0, err
				}
				err = s.db.QueryRowContext(ctx, `SELECT end_key, last_msg_id FROM embed_chunks
					WHERE chat_jid = ? ORDER BY end_key DESC LIMIT 1`, p.chatJID).Scan(&endKey, &lastID)
				if err == sql.ErrNoRows {
					endKey, lastID = "", ""
				} else if err != nil {
					return 0, err
				}
			}
			startAfterKey, startAfterID = endKey, lastID
		}
	} else {
		if _, err := s.db.ExecContext(ctx, "DELETE FROM embed_chunks WHERE chat_jid = ?", p.chatJID); err != nil {
			return 0, err
		}
	}
	s.vectors.invalidate()

	msgs, err := s.chunkSource(ctx, p.chatJID, startAfterKey, startAfterID)
	if err != nil {
		return 0, err
	}
	chunks := buildChunks(msgs)
	chatName := s.chatNameByJID(ctx, p.chatJID)
	texts := make([]string, len(chunks))
	for i, c := range chunks {
		var b strings.Builder
		if chatName != "" {
			b.WriteString("Chat: " + chatName + "\n")
		}
		for _, m := range c {
			b.WriteString(m.line + "\n")
		}
		texts[i] = b.String()
	}
	const batch = 32
	for i := 0; i < len(chunks); i += batch {
		j := i + batch
		if j > len(chunks) {
			j = len(chunks)
		}
		vecs, err := embed(texts[i:j])
		if err != nil {
			return i, err
		}
		for k, v := range vecs {
			c := chunks[i+k]
			if _, err := s.db.ExecContext(ctx, `INSERT INTO embed_chunks
				(chat_jid, start_key, end_key, last_msg_id, n_messages, model, vec) VALUES (?, ?, ?, ?, ?, ?, ?)`,
				p.chatJID, c[0].key, c[len(c)-1].key, c[len(c)-1].id, len(c), model, encodeVec(v)); err != nil {
				return i + k, err
			}
		}
	}
	if _, err := s.db.ExecContext(ctx, `INSERT INTO embed_state (chat_jid, max_rowid, dirty_from) VALUES (?, ?, NULL)
		ON CONFLICT (chat_jid) DO UPDATE SET max_rowid = excluded.max_rowid, dirty_from = NULL`, p.chatJID, p.maxRowid); err != nil {
		return len(chunks), err
	}
	s.vectors.invalidate()
	return len(chunks), nil
}

// chunkSource returns the visible messages with text of a chat after the
// given (key, id) position, oldest first, as "Sender: text" lines.
func (s *Store) chunkSource(ctx context.Context, chatJID, afterKey, afterID string) ([]chunkMsg, error) {
	q := `SELECT ` + listMessageTimeKey + `, messages.id, messages.sender, messages.is_from_me, coalesce(messages.content, ''),
		coalesce(messages.media_type, ''), coalesce(` + transcriptColumn + `, '')
		FROM messages WHERE messages.chat_jid = ? AND ` + visibleMessage
	args := []any{chatJID}
	if afterKey != "" {
		q += " AND (" + listMessageTimeKey + " > ? OR (" + listMessageTimeKey + " = ? AND messages.id > ?))"
		args = append(args, afterKey, afterKey, afterID)
	}
	q += " ORDER BY 1, messages.id"
	rows, err := s.db.QueryContext(ctx, q, args...)
	if err != nil {
		return nil, err
	}
	type raw struct {
		key, id, sender, content, media, transcript string
		fromMe                                      bool
	}
	var rs []raw
	for rows.Next() {
		var r raw
		if err := rows.Scan(&r.key, &r.id, &r.sender, &r.fromMe, &r.content, &r.media, &r.transcript); err != nil {
			rows.Close()
			return nil, err
		}
		rs = append(rs, r)
	}
	rows.Close()
	if err := rows.Err(); err != nil {
		return nil, err
	}
	names := map[string]string{}
	var out []chunkMsg
	for _, r := range rs {
		text := strings.TrimSpace(r.content)
		if r.transcript != "" {
			text = strings.TrimSpace(text + " [nota de voz] " + r.transcript)
		}
		if text == "" {
			continue // media without caption or transcript adds nothing to search
		}
		if len([]rune(text)) > messageMaxChars {
			text = string([]rune(text)[:messageMaxChars]) + "…"
		}
		who := "Yo"
		if !r.fromMe {
			n, ok := names[r.sender]
			if !ok {
				n = s.GetSenderName(ctx, r.sender)
				names[r.sender] = n
			}
			who = n
		}
		out = append(out, chunkMsg{key: r.key, id: r.id, line: who + ": " + strings.Join(strings.Fields(text), " ")})
	}
	return out, nil
}

func buildChunks(msgs []chunkMsg) [][]chunkMsg {
	var (
		out   [][]chunkMsg
		cur   []chunkMsg
		chars int
		prev  time.Time
	)
	for _, m := range msgs {
		t, _ := time.Parse("2006-01-02 15:04:05.000000000", m.key)
		if len(cur) > 0 && (len(cur) >= chunkMaxMessages || chars+len(m.line) > chunkMaxChars || t.Sub(prev) > chunkMaxGap) {
			out = append(out, cur)
			cur, chars = nil, 0
		}
		cur = append(cur, m)
		chars += len(m.line)
		prev = t
	}
	if len(cur) > 0 {
		out = append(out, cur)
	}
	return out
}

func encodeVec(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(x))
	}
	return b
}

func decodeVec(b []byte) []float32 {
	v := make([]float32, len(b)/4)
	for i := range v {
		v[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return v
}

func (c *vectorCache) invalidate() {
	c.mu.Lock()
	c.valid = false
	c.chunks = nil
	c.mu.Unlock()
}

func (s *Store) loadVectors(ctx context.Context) ([]chunkMeta, error) {
	s.vectors.mu.Lock()
	defer s.vectors.mu.Unlock()
	if s.vectors.valid {
		return s.vectors.chunks, nil
	}
	rows, err := s.db.QueryContext(ctx, "SELECT id, chat_jid, start_key, end_key, vec FROM embed_chunks")
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []chunkMeta
	for rows.Next() {
		var c chunkMeta
		var blob []byte
		if err := rows.Scan(&c.id, &c.chatJID, &c.startKey, &c.endKey, &blob); err != nil {
			return nil, err
		}
		c.vec = decodeVec(blob)
		out = append(out, c)
	}
	if err := rows.Err(); err != nil {
		return nil, err
	}
	s.vectors.chunks, s.vectors.valid = out, true
	return out, nil
}

// ConversationHit is one stretch of conversation found by SemanticSearch.
type ConversationHit struct {
	ChatJID    string    `json:"chat_jid"`
	ChatName   string    `json:"chat_name,omitempty"`
	Score      float64   `json:"score"`
	Similarity float32   `json:"similarity"`
	KeywordHit bool      `json:"keyword_match"`
	Messages   []Message `json:"messages"`
}

// SemanticSearch ranks indexed conversation chunks by similarity to the query
// vector and fuses that ranking with full-text matches (reciprocal rank
// fusion), so both "what it means" and "the exact words" count. The messages
// of each hit are read fresh, so edits and deletions show as they are now.
func (s *Store) SemanticSearch(ctx context.Context, p SearchParams, queryVec []float32, dot func(a, b []float32) float32) ([]ConversationHit, error) {
	limit := p.Limit
	if limit <= 0 {
		limit = 10
	}
	afterKey, beforeKey := "", ""
	if !p.After.IsZero() {
		afterKey = utcTimestampText(p.After)[:29]
	}
	if !p.Before.IsZero() {
		beforeKey = utcTimestampText(p.Before)[:29]
	}
	chunks, err := s.loadVectors(ctx)
	if err != nil {
		return nil, err
	}
	type scored struct {
		idx int
		sim float32
	}
	var sem []scored
	for i, c := range chunks {
		if p.ChatJID != "" && c.chatJID != p.ChatJID {
			continue
		}
		if afterKey != "" && c.endKey <= afterKey {
			continue
		}
		if beforeKey != "" && c.startKey >= beforeKey {
			continue
		}
		sem = append(sem, scored{i, dot(queryVec, c.vec)})
	}
	sort.Slice(sem, func(a, b int) bool { return sem[a].sim > sem[b].sim })

	const rrfK = 60.0
	const pool = 50
	score := map[int]float64{}
	sim := map[int]float32{}
	for rank, sc := range sem {
		if rank >= pool {
			break
		}
		score[sc.idx] += 1 / (rrfK + float64(rank+1))
		sim[sc.idx] = sc.sim
	}
	keyword := map[int]bool{}
	if p.Query != "" {
		hits, err := s.SearchMessages(ctx, SearchParams{Query: p.Query, ChatJID: p.ChatJID, After: p.After, Before: p.Before, Limit: pool})
		if err != nil {
			return nil, err
		}
		byChat := map[string][]int{}
		for i, c := range chunks {
			byChat[c.chatJID] = append(byChat[c.chatJID], i)
		}
		seen := map[int]bool{}
		rank := 0
		for _, h := range hits {
			key := utcTimestampText(h.Timestamp)[:29]
			for _, i := range byChat[h.ChatJID] {
				c := chunks[i]
				if key >= c.startKey && key <= c.endKey && !seen[i] {
					seen[i] = true
					rank++
					score[i] += 1 / (rrfK + float64(rank))
					keyword[i] = true
					if _, ok := sim[i]; !ok {
						sim[i] = dot(queryVec, c.vec)
					}
					break
				}
			}
		}
	}
	order := make([]int, 0, len(score))
	for i := range score {
		order = append(order, i)
	}
	sort.Slice(order, func(a, b int) bool {
		if score[order[a]] != score[order[b]] {
			return score[order[a]] > score[order[b]]
		}
		return sim[order[a]] > sim[order[b]]
	})
	var out []ConversationHit
	for _, i := range order {
		if len(out) >= limit {
			break
		}
		c := chunks[i]
		msgs, err := s.messagesInRange(ctx, c.chatJID, c.startKey, c.endKey)
		if err != nil {
			return nil, err
		}
		if len(msgs) == 0 {
			continue // everything in it was deleted for me since indexing
		}
		out = append(out, ConversationHit{
			ChatJID: c.chatJID, ChatName: msgs[0].ChatName, Score: math.Round(score[i]*1e4) / 1e4,
			Similarity: float32(math.Round(float64(sim[i])*1000) / 1000), KeywordHit: keyword[i], Messages: msgs,
		})
	}
	return out, nil
}

func (s *Store) messagesInRange(ctx context.Context, chatJID, startKey, endKey string) ([]Message, error) {
	rows, err := s.db.QueryContext(ctx, "SELECT "+listMessageColumns+`
		FROM messages JOIN chats ON messages.chat_jid = chats.jid
		WHERE messages.chat_jid = ? AND `+listMessageTimeKey+` BETWEEN ? AND ? AND `+visibleMessage+`
		ORDER BY `+listMessageTimeKey+`, messages.id`, chatJID, startKey, endKey)
	if err != nil {
		return nil, err
	}
	defer rows.Close()
	var out []Message
	for rows.Next() {
		m, err := s.scanListMessageRow(rows)
		if err != nil {
			return nil, err
		}
		out = append(out, m)
	}
	return out, rows.Err()
}
