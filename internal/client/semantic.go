package client

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"strings"
	"time"

	"github.com/sealjay/mcp-whatsapp/internal/embed"
	"github.com/sealjay/mcp-whatsapp/internal/store"
)

// ErrSemanticNotConfigured is returned when no embedding model is set.
var ErrSemanticNotConfigured = errors.New("semantic search is not configured: set WHATSAPP_MCP_EMBED_MODEL to a GGUF embedding model (e.g. embeddinggemma-300M-Q8_0.gguf) and build with `make build-whisper`")

// SemanticEnabled reports whether an embedding model is configured and the
// local engine is compiled in.
func (c *Client) SemanticEnabled() bool { return embed.ModelPath() != "" && embed.Available() }

// embedModelName names the index's model so a different model or vector size
// triggers a rebuild.
func embedModelName() string {
	return fmt.Sprintf("%s/d%d", strings.TrimSuffix(filepath.Base(embed.ModelPath()), ".gguf"), embed.Dim)
}

func embedDocuments(texts []string) ([][]float32, error) {
	wrapped := make([]string, len(texts))
	for i, t := range texts {
		wrapped[i] = embed.Prompt(embed.Document, t)
	}
	return embed.Embed(embed.ModelPath(), wrapped)
}

// scheduleIndex updates the semantic index in the background a little after
// new messages, edits or transcripts arrive; bursts (history sync) collapse
// into one pass.
func (c *Client) scheduleIndex() {
	if !c.SemanticEnabled() || !c.indexPending.CompareAndSwap(false, true) {
		return
	}
	time.AfterFunc(15*time.Second, func() {
		c.indexPending.Store(false)
		c.runIndex(context.Background())
	})
}

// runIndex brings the index up to date; only one pass runs at a time.
func (c *Client) runIndex(ctx context.Context) {
	c.indexMu.Lock()
	defer c.indexMu.Unlock()
	start := time.Now()
	n, err := c.store.IndexPending(ctx, embedModelName(), embedDocuments)
	if err != nil {
		c.log.Warnf("Semantic indexing failed after %d chunks: %s", n, c.redactor.Err(err))
		return
	}
	if n > 0 {
		c.log.Infof("Semantic index: embedded %d conversation chunks in %s", n, time.Since(start).Round(time.Millisecond))
	}
}

// SemanticSearchResult is what search_conversations returns.
type SemanticSearchResult struct {
	Hits         []store.ConversationHit
	Chunks       int
	ChatsPending int
}

// SemanticSearch embeds the query and returns the closest stretches of
// conversation, fused with full-text matches. If the index is behind, it is
// first brought up to date (bounded by ctx).
func (c *Client) SemanticSearch(ctx context.Context, p store.SearchParams) (*SemanticSearchResult, error) {
	if !c.SemanticEnabled() {
		return nil, ErrSemanticNotConfigured
	}
	if strings.TrimSpace(p.Query) == "" {
		return nil, errors.New("query is required")
	}
	if st, err := c.store.SemanticStats(ctx); err == nil && st.ChatsPending > 0 && c.indexMu.TryLock() {
		ictx, cancel := context.WithTimeout(ctx, 45*time.Second)
		if _, err := c.store.IndexPending(ictx, embedModelName(), embedDocuments); err != nil && !errors.Is(err, context.DeadlineExceeded) {
			c.log.Warnf("Semantic indexing before search failed: %s", c.redactor.Err(err))
		}
		cancel()
		c.indexMu.Unlock()
	}
	vecs, err := embed.Embed(embed.ModelPath(), []string{embed.Prompt(embed.Query, p.Query)})
	if err != nil {
		return nil, err
	}
	hits, err := c.store.SemanticSearch(ctx, p, vecs[0], embed.Dot)
	if err != nil {
		return nil, err
	}
	st, _ := c.store.SemanticStats(ctx)
	return &SemanticSearchResult{Hits: hits, Chunks: st.Chunks, ChatsPending: st.ChatsPending}, nil
}
