package mcp

import (
	"context"
	"fmt"
	"strings"

	"github.com/mark3labs/mcp-go/mcp"

	"github.com/sealjay/mcp-whatsapp/internal/store"
)

type searchArgs struct {
	Query   string `json:"query"`
	ChatJID string `json:"chat_jid,omitempty"`
	After   string `json:"after,omitempty"`
	Before  string `json:"before,omitempty"`
	Limit   int    `json:"limit,omitempty"`
}

func (a searchArgs) params(maxLimit int) (store.SearchParams, *mcp.CallToolResult) {
	if r := requireNonEmpty("query", a.Query); r != nil {
		return store.SearchParams{}, r
	}
	p := store.SearchParams{Query: a.Query, ChatJID: a.ChatJID, Limit: a.Limit}
	if p.Limit > maxLimit {
		p.Limit = maxLimit
	}
	if a.After != "" {
		t, err := parseTimestamp(a.After)
		if err != nil {
			return p, mcp.NewToolResultError(fmt.Sprintf("invalid 'after': %v", err))
		}
		p.After = t
	}
	if a.Before != "" {
		t, err := parseTimestamp(a.Before)
		if err != nil {
			return p, mcp.NewToolResultError(fmt.Sprintf("invalid 'before': %v", err))
		}
		p.Before = t
	}
	return p, nil
}

// registerSearchTools wires search_messages (full-text) and
// search_conversations (semantic + full-text).
func (s *Server) registerSearchTools() {
	common := []mcp.ToolOption{
		mcp.WithString("chat_jid", mcp.Description("only search this chat ("+jidDesc+")")),
		mcp.WithString("after", mcp.Description("ISO-8601 UTC lower bound on message timestamp (exclusive)")),
		mcp.WithString("before", mcp.Description("ISO-8601 UTC upper bound on message timestamp (exclusive)")),
		mcp.WithReadOnlyHintAnnotation(true),
		mcp.WithDestructiveHintAnnotation(false),
		mcp.WithIdempotentHintAnnotation(true),
		mcp.WithOpenWorldHintAnnotation(false),
	}

	ftsTool := mcp.NewTool("search_messages", append([]mcp.ToolOption{
		mcp.WithDescription(offlineSafePrefix + "Full-text search over cached message text and voice-note transcripts, best match first, ignoring case and accents. Read-only; no side effects. Use it to find exact words, names or numbers; use search_conversations to search by meaning, or list_messages to page through a chat in time order. Returns a formatted text block, one matching message per line followed by its highlighted passage («…»)."),
		mcp.WithString("query", mcp.Required(), mcp.Description(`words to find, all required by default; supports "exact phrase", prefix* and OR / NOT`)),
		mcp.WithNumber("limit", mcp.DefaultNumber(20), mcp.Description("max messages to return (default 20, capped at 100)")),
	}, common...)...)
	s.mcp.AddTool(ftsTool, mcp.NewTypedToolHandler(func(ctx context.Context, _ mcp.CallToolRequest, a searchArgs) (*mcp.CallToolResult, error) {
		p, bad := a.params(100)
		if bad != nil {
			return bad, nil
		}
		hits, err := s.client.Store().SearchMessages(ctx, p)
		if err != nil {
			return mcp.NewToolResultError(err.Error()), nil
		}
		if len(hits) == 0 {
			return mcp.NewToolResultText("No messages match."), nil
		}
		var b strings.Builder
		for _, h := range hits {
			b.WriteString(s.client.Store().FormatMessage(ctx, h.Message, true))
			if h.Snippet != "" {
				b.WriteString("    ↳ " + strings.Join(strings.Fields(h.Snippet), " ") + "\n")
			}
		}
		return mcp.NewToolResultText(b.String()), nil
	}))

	semTool := mcp.NewTool("search_conversations", append([]mcp.ToolOption{
		mcp.WithDescription(offlineSafePrefix + "Search cached chats by meaning: finds stretches of conversation about the query even when they use other words (\"ventilador recargable\" finds \"abanico de batería\"), fused with exact-word matches; voice notes count through their transcripts. Runs a local embedding model; nothing leaves the machine. Read-only; no side effects. Use search_messages for exact words, names or numbers, and get_message_context or list_messages to read more around a hit. Returns a formatted text block of conversation excerpts, best first, each headed by its chat, similarity and whether it also matched the words."),
		mcp.WithString("query", mcp.Required(), mcp.Description("what you are looking for, in natural language")),
		mcp.WithNumber("limit", mcp.DefaultNumber(8), mcp.Description("max conversation excerpts to return (default 8, capped at 25)")),
	}, common...)...)
	s.mcp.AddTool(semTool, mcp.NewTypedToolHandler(func(ctx context.Context, _ mcp.CallToolRequest, a searchArgs) (*mcp.CallToolResult, error) {
		p, bad := a.params(25)
		if bad != nil {
			return bad, nil
		}
		res, err := s.client.SemanticSearch(ctx, p)
		if err != nil {
			return mcp.NewToolResultError(err.Error()), nil
		}
		var b strings.Builder
		if res.ChatsPending > 0 {
			fmt.Fprintf(&b, "(index still catching up: %d chats not yet indexed)\n\n", res.ChatsPending)
		}
		if len(res.Hits) == 0 {
			b.WriteString("No conversations match.")
			return mcp.NewToolResultText(b.String()), nil
		}
		for i, h := range res.Hits {
			name := h.ChatName
			if name == "" {
				name = h.ChatJID
			}
			words := ""
			if h.KeywordHit {
				words = ", matches the words"
			}
			fmt.Fprintf(&b, "### %d. %s (chat_jid %s) — similarity %.2f%s\n", i+1, name, h.ChatJID, h.Similarity, words)
			for _, m := range h.Messages {
				b.WriteString(s.client.Store().FormatMessage(ctx, m, false))
			}
			b.WriteString("\n")
		}
		return mcp.NewToolResultText(b.String()), nil
	}))
}
