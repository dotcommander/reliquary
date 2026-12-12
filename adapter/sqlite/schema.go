package sqlite

import (
	"context"
	"database/sql"
	"fmt"
	"slices"
	"strings"
)

type column struct {
	name, typ           string
	notNull, primaryKey int
}

// tableColumns inspects main even if the caller has a temporary object with
// the same name. An absent table has no columns. Include generated columns so
// they cannot make a foreign schema appear to match an older adapter layout.
func tableColumns(ctx context.Context, tx *sql.Tx, table string) ([]column, error) {
	rows, err := tx.QueryContext(ctx, `PRAGMA main.table_xinfo(`+quoteIdentifier(table)+`)`)
	if err != nil {
		return nil, fmt.Errorf("sqlite index: inspect %q: %w", table, err)
	}
	defer rows.Close()
	var columns []column
	for rows.Next() {
		var c column
		var cid, hidden int
		var defaultValue sql.NullString
		if err := rows.Scan(&cid, &c.name, &c.typ, &c.notNull, &defaultValue, &c.primaryKey, &hidden); err != nil {
			return nil, fmt.Errorf("sqlite index: inspect columns of %q: %w", table, err)
		}
		if hidden != 0 {
			return nil, fmt.Errorf("sqlite index: unsupported hidden column in %q", table)
		}
		c.name = strings.ToLower(c.name)
		c.typ = strings.ToUpper(c.typ)
		columns = append(columns, c)
	}
	return columns, rows.Err()
}

// Check every existing table before adopting or altering any of them. Legacy
// layouts are exact prefixes of the current layouts, not arbitrary supersets.
func (i *Index) schemaStatements(ctx context.Context, tx *sql.Tx, ftsExisted bool) ([]string, error) {
	base, err := tableColumns(ctx, tx, i.table)
	if err != nil {
		return nil, err
	}
	wantBase := []column{
		{"id", "TEXT", 0, 1}, {"document_id", "TEXT", 1, 0}, {"filename", "TEXT", 1, 0},
		{"content", "TEXT", 1, 0}, {"metadata", "TEXT", 1, 0}, {"embedding", "TEXT", 1, 0},
		{"index_identity", "TEXT", 1, 0}, {"recency_score", "REAL", 1, 0}, {"importance_score", "REAL", 1, 0},
	}
	switch {
	case len(base) == 0 && !ftsExisted:
		// A fresh index. Never rebuild an orphaned FTS table from an empty base.
	case slices.Equal(base, wantBase), slices.Equal(base, wantBase[:7]), slices.Equal(base, wantBase[:6]):
		// Current, pre-salience, or pre-identity layout.
	default:
		return nil, fmt.Errorf("sqlite index: missing or unsupported base schema for %q", i.table)
	}
	state, err := tableColumns(ctx, tx, i.stateTable)
	if err != nil {
		return nil, err
	}
	wantState := []column{
		{"singleton", "INTEGER", 0, 1}, {"index_identity", "TEXT", 0, 0},
		{"embedding_dimension", "INTEGER", 0, 0}, {"fts_version", "INTEGER", 1, 0},
	}
	if len(state) != 0 && !slices.Equal(state, wantState) && !slices.Equal(state, wantState[:3]) {
		return nil, fmt.Errorf("sqlite index: unsupported state schema for %q", i.stateTable)
	}

	var statements []string
	if len(base) == 0 {
		statements = append(statements, fmt.Sprintf(`CREATE TABLE %s (
			id TEXT PRIMARY KEY, document_id TEXT NOT NULL, filename TEXT NOT NULL, content TEXT NOT NULL,
			metadata TEXT NOT NULL, embedding TEXT NOT NULL, index_identity TEXT NOT NULL DEFAULT '',
			recency_score REAL NOT NULL DEFAULT 0, importance_score REAL NOT NULL DEFAULT 0)`, i.quotedTable))
	} else {
		if len(base) == 6 {
			statements = append(statements, `ALTER TABLE `+i.quotedTable+` ADD COLUMN index_identity TEXT NOT NULL DEFAULT ''`)
		}
		if len(base) < len(wantBase) {
			statements = append(statements,
				`ALTER TABLE `+i.quotedTable+` ADD COLUMN recency_score REAL NOT NULL DEFAULT 0`,
				`ALTER TABLE `+i.quotedTable+` ADD COLUMN importance_score REAL NOT NULL DEFAULT 0`)
		}
	}
	// SQLite takes the schema from the index name, not the ON operand.
	statements = append(statements, fmt.Sprintf(`CREATE INDEX IF NOT EXISTS main.%s ON %s(document_id)`,
		quoteIdentifier(i.table+"_document_id"), quoteIdentifier(i.table)))
	if !ftsExisted {
		statements = append(statements, `CREATE VIRTUAL TABLE `+i.quotedFTSTable+` USING fts5(id UNINDEXED, content, filename)`)
	}
	if len(state) == 0 {
		statements = append(statements, fmt.Sprintf(`CREATE TABLE %s (
			singleton INTEGER PRIMARY KEY CHECK (singleton = 1), index_identity TEXT,
			embedding_dimension INTEGER CHECK (embedding_dimension IS NULL OR embedding_dimension > 0),
			fts_version INTEGER NOT NULL DEFAULT 0)`, i.quotedStateTable))
	} else if len(state) == 3 {
		statements = append(statements, `ALTER TABLE `+i.quotedStateTable+` ADD COLUMN fts_version INTEGER NOT NULL DEFAULT 0`)
	}
	return statements, nil
}
