package sqlite

import (
	"context"
	"database/sql"
	"errors"
	"fmt"
	"regexp"
)

// Migrate creates only the retrieval-owned schema and is safe to repeat.
func (i *Index) Migrate(ctx context.Context) error {
	return i.migrateFTS(ctx, false)
}

func (i *Index) migrateFTS(ctx context.Context, repair bool) error {
	return withTx(ctx, i.db, func(tx *sql.Tx) error {
		// Refuse ambiguous migration targets even though data operations pin main.
		var shadowed, ftsExisted bool
		if err := tx.QueryRowContext(ctx, `SELECT
			EXISTS(SELECT 1 FROM sqlite_temp_master WHERE name COLLATE NOCASE IN (?, ?, ?)),
			EXISTS(SELECT 1 FROM main.sqlite_master WHERE type='table' AND name=? COLLATE NOCASE)`,
			i.table, i.ftsTable, i.stateTable, i.ftsTable).Scan(&shadowed, &ftsExisted); err != nil {
			return fmt.Errorf("migrate sqlite FTS schema: %w", err)
		}
		if shadowed {
			return fmt.Errorf("sqlite index: temporary object shadows the schema for %q", i.table)
		}
		if ftsExisted {
			if err := i.validateExistingFTS(ctx, tx); err != nil {
				return err
			}
		}
		statements, err := i.schemaStatements(ctx, tx, ftsExisted)
		if err != nil {
			return err
		}
		for _, statement := range statements {
			if _, err := tx.ExecContext(ctx, statement); err != nil {
				return fmt.Errorf("migrate sqlite index: %w", err)
			}
		}
		// Continue validating identity/dimension drift even when the FTS
		// generation is already current.
		if err := i.backfillState(ctx, tx); err != nil {
			return err
		}
		version, err := i.ftsVersion(ctx, tx)
		if err != nil {
			return err
		}
		if version == currentFTSVersion && ftsExisted && !repair {
			return nil
		}
		return i.rebuildFTS(ctx, tx)
	})
}

// An existing FTS table is safe to rebuild only when it has the adapter's
// schema and an existing base table has the supported current or legacy schema.
// Legacy indexes have no ownership marker, so their matching schema is the
// strongest available evidence of ownership.
var ownedFTSSchema = regexp.MustCompile(`(?is)^\s*CREATE\s+VIRTUAL\s+TABLE\s+.+?\s+USING\s+fts5\s*\(\s*id\s+UNINDEXED\s*,\s*content\s*,\s*filename\s*\)\s*$`)

func (i *Index) validateExistingFTS(ctx context.Context, tx *sql.Tx) error {
	var definition sql.NullString
	if err := tx.QueryRowContext(ctx, `SELECT sql FROM main.sqlite_master WHERE type='table' AND name=? COLLATE NOCASE`, i.ftsTable).Scan(&definition); err != nil {
		return fmt.Errorf("sqlite index: inspect FTS table: %w", err)
	}
	if !definition.Valid || !ownedFTSSchema.MatchString(definition.String) {
		return fmt.Errorf("sqlite index: existing FTS table %q has an unsupported schema", i.ftsTable)
	}
	return nil
}

// currentFTSVersion records when this adapter last rebuilt FTS from the base table.
// External writes bypassing the adapter invalidate this marker; RepairFTS
// explicitly restores parity after such writes.
const currentFTSVersion = 1

func (i *Index) ftsVersion(ctx context.Context, tx *sql.Tx) (int, error) {
	var version int
	err := tx.QueryRowContext(ctx, fmt.Sprintf(`SELECT fts_version FROM %s WHERE singleton = 1`, i.quotedStateTable)).Scan(&version)
	if errors.Is(err, sql.ErrNoRows) {
		return 0, nil
	}
	if err != nil {
		return 0, fmt.Errorf("sqlite index: read FTS version: %w", err)
	}
	if version > currentFTSVersion {
		return 0, fmt.Errorf("sqlite index: unsupported FTS version %d", version)
	}
	return version, nil
}

func (i *Index) rebuildFTS(ctx context.Context, tx *sql.Tx) error {
	if _, err := tx.ExecContext(ctx, fmt.Sprintf(`DELETE FROM %s`, i.quotedFTSTable)); err != nil {
		return fmt.Errorf("rebuild sqlite FTS index: %w", err)
	}
	if _, err := tx.ExecContext(ctx, fmt.Sprintf(`INSERT INTO %s (id, content, filename) SELECT id, content, filename FROM %s`, i.quotedFTSTable, i.quotedTable)); err != nil {
		return fmt.Errorf("repopulate sqlite FTS index: %w", err)
	}
	if _, err := tx.ExecContext(ctx, fmt.Sprintf(`INSERT INTO %s (singleton, fts_version) VALUES (1, ?) ON CONFLICT(singleton) DO UPDATE SET fts_version=excluded.fts_version`, i.quotedStateTable), currentFTSVersion); err != nil {
		return fmt.Errorf("sqlite index: record FTS version: %w", err)
	}
	return nil
}

// RepairFTS explicitly rebuilds the search table from the base table. Use it
// after external writes to either table; ordinary repeat Migrate skips the
// full rebuild on a current generation. This operation is transactional.
func (i *Index) RepairFTS(ctx context.Context) error {
	return i.migrateFTS(ctx, true)
}
