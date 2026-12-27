package main

// Deliverable registration: content-addressed snapshots + JSONL index.
//
// Design:
// - each registration copies the file's current content into <root>/.tiny-agent/deliverables/blobs/<sha256[:16]>-<basename>;
//   content addressing means rewriting the same-named file produces a new version while old snapshots stay intact.
// - metadata is appended to index.jsonl; listing/display reads only the index, never decodes file content.
// - version = number of prior registrations of the same original_path + 1.

import (
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io/fs"
	"mime"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"
)

var deliverableSkipDirs = map[string]bool{
	".git": true, ".tiny-agent": true, "node_modules": true,
	"__pycache__": true, ".venv": true, "venv": true, ".overflow": true,
}

const (
	scanMaxFiles    = 20000 // max files per scan; beyond this we give up scanning the tail
	scanMaxRegister = 50    // max files auto-registered per bash call
)

// Deliverable is one index entry (plus corrupt-line placeholders for listings).
type Deliverable struct {
	Ref          string  `json:"ref"`
	OriginalPath string  `json:"original_path"`
	Version      int     `json:"version"`
	Sha256       string  `json:"sha256"`
	Size         int     `json:"size"`
	Type         string  `json:"type"`
	Source       string  `json:"source"`
	RunID        *string `json:"run_id"`
	Ts           float64 `json:"ts"`
	// listing-only fields for corrupt index lines (never written by register)
	Err string `json:"error,omitempty"`
	Raw string `json:"raw,omitempty"`
}

func deliverableStore(root string) string {
	return filepath.Join(root, ".tiny-agent", "deliverables")
}

func deliverableIndexPath(root string) string {
	return filepath.Join(deliverableStore(root), "index.jsonl")
}

var deliverableMimeByExt = map[string]string{
	".txt": "text/plain", ".md": "text/markdown", ".csv": "text/csv", ".json": "application/json",
	".html": "text/html", ".htm": "text/html", ".js": "text/javascript", ".css": "text/css",
	".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".gif": "image/gif",
	".pdf": "application/pdf", ".py": "text/x-python", ".yaml": "application/yaml", ".yml": "application/yaml",
	".xml": "application/xml", ".zip": "application/zip", ".svg": "image/svg+xml", ".sql": "application/sql",
	".webp": "image/webp", ".bmp": "image/bmp",
}

func deliverableMime(path string) string {
	ext := strings.ToLower(filepath.Ext(path))
	if m, ok := deliverableMimeByExt[ext]; ok {
		return m
	}
	if m := mime.TypeByExtension(ext); m != "" {
		if i := strings.IndexByte(m, ';'); i >= 0 {
			m = strings.TrimSpace(m[:i])
		}
		if m != "" {
			return m
		}
	}
	return "application/octet-stream"
}

// RegisterDeliverable snapshots path's current content into the store and registers it.
// source: originating tool (write_file/edit_file/bash/manual).
// Returns an error if the file is unreadable — the caller decides whether to degrade.
func RegisterDeliverable(root, path, source string, runID *string) (Deliverable, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Deliverable{}, err
	}
	sum := sha256.Sum256(data)
	sha := hex.EncodeToString(sum[:])
	store := deliverableStore(root)
	blobs := filepath.Join(store, "blobs")
	if err := os.MkdirAll(blobs, 0o755); err != nil {
		return Deliverable{}, err
	}
	basename := filepath.Base(path)
	blobName := fmt.Sprintf("%s-%s", sha[:16], basename)
	blobPath := filepath.Join(blobs, blobName)
	if st, err := os.Stat(blobPath); err != nil || st.IsDir() {
		tmp := blobPath + ".tmp"
		if err := os.WriteFile(tmp, data, 0o644); err != nil {
			return Deliverable{}, err
		}
		if err := os.Rename(tmp, blobPath); err != nil {
			return Deliverable{}, err
		}
	}

	existing := ListDeliverables(root)
	abs, err := filepath.Abs(path)
	if err != nil {
		abs = path
	}
	version := 1
	for _, r := range existing {
		if r.OriginalPath == abs {
			version++
		}
	}
	rel, err := filepath.Rel(root, blobPath)
	if err != nil {
		rel = blobPath
	}
	entry := Deliverable{
		Ref:          rel,
		OriginalPath: abs,
		Version:      version,
		Sha256:       sha,
		Size:         len(data),
		Type:         deliverableMime(path),
		Source:       source,
		RunID:        runID,
		Ts:           nowSeconds(),
	}
	index := deliverableIndexPath(root)
	if err := os.MkdirAll(filepath.Dir(index), 0o755); err != nil {
		return Deliverable{}, err
	}
	line, err := marshalNoEscape(entry)
	if err != nil {
		return Deliverable{}, err
	}
	f, err := os.OpenFile(index, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return Deliverable{}, err
	}
	if _, err := f.Write(append(line, '\n')); err != nil {
		f.Close()
		return Deliverable{}, err
	}
	if err := f.Close(); err != nil {
		return Deliverable{}, err
	}
	return entry, nil
}

// ListDeliverables rebuilds the deliverable list from the read-only index; missing index returns empty.
// Corrupt lines are skipped but not silent — counted as placeholder entries.
func ListDeliverables(root string) []Deliverable {
	rows := []Deliverable{}
	index := deliverableIndexPath(root)
	data, err := os.ReadFile(index)
	if err != nil {
		return rows
	}
	for _, raw := range strings.Split(string(data), "\n") {
		line := strings.TrimSpace(raw)
		if line == "" {
			continue
		}
		var d Deliverable
		if err := json.Unmarshal([]byte(line), &d); err != nil {
			rows = append(rows, Deliverable{Err: "corrupt index line", Raw: runeTrunc(line, 100)})
			continue
		}
		rows = append(rows, d)
	}
	return rows
}

// SnapshotMtimes snapshots path→mtime for all files under root (before bash); skips noise directories.
func SnapshotMtimes(root string) map[string]time.Time {
	snap := map[string]time.Time{}
	seen := 0
	_ = filepath.WalkDir(root, func(path string, d fs.DirEntry, err error) error {
		if err != nil {
			return nil
		}
		if d.IsDir() {
			if path != root && deliverableSkipDirs[d.Name()] {
				return fs.SkipDir
			}
			return nil
		}
		seen++
		if seen > scanMaxFiles {
			return fs.SkipAll
		}
		info, infoErr := d.Info()
		if infoErr != nil {
			return nil
		}
		snap[path] = info.ModTime()
		return nil
	})
	return snap
}

// DiffSnapshot returns files that are new or whose mtime increased (no time windows: coarse inode clocks).
func DiffSnapshot(root string, before map[string]time.Time) []string {
	after := SnapshotMtimes(root)
	diff := make([]string, 0)
	for p, mt := range after {
		if b, ok := before[p]; !ok || mt.After(b) {
			diff = append(diff, p)
		}
	}
	// deterministic order (Go map iteration is random; the walk order of the reference implementation is not)
	sort.Strings(diff)
	return diff
}

// RegisterScan registers files created/modified within the bash window per before/after snapshot diff.
func RegisterScan(root string, before map[string]time.Time, runID *string) []Deliverable {
	registered := []Deliverable{}
	diff := DiffSnapshot(root, before)
	if len(diff) > scanMaxRegister {
		diff = diff[:scanMaxRegister]
	}
	for _, path := range diff {
		entry, err := RegisterDeliverable(root, path, "bash", runID)
		if err != nil {
			continue // file deleted between scan and read; skip
		}
		registered = append(registered, entry)
	}
	return registered
}
