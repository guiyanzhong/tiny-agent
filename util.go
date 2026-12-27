package main

import (
	"bytes"
	"encoding/json"
	"time"
	"unicode/utf8"
)

func nowSeconds() float64 {
	return float64(time.Now().UnixNano()) / 1e9
}

// marshalNoEscape marshals like Python's json.dumps(ensure_ascii=False): no HTML escaping, no trailing newline.
func marshalNoEscape(v any) ([]byte, error) {
	var buf bytes.Buffer
	enc := json.NewEncoder(&buf)
	enc.SetEscapeHTML(false)
	if err := enc.Encode(v); err != nil {
		return nil, err
	}
	b := buf.Bytes()
	if len(b) > 0 && b[len(b)-1] == '\n' {
		b = b[:len(b)-1]
	}
	return b, nil
}

func jsonString(v any) string {
	b, err := marshalNoEscape(v)
	if err != nil {
		return ""
	}
	return string(b)
}

func runeLen(s string) int { return utf8.RuneCountInString(s) }

// runeTrunc keeps the first n runes (n <= 0 yields "").
func runeTrunc(s string, n int) string {
	if n <= 0 {
		return ""
	}
	i := 0
	for idx := range s {
		if i == n {
			return s[:idx]
		}
		i++
	}
	return s
}

// runeSlice slices s by rune positions with clamping.
func runeSlice(s string, start, end int) string {
	r := []rune(s)
	if start < 0 {
		start = 0
	}
	if end > len(r) {
		end = len(r)
	}
	if start >= end {
		return ""
	}
	return string(r[start:end])
}

// runeSuffix keeps the last n runes (n <= 0 yields "").
func runeSuffix(s string, n int) string {
	if n <= 0 {
		return ""
	}
	r := []rune(s)
	if n >= len(r) {
		return s
	}
	return string(r[len(r)-n:])
}
