package main

// content.go: typed message content — plain text or multimodal parts.
//
// The wire/ledger JSON shape is unchanged: content is a JSON string for text,
// an array of parts for multimodal, or null when there is no content.

import (
	"encoding/json"
	"fmt"
	"strings"
)

// Content is the message content: plain text, or a list of multimodal parts.
// The zero value means "no content" (JSON null).
type Content struct {
	Text  string
	Parts []ContentPart
}

// ContentPart is one part of multimodal content.
type ContentPart struct {
	Type     string    `json:"type"`
	Text     string    `json:"text,omitempty"`
	ImageURL *ImageURL `json:"image_url,omitempty"`
	ImageRef *ImageRef `json:"image_ref,omitempty"`
}

// ImageURL is the image_url part payload (a data: URL).
type ImageURL struct {
	URL string `json:"url"`
}

// ImageRef is a stable reference to an attachment file stored under the session root.
type ImageRef struct {
	Path   string `json:"path"`
	Mime   string `json:"mime,omitempty"`
	Source string `json:"source,omitempty"`
}

// TextContent builds plain-text content.
func TextContent(text string) Content {
	return Content{Text: text}
}

// PartsContent builds multimodal content from parts.
func PartsContent(parts ...ContentPart) Content {
	return Content{Parts: parts}
}

// MarshalJSON keeps the wire format: parts array, text string, null when empty.
func (c Content) MarshalJSON() ([]byte, error) {
	if len(c.Parts) > 0 {
		return marshalNoEscape(c.Parts)
	}
	if c.Text == "" {
		return []byte("null"), nil
	}
	return marshalNoEscape(c.Text)
}

// UnmarshalJSON accepts JSON null (no content), a JSON string (text), or an array of parts.
func (c *Content) UnmarshalJSON(data []byte) error {
	if string(data) == "null" {
		*c = Content{}
		return nil
	}
	var s string
	if err := json.Unmarshal(data, &s); err == nil {
		c.Text = s
		c.Parts = nil
		return nil
	}
	var parts []ContentPart
	if err := json.Unmarshal(data, &parts); err == nil {
		c.Parts = parts
		c.Text = ""
		return nil
	}
	return fmt.Errorf("content must be a string, an array of parts, or null")
}

// PlainText returns the text form: the text itself, or the joined text parts.
func (c Content) PlainText() string {
	if len(c.Parts) == 0 {
		return c.Text
	}
	texts := []string{}
	for _, p := range c.Parts {
		if p.Type == "text" {
			texts = append(texts, p.Text)
		}
	}
	return strings.Join(texts, "\n")
}

// parseParts splits content into (joined text, image count, structure-recognizable).
func (c Content) parseParts() (text string, images int, known bool) {
	if len(c.Parts) == 0 {
		return c.Text, 0, true
	}
	texts := []string{}
	known = true
	for _, p := range c.Parts {
		switch p.Type {
		case "text", "input_text":
			texts = append(texts, p.Text)
		case "image_url", "input_image", "image_ref":
			images++
		default:
			if p.ImageURL != nil || p.ImageRef != nil {
				images++
			} else {
				known = false
			}
		}
	}
	return strings.Join(texts, "\n"), images, known
}

// display is the unified display form of user content; pure images render as "images × N".
func (c Content) display() string {
	text, images, _ := c.parseParts()
	text = strings.TrimSpace(text)
	if text != "" && images > 0 {
		return fmt.Sprintf("%s [images × %d]", text, images)
	}
	if images > 0 {
		return fmt.Sprintf("images × %d", images)
	}
	return text
}
