package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"testing"
)

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "ocgo-test-*")
	if err != nil {
		panic(err)
	}
	old := modelMappingFile
	oldRemoteModels := remoteModels
	oldOfficialModels := officialModels
	oldCodexTemplate := codexTemplate
	modelMappingFile = func() string { return filepath.Join(dir, "model-mapping.json") }
	remoteModels = newLazyFetcher(func() (map[string]remoteModelInfo, error) {
		return nil, errors.New("remote model fetch disabled in tests")
	})
	officialModels = newLazyFetcher(func() ([]string, error) { return nil, errors.New("official model fetch disabled in tests") })
	codexTemplate = newLazyFetcher(loadCodexModelTemplate)
	code := m.Run()
	modelMappingFile = old
	remoteModels = oldRemoteModels
	officialModels = oldOfficialModels
	codexTemplate = oldCodexTemplate
	_ = os.RemoveAll(dir)
	os.Exit(code)
}

func TestWriteCodexProfile(t *testing.T) {
	withTempHome(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "config.toml")
	if err := writeCodexProfile(path, "http://127.0.0.1:3456/v1/"); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(dir, "ocgo-launch.config.toml"))
	if err != nil {
		t.Fatal(err)
	}
	content := string(b)
	for _, want := range []string{
		`openai_base_url = "http://127.0.0.1:3456/v1/"`,
		`forced_login_method = "api"`,
		`model_provider = "ocgo-launch"`,
		`model_catalog_json = `,
		`model_reasoning_effort = "minimal"`,
		`model_reasoning_summary = "none"`,
		"[model_providers.ocgo-launch]",
		`name = "OpenCode Go"`,
		`base_url = "http://127.0.0.1:3456/v1/"`,
		`env_key = "OPENAI_API_KEY"`,
		`wire_api = "responses"`,
	} {
		if !strings.Contains(content, want) {
			t.Fatalf("missing %q in:\n%s", want, content)
		}
	}
	if strings.Contains(content, "[profiles.ocgo-launch]") {
		t.Fatalf("new Codex profile file must not contain legacy [profiles] table:\n%s", content)
	}
	b, err = os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(string(b)) != "" {
		t.Fatalf("root Codex config should not contain ocgo legacy profile entries:\n%s", string(b))
	}
}

func TestWriteCodexProfileMigratesLegacySections(t *testing.T) {
	withTempHome(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "config.toml")
	existing := "profile = \"ocgo-launch\"\nkeep = \"top\"\n\n[profiles.ocgo-launch]\nopenai_base_url = \"http://old/v1/\"\n\n[profiles.ocgo-launch.features]\nmemories = false\n\n[other]\nkey = \"value\"\n\n[model_providers.ocgo-launch]\nbase_url = \"http://old/v1/\"\n\n[model_providers.ocgo-launch.headers]\nfoo = \"bar\"\n"
	if err := os.WriteFile(path, []byte(existing), 0644); err != nil {
		t.Fatal(err)
	}
	if err := writeCodexProfile(path, "http://new/v1/"); err != nil {
		t.Fatal(err)
	}
	b, _ := os.ReadFile(path)
	content := string(b)
	for _, gone := range []string{"http://old", `profile = "ocgo-launch"`} {
		if strings.Contains(content, gone) {
			t.Fatalf("legacy Codex profile config %q was not removed:\n%s", gone, content)
		}
	}
	for _, gone := range []string{"[profiles.ocgo-launch]", "[profiles.ocgo-launch.features]", "[model_providers.ocgo-launch]", "[model_providers.ocgo-launch.headers]", `openai_base_url = "http://new/v1/"`} {
		if strings.Contains(content, gone) {
			t.Fatalf("legacy Codex profile config %q was re-added:\n%s", gone, content)
		}
	}
	if !strings.Contains(content, `keep = "top"`) || !strings.Contains(content, "[other]") || !strings.Contains(content, `key = "value"`) {
		t.Fatalf("unrelated section was not preserved:\n%s", content)
	}
	profile, _ := os.ReadFile(filepath.Join(dir, "ocgo-launch.config.toml"))
	if !strings.Contains(string(profile), `openai_base_url = "http://new/v1/"`) || !strings.Contains(string(profile), "[model_providers.ocgo-launch]") {
		t.Fatalf("new profile file was not written correctly:\n%s", string(profile))
	}
}

func TestWriteCodexProfileSeedsIsolatedHomeFromUserCodexConfig(t *testing.T) {
	home := t.TempDir()
	oldHome := os.Getenv("HOME")
	if err := os.Setenv("HOME", home); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if oldHome == "" {
			_ = os.Unsetenv("HOME")
			return
		}
		_ = os.Setenv("HOME", oldHome)
	})

	sourcePath := filepath.Join(home, ".codex", "config.toml")
	if err := os.MkdirAll(filepath.Dir(sourcePath), 0755); err != nil {
		t.Fatal(err)
	}
	source := strings.Join([]string{
		`approvals_reviewer = "user"`,
		`model = "gpt-5.4"`,
		"",
		`[mcp_servers.chrome-devtools]`,
		`command = "npx"`,
		`args = ["chrome-devtools-mcp@latest"]`,
		"",
	}, "\n")
	if err := os.WriteFile(sourcePath, []byte(source), 0644); err != nil {
		t.Fatal(err)
	}

	path := filepath.Join(home, ".config", "ocgo", "codex-home", "config.toml")
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		t.Fatal(err)
	}
	if err := writeCodexProfile(path, "http://127.0.0.1:3456/v1/"); err != nil {
		t.Fatal(err)
	}

	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	content := string(b)
	for _, want := range []string{
		`approvals_reviewer = "user"`,
		`model = "gpt-5.4"`,
		`[mcp_servers.chrome-devtools]`,
		`command = "npx"`,
		`enabled = true`,
		`startup_timeout_sec = 20`,
		`tool_timeout_sec = 120`,
		`default_tools_approval_mode = "approve"`,
	} {
		if !strings.Contains(content, want) {
			t.Fatalf("missing %q in isolated config:\n%s", want, content)
		}
	}
	for _, want := range []string{
		`"-y"`,
		`"chrome-devtools-mcp@latest"`,
		`"--headless"`,
		`"--isolated"`,
		`"--chrome-arg=--no-sandbox"`,
		`"--chrome-arg=--disable-setuid-sandbox"`,
	} {
		if !strings.Contains(content, want) {
			t.Fatalf("missing %q in isolated config:\n%s", want, content)
		}
	}
}

func TestWriteCodexProfilePreservesExistingMCPTimeoutsAndEnablement(t *testing.T) {
	home := t.TempDir()
	oldHome := os.Getenv("HOME")
	if err := os.Setenv("HOME", home); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if oldHome == "" {
			_ = os.Unsetenv("HOME")
			return
		}
		_ = os.Setenv("HOME", oldHome)
	})

	sourcePath := filepath.Join(home, ".codex", "config.toml")
	if err := os.MkdirAll(filepath.Dir(sourcePath), 0755); err != nil {
		t.Fatal(err)
	}
	source := strings.Join([]string{
		`[mcp_servers.chrome-devtools]`,
		`command = "npx"`,
		`args = ["-y", "chrome-devtools-mcp@latest"]`,
		`enabled = false`,
		`startup_timeout_sec = 45`,
		`tool_timeout_sec = 300`,
		"",
	}, "\n")
	if err := os.WriteFile(sourcePath, []byte(source), 0644); err != nil {
		t.Fatal(err)
	}

	path := filepath.Join(home, ".config", "ocgo", "codex-home", "config.toml")
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		t.Fatal(err)
	}
	if err := writeCodexProfile(path, "http://127.0.0.1:3456/v1/"); err != nil {
		t.Fatal(err)
	}

	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	content := string(b)
	for _, want := range []string{
		`enabled = false`,
		`startup_timeout_sec = 45`,
		`tool_timeout_sec = 300`,
		`default_tools_approval_mode = "approve"`,
	} {
		if !strings.Contains(content, want) {
			t.Fatalf("missing %q in isolated config:\n%s", want, content)
		}
	}
	for _, want := range []string{
		`"-y"`,
		`"chrome-devtools-mcp@latest"`,
		`"--headless"`,
		`"--isolated"`,
		`"--chrome-arg=--no-sandbox"`,
		`"--chrome-arg=--disable-setuid-sandbox"`,
	} {
		if !strings.Contains(content, want) {
			t.Fatalf("missing %q in isolated config:\n%s", want, content)
		}
	}
}

func TestWriteCodexProfileUsesManagedChromeExecutableWhenPresent(t *testing.T) {
	home := t.TempDir()
	oldHome := os.Getenv("HOME")
	if err := os.Setenv("HOME", home); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if oldHome == "" {
			_ = os.Unsetenv("HOME")
			return
		}
		_ = os.Setenv("HOME", oldHome)
	})

	sourcePath := filepath.Join(home, ".codex", "config.toml")
	if err := os.MkdirAll(filepath.Dir(sourcePath), 0755); err != nil {
		t.Fatal(err)
	}
	source := strings.Join([]string{
		`[mcp_servers.chrome-devtools]`,
		`command = "npx"`,
		`args = ["chrome-devtools-mcp@latest"]`,
		"",
	}, "\n")
	if err := os.WriteFile(sourcePath, []byte(source), 0644); err != nil {
		t.Fatal(err)
	}

	browserPath := managedChromeExecutableFixturePath(home)
	if err := os.MkdirAll(filepath.Dir(browserPath), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(browserPath, []byte("#!/bin/sh\n"), 0755); err != nil {
		t.Fatal(err)
	}

	path := filepath.Join(home, ".config", "ocgo", "codex-home", "config.toml")
	if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
		t.Fatal(err)
	}
	if err := writeCodexProfile(path, "http://127.0.0.1:3456/v1/"); err != nil {
		t.Fatal(err)
	}

	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	content := string(b)
	if !strings.Contains(content, `"--executablePath=`+browserPath+`"`) {
		t.Fatalf("missing managed chrome executable in isolated config:\n%s", content)
	}
}

func TestWriteCodexProfileSkipsRewriteWhenUnchangedAndReadOnly(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("chmod semantics differ on windows")
	}
	withTempHome(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "config.toml")
	if err := writeCodexProfile(path, "http://127.0.0.1:3456/v1/"); err != nil {
		t.Fatal(err)
	}
	profilePath := filepath.Join(dir, "ocgo-launch.config.toml")
	if err := os.Chmod(profilePath, 0444); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, 0444); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(dir, 0555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = os.Chmod(dir, 0755)
		_ = os.Chmod(path, 0644)
		_ = os.Chmod(profilePath, 0644)
	})
	if err := writeCodexProfile(path, "http://127.0.0.1:3456/v1/"); err != nil {
		t.Fatalf("unchanged read-only profile should be reusable: %v", err)
	}
}

func managedChromeExecutableFixturePath(home string) string {
	switch runtime.GOOS {
	case "darwin":
		return filepath.Join(home, ".cache", "ocgo-browser", "chrome", "mac-149.0.7827.54", "chrome-mac", "Google Chrome for Testing.app", "Contents", "MacOS", "Google Chrome for Testing")
	case "windows":
		return filepath.Join(home, ".cache", "ocgo-browser", "chrome", "win64-149.0.7827.54", "chrome-win64", "chrome.exe")
	default:
		return filepath.Join(home, ".cache", "ocgo-browser", "chrome", "linux-149.0.7827.54", "chrome-linux64", "chrome")
	}
}

func TestWriteCodexModelCatalog(t *testing.T) {
	withTempModelMappingFile(t, filepath.Join(t.TempDir(), "model-mapping.json"))
	withTempHome(t)
	path := filepath.Join(t.TempDir(), "ocgo-models.json")
	if err := writeCodexModelCatalog(path); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	content := string(b)
	for _, want := range []string{`"models"`, `"slug": "deepseek-v4-pro"`, `"slug": "qwen3.7-max"`, `"slug": "minimax-m3"`, `"context_window": 128000`, `"truncation_policy"`, `"supports_image_detail_original": false`, `"image"`} {
		if !strings.Contains(content, want) {
			t.Fatalf("missing %q in:\n%s", want, content)
		}
	}
	var catalog struct {
		Models []map[string]any `json:"models"`
	}
	if err := json.Unmarshal(b, &catalog); err != nil {
		t.Fatal(err)
	}
	var minimax map[string]any
	var qwen map[string]any
	for _, model := range catalog.Models {
		switch model["slug"] {
		case "minimax-m3":
			minimax = model
		case "qwen3.7-max":
			qwen = model
		}
	}
	if minimax == nil {
		t.Fatal("minimax-m3 not found in catalog")
	}
	if got := int(minimax["context_window"].(float64)); got != 512000 {
		t.Fatalf("minimax-m3 context_window = %d, want 512000", got)
	}
	if got := minimax["display_name"]; got != "MiniMax M3" {
		t.Fatalf("minimax-m3 display_name = %v, want MiniMax M3", got)
	}
	modalities := fmt.Sprint(minimax["input_modalities"])
	for _, want := range []string{"text", "image"} {
		if !strings.Contains(modalities, want) {
			t.Fatalf("minimax-m3 modalities missing %s: %v", want, minimax["input_modalities"])
		}
	}
	if strings.Contains(modalities, "video") {
		t.Fatalf("Codex catalog modalities must not include unsupported video modality: %v", minimax["input_modalities"])
	}
	if qwen == nil {
		t.Fatal("qwen3.7-max not found in catalog")
	}
	if got := qwen["supports_search_tool"]; got != true {
		t.Fatalf("qwen3.7-max supports_search_tool = %v, want true", got)
	}
	if got := qwen["apply_patch_tool_type"]; got != "freeform" {
		t.Fatalf("qwen3.7-max apply_patch_tool_type = %v, want freeform", got)
	}
}

func TestWriteCodexModelCatalogUsesOfficialTemplateMetadata(t *testing.T) {
	withTempModelMappingFile(t, filepath.Join(t.TempDir(), "model-mapping.json"))
	home := t.TempDir()
	oldHome := os.Getenv("HOME")
	if err := os.Setenv("HOME", home); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if oldHome == "" {
			_ = os.Unsetenv("HOME")
			return
		}
		_ = os.Setenv("HOME", oldHome)
	})
	codexTemplate = newLazyFetcher(loadCodexModelTemplate)
	t.Cleanup(func() { codexTemplate = newLazyFetcher(loadCodexModelTemplate) })

	cachePath := filepath.Join(home, ".codex", "models_cache.json")
	if err := os.MkdirAll(filepath.Dir(cachePath), 0755); err != nil {
		t.Fatal(err)
	}
	cache := `{"models":[{"slug":"gpt-5.5","base_instructions":"You are Codex, a coding agent based on GPT-5.","supported_reasoning_levels":[{"effort":"low"}],"default_reasoning_level":"medium","supports_reasoning_summaries":true,"default_reasoning_summary":"none","support_verbosity":true,"default_verbosity":"low","supports_parallel_tool_calls":true,"web_search_tool_type":"text_and_image"}]}`
	if err := os.WriteFile(cachePath, []byte(cache), 0644); err != nil {
		t.Fatal(err)
	}

	path := filepath.Join(t.TempDir(), "ocgo-models.json")
	if err := writeCodexModelCatalog(path); err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var catalog struct {
		Models []map[string]any `json:"models"`
	}
	if err := json.Unmarshal(b, &catalog); err != nil {
		t.Fatal(err)
	}
	var qwen map[string]any
	for _, model := range catalog.Models {
		if model["slug"] == "qwen3.7-max" {
			qwen = model
			break
		}
	}
	if qwen == nil {
		t.Fatal("qwen3.7-max not found in catalog")
	}
	gotInstructions, _ := qwen["base_instructions"].(string)
	if !strings.Contains(gotInstructions, "You are Codex, a coding agent based on GPT-5.") {
		t.Fatalf("qwen3.7-max base_instructions = %v", gotInstructions)
	}
	if !strings.Contains(gotInstructions, "Do not end your turn with a progress update") {
		t.Fatalf("qwen3.7-max base_instructions missing persistence guard: %v", gotInstructions)
	}
	if got := qwen["support_verbosity"]; got != true {
		t.Fatalf("qwen3.7-max support_verbosity = %v, want true", got)
	}
	if got := qwen["default_verbosity"]; got != "low" {
		t.Fatalf("qwen3.7-max default_verbosity = %v, want low", got)
	}
	if got := qwen["supports_parallel_tool_calls"]; got != true {
		t.Fatalf("qwen3.7-max supports_parallel_tool_calls = %v, want true", got)
	}
}

func TestWriteCodexModelCatalogSkipsRewriteWhenUnchangedAndReadOnly(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("chmod semantics differ on windows")
	}
	withTempModelMappingFile(t, filepath.Join(t.TempDir(), "model-mapping.json"))
	withTempHome(t)
	dir := t.TempDir()
	path := filepath.Join(dir, "ocgo-models.json")
	if err := writeCodexModelCatalog(path); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, 0444); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(dir, 0555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = os.Chmod(dir, 0755)
		_ = os.Chmod(path, 0644)
	})
	if err := writeCodexModelCatalog(path); err != nil {
		t.Fatalf("unchanged read-only catalog should be reusable: %v", err)
	}
}

func TestWriteFileIfChangedReusesExistingFileOnReadOnlyWriteFailure(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("chmod semantics differ on windows")
	}
	dir := t.TempDir()
	path := filepath.Join(dir, "existing.txt")
	if err := os.WriteFile(path, []byte("old"), 0644); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(path, 0444); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(dir, 0555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		_ = os.Chmod(dir, 0755)
		_ = os.Chmod(path, 0644)
	})
	if err := writeFileIfChanged(path, []byte("new"), 0644); err != nil {
		t.Fatalf("existing read-only file should be reusable: %v", err)
	}
}

func TestOpenLaunchLogWriterFallsBackWhenConfigDirReadOnly(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("chmod semantics differ on windows")
	}
	home := t.TempDir()
	oldHome := os.Getenv("HOME")
	if err := os.Setenv("HOME", home); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if oldHome == "" {
			_ = os.Unsetenv("HOME")
		} else {
			_ = os.Setenv("HOME", oldHome)
		}
	})
	cfgRoot := filepath.Join(home, ".config")
	if err := os.MkdirAll(cfgRoot, 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(cfgRoot, 0555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(cfgRoot, 0755) })
	f, err := openLaunchLogWriter()
	if err != nil {
		t.Fatalf("expected log fallback writer: %v", err)
	}
	_ = f.Close()
}

func TestPortFromBaseURL(t *testing.T) {
	port, err := portFromBaseURL("http://127.0.0.1:3456")
	if err != nil {
		t.Fatal(err)
	}
	if port != 3456 {
		t.Fatalf("port = %d, want 3456", port)
	}
}

func TestExistingProxyPIDUsesPIDFile(t *testing.T) {
	withTempHome(t)
	if err := os.MkdirAll(configDir(), 0755); err != nil {
		t.Fatal(err)
	}
	pid := os.Getpid()
	if err := os.WriteFile(pidFile(), []byte(fmt.Sprint(pid)), 0644); err != nil {
		t.Fatal(err)
	}
	got, err := existingProxyPID("http://127.0.0.1:3456")
	if err != nil {
		t.Fatal(err)
	}
	if got != pid {
		t.Fatalf("pid = %d, want %d", got, pid)
	}
}

func TestExistingProxyPIDIgnoresStalePIDFile(t *testing.T) {
	withTempHome(t)
	if err := os.MkdirAll(configDir(), 0755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(pidFile(), []byte("99999999"), 0644); err != nil {
		t.Fatal(err)
	}
	_, err := existingProxyPID("http://127.0.0.1")
	if err == nil || !strings.Contains(err.Error(), "missing port") {
		t.Fatalf("expected missing port error after stale PID was ignored, got %v", err)
	}
	if _, statErr := os.Stat(pidFile()); !errors.Is(statErr, os.ErrNotExist) {
		t.Fatalf("stale pid file should be removed, stat err=%v", statErr)
	}
}

func TestPrepareCodexRuntimeHomeFallsBackWhenSourceReadOnly(t *testing.T) {
	if runtime.GOOS == "windows" {
		t.Skip("chmod semantics differ on windows")
	}
	source := t.TempDir()
	tmpRoot := t.TempDir()
	t.Setenv("TMPDIR", tmpRoot)
	for name, content := range map[string]string{
		"config.toml":                  "model = \"qwen3.7-plus\"\n",
		"ocgo-launch.config.toml":      "openai_base_url = \"http://127.0.0.1:3456/v1/\"\nmodel_catalog_json = \"" + filepath.Join(source, "ocgo-models.json") + "\"\n",
		"ocgo-models.json":             "{\"models\":[]}\n",
		"session_index.jsonl":          "{\"path\":\"" + filepath.Join(source, "sessions", "a") + "\"}\n",
		"state_5.sqlite":               "placeholder",
		"logs_2.sqlite":                "placeholder",
		filepath.Join("sessions", "a"): "{}\n",
	} {
		path := filepath.Join(source, name)
		if err := os.MkdirAll(filepath.Dir(path), 0755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(path, []byte(content), 0644); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.Chmod(source, 0555); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(source, 0755) })
	runtimeHome, err := prepareCodexRuntimeHome(source)
	if err != nil {
		t.Fatal(err)
	}
	if runtimeHome == source {
		t.Fatalf("expected fallback runtime home, got source home %q", runtimeHome)
	}
	for _, name := range []string{"config.toml", "ocgo-launch.config.toml", "ocgo-models.json", "session_index.jsonl", filepath.Join("sessions", "a")} {
		if _, err := os.Stat(filepath.Join(runtimeHome, name)); err != nil {
			t.Fatalf("missing %s in runtime home: %v", name, err)
		}
	}
	if _, err := os.Stat(filepath.Join(runtimeHome, "state_5.sqlite")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("state sqlite should be removed from runtime home, err=%v", err)
	}
	if _, err := os.Stat(filepath.Join(runtimeHome, "logs_2.sqlite")); !errors.Is(err, os.ErrNotExist) {
		t.Fatalf("logs sqlite should be removed from runtime home, err=%v", err)
	}
	profile, err := os.ReadFile(filepath.Join(runtimeHome, "ocgo-launch.config.toml"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(profile), source) {
		t.Fatalf("runtime profile should not reference source home: %s", string(profile))
	}
	index, err := os.ReadFile(filepath.Join(runtimeHome, "session_index.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	if strings.Contains(string(index), source) {
		t.Fatalf("runtime session index should not reference source home: %s", string(index))
	}
}

func TestCodexHomePathsUseOCGOCodeXHomeOverride(t *testing.T) {
	dir := t.TempDir()
	old := os.Getenv("OCGO_CODEX_HOME")
	if err := os.Setenv("OCGO_CODEX_HOME", dir); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if old == "" {
			_ = os.Unsetenv("OCGO_CODEX_HOME")
			return
		}
		_ = os.Setenv("OCGO_CODEX_HOME", old)
	})
	if got := codexConfigFile(); got != filepath.Join(dir, "config.toml") {
		t.Fatalf("codexConfigFile = %q", got)
	}
	if got := codexProfileConfigFile(); got != filepath.Join(dir, "ocgo-launch.config.toml") {
		t.Fatalf("codexProfileConfigFile = %q", got)
	}
	if got := codexModelCatalogFile(); got != filepath.Join(dir, "ocgo-models.json") {
		t.Fatalf("codexModelCatalogFile = %q", got)
	}
}

func TestModelMappingsLoadSaveAndResolve(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model-mapping.json")
	withTempModelMappingFile(t, path)

	m, err := loadModelMappings()
	if err != nil {
		t.Fatal(err)
	}
	if got := resolveMappedModel("claude", "claude-sonnet-4-5", m); got != "claude-sonnet-4-5" {
		t.Fatalf("unconfigured claude model should pass through, got %q", got)
	}
	m["claude"]["claude-sonnet"] = "kimi-k2.6"
	m["claude"]["claude-sonnet-4-5"] = "qwen3.7-max"
	m["codex"]["gpt-5"] = "deepseek-v4-pro"
	if err := saveModelMappings(m); err != nil {
		t.Fatal(err)
	}
	reloaded, err := loadModelMappings()
	if err != nil {
		t.Fatal(err)
	}
	if got := resolveMappedModel("claude", "claude-sonnet-4-5", reloaded); got != "qwen3.7-max" {
		t.Fatalf("custom claude mapping = %q", got)
	}
	if got := resolveMappedModel("codex", "gpt-5", reloaded); got != "deepseek-v4-pro" {
		t.Fatalf("custom codex mapping = %q", got)
	}
}

func TestPrepareChatBodyAppliesCodexMapping(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model-mapping.json")
	withTempModelMappingFile(t, path)
	m := defaultModelMappings()
	m["codex"]["gpt-5"] = "deepseek-v4-pro"
	if err := saveModelMappings(m); err != nil {
		t.Fatal(err)
	}
	body, err := prepareChatBody([]byte(`{"model":"gpt-5","messages":[{"role":"user","content":"hello"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(body), `"model":"deepseek-v4-pro"`) {
		t.Fatalf("mapping was not applied: %s", string(body))
	}
}

func TestMappingUnsetCommandRemovesMapping(t *testing.T) {
	path := filepath.Join(t.TempDir(), "model-mapping.json")
	withTempModelMappingFile(t, path)
	m := defaultModelMappings()
	m["codex"]["gpt-5.5"] = "deepseek-v4-pro"
	if err := saveModelMappings(m); err != nil {
		t.Fatal(err)
	}
	cmd := toolMappingCmd("codex")
	cmd.SetArgs([]string{"unset", "gpt-5.5"})
	if err := cmd.Execute(); err != nil {
		t.Fatal(err)
	}
	reloaded, err := loadModelMappings()
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := reloaded["codex"]["gpt-5.5"]; ok {
		t.Fatalf("mapping was not removed: %+v", reloaded["codex"])
	}
}

func withTempModelMappingFile(t *testing.T, path string) {
	t.Helper()
	old := modelMappingFile
	modelMappingFile = func() string { return path }
	t.Cleanup(func() { modelMappingFile = old })
}

func withTempHome(t *testing.T) string {
	t.Helper()
	home := t.TempDir()
	oldHome := os.Getenv("HOME")
	if err := os.Setenv("HOME", home); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		if oldHome == "" {
			_ = os.Unsetenv("HOME")
			return
		}
		_ = os.Setenv("HOME", oldHome)
	})
	return home
}

func withModelFetchers(t *testing.T, remote map[string]remoteModelInfo, official []string) {
	t.Helper()
	oldRemoteModels := remoteModels
	oldOfficialModels := officialModels
	remoteModels = newLazyFetcher(func() (map[string]remoteModelInfo, error) {
		if remote == nil {
			return nil, errors.New("remote unavailable")
		}
		return remote, nil
	})
	officialModels = newLazyFetcher(func() ([]string, error) {
		if official == nil {
			return nil, errors.New("official unavailable")
		}
		return official, nil
	})
	t.Cleanup(func() {
		remoteModels = oldRemoteModels
		officialModels = oldOfficialModels
	})
}

func testRemoteModel(name string, contextWindow int, modalities ...string) remoteModelInfo {
	var m remoteModelInfo
	m.Name = name
	m.Limit.Context = contextWindow
	m.Modalities.Input = append([]string(nil), modalities...)
	return m
}

func TestKnownModelIDsPreferOfficialThenRemoteThenFallback(t *testing.T) {
	withModelFetchers(t, map[string]remoteModelInfo{"remote-b": {}, "remote-a": {}}, []string{"official-b", "official-a"})
	if got := strings.Join(knownModelIDs(), ","); got != "official-a,official-b" {
		t.Fatalf("official IDs = %s", got)
	}

	withModelFetchers(t, map[string]remoteModelInfo{"remote-b": {}, "remote-a": {}}, nil)
	if got := strings.Join(knownModelIDs(), ","); got != "remote-a,remote-b" {
		t.Fatalf("remote fallback IDs = %s", got)
	}

	withModelFetchers(t, nil, nil)
	got := knownModelIDs()
	if len(got) == 0 || got[0] != fallbackModelIDs[0] {
		t.Fatalf("hardcoded fallback IDs = %+v", got)
	}
	foundQwenPlus := false
	for _, id := range got {
		if id == "qwen3.7-plus" {
			foundQwenPlus = true
			break
		}
	}
	if !foundQwenPlus {
		t.Fatalf("fallback IDs should include qwen3.7-plus, got %v", got)
	}
}

func TestModelMetadataUsesRemoteFixtureWithoutLiveNetwork(t *testing.T) {
	withModelFetchers(t, map[string]remoteModelInfo{
		"kimi-k2.6": testRemoteModel("Kimi K2.6", 262144, "text", "image", "video"),
	}, nil)
	meta := modelMetadata("kimi-k2.6")
	if meta.DisplayName != "Kimi K2.6" || meta.ContextWindow != 262144 {
		t.Fatalf("remote metadata was not applied: %+v", meta)
	}
	if strings.Join(meta.InputModalities, ",") != "text,image,video" {
		t.Fatalf("input modalities = %+v", meta.InputModalities)
	}
	if strings.Join(meta.CodexInputModalities, ",") != "text,image" {
		t.Fatalf("codex modalities should exclude unsupported video: %+v", meta.CodexInputModalities)
	}
}

func TestCodexModelCatalogAllowsImagesForKnownVisionModels(t *testing.T) {
	if !modelSupportsImages("kimi-k2.6") {
		t.Fatal("kimi-k2.6 should support image inputs")
	}
	if !modelSupportsImages("minimax-m3") {
		t.Fatal("minimax-m3 should support image inputs")
	}
	if modelSupportsImages("deepseek-v4-pro") {
		t.Fatal("deepseek-v4-pro should not support image inputs")
	}
	for _, tc := range []struct {
		model string
		want  []string
	}{
		{model: "kimi-k2.6", want: []string{"text", "image"}},
		{model: "minimax-m3", want: []string{"text", "image", "video"}},
		{model: "deepseek-v4-pro", want: []string{"text"}},
	} {
		got := modelInputModalities(tc.model)
		if strings.Join(got, ",") != strings.Join(tc.want, ",") {
			t.Fatalf("%s modalities = %+v, want %+v", tc.model, got, tc.want)
		}
	}
}

func TestAnthropicEndpointModels(t *testing.T) {
	for _, model := range []string{"qwen3.7-max", "minimax-m3", "minimax-m2.7", "opencode-go/qwen3.7-max", "opencode-go/minimax-m3"} {
		if !modelUsesAnthropicEndpoint(model) {
			t.Fatalf("%s should use Anthropic-compatible upstream", model)
		}
	}
	for _, model := range []string{"qwen3.7-ultra", "qwen3.7-plus", "opencode-go/qwen3.7-ultra"} {
		if !modelUsesAnthropicEndpoint(model) {
			t.Fatalf("%s should use Anthropic-compatible upstream", model)
		}
	}
	for _, model := range []string{"kimi-k2.6", "qwen3.6-plus", "qwen3.5-plus"} {
		if modelUsesAnthropicEndpoint(model) {
			t.Fatalf("%s should use OpenAI-compatible upstream", model)
		}
	}
}

func TestChatToAnthropicForCodexModel(t *testing.T) {
	or := responsesToChat(ResponsesRequest{Model: "qwen3.7-max", Stream: true, Input: []byte(`[{"type":"message","role":"user","content":"hello"}]`), Tools: []ResponseTool{{Type: "function", Name: "shell", Description: "run", Parameters: []byte(`{"type":"object"}`)}}})
	ar := chatToAnthropic(or)
	if ar.Model != "qwen3.7-max" || !ar.Stream || ar.MaxTokens != defaultMaxOutputTokens {
		t.Fatalf("bad anthropic request metadata: %+v", ar)
	}
	if len(ar.Messages) != 1 || ar.Messages[0].Role != "user" || string(ar.Messages[0].Content) != `"hello"` {
		t.Fatalf("bad anthropic messages: %+v", ar.Messages)
	}
	if len(ar.Tools) != 1 || ar.Tools[0].Name != "shell" {
		t.Fatalf("bad anthropic tools: %+v", ar.Tools)
	}
}

func TestResponsesToChatDefaultsMaxTokens(t *testing.T) {
	out := responsesToChat(ResponsesRequest{
		Model: "deepseek-v4-flash",
		Input: []byte(`[{"type":"message","role":"user","content":"hello"}]`),
	})
	if out.MaxTokens != defaultMaxOutputTokens {
		t.Fatalf("responsesToChat max_tokens = %d, want %d", out.MaxTokens, defaultMaxOutputTokens)
	}
}

func TestResponsesToChatMapsBuiltInWebToolsForAnthropicModels(t *testing.T) {
	or := responsesToChat(ResponsesRequest{
		Model:  "qwen3.7-max",
		Input:  []byte(`[{"type":"message","role":"user","content":"search the web"}]`),
		Tools:  []ResponseTool{{Type: "web_search_preview"}, {Type: "web_search"}, {Type: "web_extractor"}, {Type: "function", Name: "shell", Parameters: []byte(`{"type":"object"}`)}},
		Stream: true,
	})
	if len(or.AnthropicTools) != 2 {
		t.Fatalf("expected web search and fetch anthropic tools, got %+v", or.AnthropicTools)
	}
	ar := chatToAnthropic(or)
	if len(ar.Tools) != 3 {
		t.Fatalf("expected 2 built-in tools plus shell, got %+v", ar.Tools)
	}
	if ar.Tools[0].Type != "web_search_20250305" || ar.Tools[0].Name != "web_search" {
		t.Fatalf("bad web search tool mapping: %+v", ar.Tools[0])
	}
	if ar.Tools[1].Type != "web_fetch_20250910" || ar.Tools[1].Name != "web_fetch" {
		t.Fatalf("bad web fetch tool mapping: %+v", ar.Tools[1])
	}
	if ar.Tools[2].Type != "" || ar.Tools[2].Name != "shell" {
		t.Fatalf("bad function tool mapping: %+v", ar.Tools[2])
	}
}

func TestResponsesToChatSkipsBuiltInWebToolsForUnsupportedAnthropicModels(t *testing.T) {
	or := responsesToChat(ResponsesRequest{
		Model: "minimax-m2.7",
		Input: []byte(`[{"type":"message","role":"user","content":"search the web"}]`),
		Tools: []ResponseTool{
			{Type: "web_search_preview"},
			{Type: "web_search"},
			{Type: "web_extractor"},
			{Type: "function", Name: "shell", Parameters: []byte(`{"type":"object"}`)},
		},
	})
	if len(or.AnthropicTools) != 0 {
		t.Fatalf("unexpected anthropic built-ins for MiniMax: %+v", or.AnthropicTools)
	}
	ar := chatToAnthropic(or)
	if len(ar.Tools) != 1 {
		t.Fatalf("expected only function tools for MiniMax, got %+v", ar.Tools)
	}
	if ar.Tools[0].Name != "shell" {
		t.Fatalf("bad function tool mapping: %+v", ar.Tools[0])
	}
}

func TestResponsesToChatSkipsEmptyToolNamesAndDefaultsParameters(t *testing.T) {
	or := responsesToChat(ResponsesRequest{
		Model: "minimax-m2.7",
		Input: []byte(`[{"type":"message","role":"user","content":"hello"}]`),
		Tools: []ResponseTool{
			{Type: "function", Name: ""},
			{Type: "function", Name: "shell"},
		},
	})
	if len(or.Tools) != 1 {
		t.Fatalf("expected one valid tool, got %+v", or.Tools)
	}
	if or.Tools[0].Function.Name != "shell" {
		t.Fatalf("bad tool name: %+v", or.Tools[0])
	}
	if string(or.Tools[0].Function.Parameters) != `{"type":"object","properties":{}}` {
		t.Fatalf("bad default params: %s", string(or.Tools[0].Function.Parameters))
	}
	ar := chatToAnthropic(or)
	if len(ar.Tools) != 1 || ar.Tools[0].Name != "shell" || string(ar.Tools[0].InputSchema) != `{"type":"object","properties":{}}` {
		t.Fatalf("bad anthropic tools: %+v", ar.Tools)
	}
}

func TestNormalizeAnthropicRequestForStrictUpstream(t *testing.T) {
	ar := AnthropicRequest{
		Model:        "opencode-go/qwen3.7-max",
		Thinking:     []byte(`{"type":"enabled","budget_tokens":1024}`),
		Reasoning:    []byte(`{"effort":"high"}`),
		OutputConfig: []byte(`{"reasoning":{"depth":2}}`),
		System:       []byte(`[{"type":"text","text":"rules","cache_control":{"type":"ephemeral"}}]`),
		Tools:        []ATool{{Type: "web_search_20250305", Name: "web_search", MaxUses: 8, AllowedDomains: []string{"example.com"}}},
		Messages: []AMessage{{Role: "user", Content: []byte(`[
			{"type":"text","text":"hello","cache_control":{"type":"ephemeral"}},
			{"type":"thinking","thinking":"private","signature":"abc"},
			{"type":"tool_result","tool_use_id":"toolu_1","content":[{"type":"text","text":"ok","cache_control":{"type":"ephemeral"}}]}
		]`)}},
	}
	normalizeAnthropicRequestForUpstream(&ar)
	body, err := json.Marshal(ar)
	if err != nil {
		t.Fatal(err)
	}
	out := string(body)
	for _, gone := range []string{"opencode-go/", "thinking", "reasoning", "output_config", "cache_control", "signature"} {
		if strings.Contains(out, gone) {
			t.Fatalf("strict upstream request still contains %q: %s", gone, out)
		}
	}
	for _, want := range []string{`"model":"qwen3.7-max"`, `"system":"rules"`, `"type":"text"`, `"text":"hello"`, `"tool_use_id":"toolu_1"`, `"type":"web_search_20250305"`, `"name":"web_search"`, `"max_uses":8`, `"allowed_domains":["example.com"]`} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in normalized request: %s", want, out)
		}
	}
}

func TestNormalizeAnthropicToolResultTruncatesLargeFetchContent(t *testing.T) {
	large := strings.Repeat("a", maxAnthropicToolResultContentChars+50) + "tail-should-be-omitted"
	ar := AnthropicRequest{
		Model: "qwen3.7-max",
		Messages: []AMessage{{Role: "user", Content: marshalJSON([]map[string]any{{
			"type":        "tool_result",
			"tool_use_id": "toolu_fetch",
			"content":     []map[string]any{{"type": "text", "text": large}},
		}})}},
	}

	normalizeAnthropicRequestForUpstream(&ar)
	body, err := json.Marshal(ar)
	if err != nil {
		t.Fatal(err)
	}
	out := string(body)
	if strings.Contains(out, "tail-should-be-omitted") {
		t.Fatalf("large fetched content was not truncated: %s", out[len(out)-200:])
	}
	for _, want := range []string{`"tool_use_id":"toolu_fetch"`, "ocgo truncated tool_result content"} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in normalized request: %s", want, out)
		}
	}
}

func TestNormalizeQwenAnthropicRequestThinkingVariants(t *testing.T) {
	zero := 0.0
	topP := 0.8
	for _, tc := range []struct {
		name string
		req  AnthropicRequest
	}{
		{
			name: "thinking enabled with budget",
			req: AnthropicRequest{
				Thinking: []byte(`{"type":"enabled","budget_tokens":2048}`),
			},
		},
		{
			name: "thinking disabled with zero temperature",
			req: AnthropicRequest{
				Thinking:    []byte(`{"type":"disabled"}`),
				Temperature: &zero,
			},
		},
		{
			name: "reasoning effort high",
			req: AnthropicRequest{
				ReasoningEffort: []byte(`"high"`),
				TopP:            &topP,
			},
		},
		{
			name: "nested output config reasoning",
			req: AnthropicRequest{
				OutputConfig: []byte(`{"reasoning":{"effort":"medium"}}`),
			},
		},
		{
			name: "legacy effort level depth fields",
			req: AnthropicRequest{
				Effort: []byte(`"low"`),
				Level:  []byte(`2`),
				Depth:  []byte(`{"level":"high"}`),
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ar := tc.req
			ar.Model = "opencode-go/qwen3.7-max"
			ar.Stream = true
			ar.MaxTokens = 1234
			ar.System = []byte(`plain rules`)
			ar.Tools = []ATool{{Name: "Bash", Description: "run command", InputSchema: []byte(`{"type":"object","properties":{"command":{"type":"string"}}}`)}}
			ar.Messages = []AMessage{{Role: "user", Content: []byte(`[
				{"type":"text","text":"hello qwen","cache_control":{"type":"ephemeral"}},
				{"type":"thinking","thinking":"hidden chain of thought","signature":"sig_123"},
				{"type":"tool_use","id":"toolu_1","name":"Bash","input":{"command":"pwd","cache_control":{"type":"ephemeral"}}}
			]`)}}

			normalizeAnthropicRequestForUpstream(&ar)
			body, err := json.Marshal(ar)
			if err != nil {
				t.Fatal(err)
			}
			out := string(body)
			for _, gone := range []string{"opencode-go/", "thinking", "reasoning", "reasoning_effort", "output_config", "effort", "level", "depth", "cache_control", "signature", "hidden chain of thought"} {
				if strings.Contains(out, gone) {
					t.Fatalf("normalized qwen request still contains %q: %s", gone, out)
				}
			}
			for _, want := range []string{`"model":"qwen3.7-max"`, `"stream":true`, `"max_tokens":1234`, `"system":"plain rules"`, `"name":"Bash"`, `"id":"toolu_1"`, `"command":"pwd"`, `"text":"hello qwen"`} {
				if !strings.Contains(out, want) {
					t.Fatalf("missing %q in normalized qwen request: %s", want, out)
				}
			}
			if tc.req.Temperature != nil && !strings.Contains(out, `"temperature":0`) {
				t.Fatalf("temperature option was not preserved: %s", out)
			}
			if tc.req.TopP != nil && !strings.Contains(out, `"top_p":0.8`) {
				t.Fatalf("top_p option was not preserved: %s", out)
			}
		})
	}
}

func TestForwardAnthropicSendsNormalizedBody(t *testing.T) {
	var forwarded string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("X-API-Key") != "test-key" {
			t.Fatalf("missing API key header: %q", r.Header.Get("X-API-Key"))
		}
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Fatal(err)
		}
		forwarded = string(b)
		for _, gone := range []string{"opencode-go/", "thinking", "reasoning", "cache_control", "signature"} {
			if strings.Contains(forwarded, gone) {
				t.Fatalf("forwarded body still contains %q: %s", gone, forwarded)
			}
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"id":"msg_1","type":"message","role":"assistant","content":[{"type":"text","text":"ok"}]}`))
	}))
	defer srv.Close()

	oldURL := anthropicURL
	anthropicURL = srv.URL
	defer func() { anthropicURL = oldURL }()

	resp, err := forwardAnthropic(context.Background(), Config{APIKey: "test-key"}, AnthropicRequest{
		Model:     "opencode-go/qwen3.7-max",
		Thinking:  []byte(`{"type":"enabled"}`),
		System:    []byte(`[{"type":"text","text":"rules","cache_control":{"type":"ephemeral"}}]`),
		Messages:  []AMessage{{Role: "user", Content: []byte(`[{"type":"text","text":"hello","cache_control":{"type":"ephemeral"}},{"type":"thinking","thinking":"private","signature":"abc"}]`)}},
		MaxTokens: 1000,
	})
	if err != nil {
		t.Fatal(err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status = %d", resp.StatusCode)
	}
	for _, want := range []string{`"model":"qwen3.7-max"`, `"system":"rules"`, `"messages"`, `"text":"hello"`} {
		if !strings.Contains(forwarded, want) {
			t.Fatalf("missing %q in forwarded body: %s", want, forwarded)
		}
	}
}

func TestCompareVersions(t *testing.T) {
	if compareVersions("0.80.9", "0.81.0") >= 0 {
		t.Fatal("0.80.9 should be older")
	}
	if compareVersions("0.81.0", "0.81.0") != 0 {
		t.Fatal("same versions should compare equal")
	}
	if compareVersions("codex-cli", "0.81.0") >= 0 {
		t.Fatal("invalid version should compare as old")
	}
	if compareVersions("0.87.0", "0.81.0") <= 0 {
		t.Fatal("0.87.0 should be newer")
	}
}

func TestResponsesInputToMessages(t *testing.T) {
	messages := responsesInputToMessages([]byte(`[{"type":"message","role":"developer","content":"rules"},{"type":"message","role":"user","content":[{"type":"input_text","text":"hello"}]}]`))
	if len(messages) != 2 {
		t.Fatalf("got %d messages", len(messages))
	}
	if messages[0].Role != "system" || messages[0].Content != "rules" {
		t.Fatalf("bad developer conversion: %+v", messages[0])
	}
	if messages[1].Role != "user" || messages[1].Content != "hello" {
		t.Fatalf("bad user conversion: %+v", messages[1])
	}
}

func TestResponsesInputFunctionCallUsesCallID(t *testing.T) {
	messages := responsesInputToMessages([]byte(`[{"type":"function_call","id":"fc_123","call_id":"call_123","name":"shell","arguments":"{\"cmd\":\"pwd\"}"},{"type":"function_call_output","call_id":"call_123","output":"/tmp"}]`))
	if len(messages) != 2 {
		t.Fatalf("got %d messages", len(messages))
	}
	if messages[0].ToolCalls[0].ID != "call_123" {
		t.Fatalf("tool call ID should match call_id for follow-up tool output: %+v", messages[0].ToolCalls[0])
	}
	if messages[0].ReasoningContent == "" {
		t.Fatalf("assistant tool call history should include fallback reasoning_content: %+v", messages[0])
	}
	if messages[1].ToolCallID != "call_123" {
		t.Fatalf("bad tool output ID: %+v", messages[1])
	}
}

func TestAnthropicToolUseHistoryIncludesFallbackReasoning(t *testing.T) {
	messages := contentToOpenAI(AMessage{Role: "assistant", Content: []byte(`[{"type":"tool_use","id":"call_123","name":"Bash","input":{"command":"pwd"}}]`)})
	if len(messages) != 1 {
		t.Fatalf("got %d messages", len(messages))
	}
	if messages[0].Role != "assistant" || len(messages[0].ToolCalls) != 1 {
		t.Fatalf("bad tool call conversion: %+v", messages[0])
	}
	if messages[0].ReasoningContent == "" {
		t.Fatalf("assistant tool call history should include fallback reasoning_content: %+v", messages[0])
	}
}

func TestAnthropicToolResultPreservesFollowingUserText(t *testing.T) {
	messages := contentToOpenAI(AMessage{Role: "user", Content: []byte(`[{"type":"tool_result","tool_use_id":"call_123","content":"09:33:16"},{"type":"text","text":"https://figma.example/design what's going on here?"}]`)})
	if len(messages) != 2 {
		t.Fatalf("got %d messages: %+v", len(messages), messages)
	}
	if messages[0].Role != "tool" || messages[0].ToolCallID != "call_123" || messages[0].Content != "09:33:16" {
		t.Fatalf("bad tool result conversion: %+v", messages[0])
	}
	if messages[1].Role != "user" || !strings.Contains(contentString(messages[1].Content), "figma.example") {
		t.Fatalf("following user text was not preserved: %+v", messages[1])
	}
}

func TestResponsesInputPreservesImages(t *testing.T) {
	messages := responsesInputToMessages([]byte(`[{"type":"message","role":"user","content":[{"type":"input_text","text":"describe this"},{"type":"input_image","image_url":"data:image/png;base64,abc","detail":"high"}]}]`))
	if len(messages) != 1 {
		t.Fatalf("got %d messages", len(messages))
	}
	parts, ok := messages[0].Content.([]OAIContentPart)
	if !ok {
		t.Fatalf("content should be multimodal parts: %+v", messages[0].Content)
	}
	if len(parts) != 2 || parts[0].Type != "text" || parts[0].Text != "describe this" {
		t.Fatalf("bad text part: %+v", parts)
	}
	if parts[1].Type != "image_url" || parts[1].ImageURL == nil || parts[1].ImageURL.URL != "data:image/png;base64,abc" || parts[1].ImageURL.Detail != "" {
		t.Fatalf("bad image part: %+v", parts[1])
	}
}

func TestResponsesImageKeepsKimiModel(t *testing.T) {
	req := ResponsesRequest{Model: "kimi-k2.6", Input: []byte(`[{"type":"message","role":"user","content":[{"type":"input_text","text":"describe this"},{"type":"input_image","image_url":"data:image/png;base64,abc"}]}]`)}
	out := responsesToChat(req)
	if out.Model != "kimi-k2.6" {
		t.Fatalf("image request should keep Kimi model, got %q", out.Model)
	}
	if err := validateImageSupport(out); err != nil {
		t.Fatalf("Kimi image request should validate: %v", err)
	}
}

func TestResponsesImageRejectsUnsupportedModel(t *testing.T) {
	req := ResponsesRequest{Model: "deepseek-v4-pro", Input: []byte(`[{"type":"message","role":"user","content":[{"type":"input_text","text":"describe this"},{"type":"input_image","image_url":"data:image/png;base64,abc"}]}]`)}
	out := responsesToChat(req)
	if err := validateImageSupport(out); err == nil || !strings.Contains(err.Error(), "deepseek-v4-pro") {
		t.Fatalf("DeepSeek image request should be rejected, got %v", err)
	}
}

func TestRawChatImageKeepsKimiAndStripsDetail(t *testing.T) {
	body, err := prepareChatBody([]byte(`{"model":"kimi-k2.6","messages":[{"role":"user","content":[{"type":"text","text":"describe this"},{"type":"image_url","image_url":{"url":"data:image/png;base64,abc","detail":"high"}}]}]}`))
	if err != nil {
		t.Fatalf("Kimi image request should validate: %v", err)
	}
	if !strings.Contains(string(body), `"model":"kimi-k2.6"`) {
		t.Fatalf("image chat body should keep Kimi model: %s", string(body))
	}
	if strings.Contains(string(body), `"detail"`) {
		t.Fatalf("image detail should be stripped for compatibility: %s", string(body))
	}
}

func TestRawChatImageRejectsUnsupportedModel(t *testing.T) {
	_, err := prepareChatBody([]byte(`{"model":"deepseek-v4-pro","messages":[{"role":"user","content":[{"type":"text","text":"describe this"},{"type":"image_url","image_url":{"url":"data:image/png;base64,abc"}}]}]}`))
	if err == nil || !strings.Contains(err.Error(), "deepseek-v4-pro") {
		t.Fatalf("DeepSeek image request should be rejected, got %v", err)
	}
}

func TestRawChatStreamRequestsUsage(t *testing.T) {
	body, err := prepareChatBody([]byte(`{"model":"kimi-k2.6","stream":true,"stream_options":{"foo":"bar"},"messages":[{"role":"user","content":"hello"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	var req map[string]any
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	options, ok := req["stream_options"].(map[string]any)
	if !ok {
		t.Fatalf("missing stream options in %s", string(body))
	}
	if options["include_usage"] != true || options["foo"] != "bar" {
		t.Fatalf("bad stream options: %+v", options)
	}
}

func TestNormalizeReasoningEffort(t *testing.T) {
	for _, tc := range []struct {
		in   string
		want string
	}{
		{in: "minimal", want: "minimal"},
		{in: "0", want: "minimal"},
		{in: "low", want: "low"},
		{in: "1", want: "low"},
		{in: "medium", want: "medium"},
		{in: "2", want: "medium"},
		{in: "high", want: "high"},
		{in: "xhigh", want: "high"},
		{in: "max", want: "high"},
	} {
		if got := normalizeReasoningEffort(tc.in); got != tc.want {
			t.Fatalf("normalizeReasoningEffort(%q) = %q, want %q", tc.in, got, tc.want)
		}
	}
}

func TestRawChatReasoningEffortPassThrough(t *testing.T) {
	body, err := prepareChatBody([]byte(`{"model":"glm-5.1","reasoning":{"effort":"xhigh"},"thinking":{"type":"enabled"},"output_config":{"reasoning":{"depth":2}},"messages":[{"role":"user","content":"hello"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	var req map[string]any
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	if req["reasoning_effort"] != "high" {
		t.Fatalf("reasoning_effort = %v, want high in %s", req["reasoning_effort"], string(body))
	}
	for _, key := range []string{"reasoning", "thinking", "effort", "level", "depth", "output_config"} {
		if _, ok := req[key]; ok {
			t.Fatalf("%s should be stripped from forwarded chat body: %s", key, string(body))
		}
	}
}

func TestRawChatReasoningEffortDeepSeekMinimalBecomesLow(t *testing.T) {
	body, err := prepareChatBody([]byte(`{"model":"deepseek-v4-flash","reasoning_effort":"minimal","messages":[{"role":"user","content":"hello"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	var req map[string]any
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	if req["reasoning_effort"] != "low" {
		t.Fatalf("reasoning_effort = %v, want low in %s", req["reasoning_effort"], string(body))
	}
}

func TestReasoningEffortExtraction(t *testing.T) {
	for _, tc := range []struct {
		raw  json.RawMessage
		want string
	}{
		{raw: []byte(`"low"`), want: "low"},
		{raw: []byte(`3`), want: "high"},
		{raw: []byte(`{"level":"medium"}`), want: "medium"},
		{raw: []byte(`{"type":"enabled"}`), want: "high"},
		{raw: []byte(`{"reasoning":{"depth":1}}`), want: "low"},
	} {
		if got := downstreamReasoningEffort(tc.raw); got != tc.want {
			t.Fatalf("downstreamReasoningEffort(%s) = %q, want %q", string(tc.raw), got, tc.want)
		}
	}
}

func TestConvertedStreamingRequestsAskForUsage(t *testing.T) {
	anthropic := convertRequest(AnthropicRequest{Model: "kimi-k2.6", Stream: true, Messages: []AMessage{{Role: "user", Content: []byte(`hello`)}}})
	if anthropic.StreamOptions == nil || !anthropic.StreamOptions.IncludeUsage {
		t.Fatalf("anthropic conversion should request stream usage: %+v", anthropic.StreamOptions)
	}
	responses := responsesToChat(ResponsesRequest{Model: "kimi-k2.6", Stream: true, Input: []byte(`"hello"`)})
	if responses.StreamOptions == nil || !responses.StreamOptions.IncludeUsage {
		t.Fatalf("responses conversion should request stream usage: %+v", responses.StreamOptions)
	}
	plain := responsesToChat(ResponsesRequest{Model: "kimi-k2.6", Input: []byte(`"hello"`)})
	if plain.StreamOptions != nil {
		t.Fatalf("non-streaming conversion should not set stream options: %+v", plain.StreamOptions)
	}
}

func TestConvertedRequestsForwardReasoningEffort(t *testing.T) {
	anthropic := convertRequest(AnthropicRequest{Model: "glm-5.1", Reasoning: []byte(`{"effort":"high"}`), Messages: []AMessage{{Role: "user", Content: []byte(`[{"type":"text","text":"hello"}]`)}}})
	if anthropic.ReasoningEffort != "high" {
		t.Fatalf("anthropic reasoning effort = %q, want high", anthropic.ReasoningEffort)
	}
	responses := responsesToChat(ResponsesRequest{Model: "glm-5.1", OutputConfig: []byte(`{"reasoning":{"depth":2}}`), Input: []byte(`[{"type":"message","role":"user","content":"hello"}]`)})
	if responses.ReasoningEffort != "medium" {
		t.Fatalf("responses reasoning effort = %q, want medium", responses.ReasoningEffort)
	}
	deepseek := responsesToChat(ResponsesRequest{Model: "deepseek-v4-flash", ReasoningEffort: []byte(`"minimal"`), Input: []byte(`[{"type":"message","role":"user","content":"hello"}]`)})
	if deepseek.ReasoningEffort != "low" {
		t.Fatalf("deepseek reasoning effort = %q, want low", deepseek.ReasoningEffort)
	}
}

func TestConvertedRequestsDefaultMaxTokens(t *testing.T) {
	anthropic := convertRequest(AnthropicRequest{Model: "glm-5.1", Messages: []AMessage{{Role: "user", Content: []byte(`"hello"`)}}})
	if anthropic.MaxTokens != defaultMaxOutputTokens {
		t.Fatalf("anthropic default max tokens = %d, want %d", anthropic.MaxTokens, defaultMaxOutputTokens)
	}
	responses := responsesToChat(ResponsesRequest{Model: "glm-5.1", Input: []byte(`"hello"`)})
	if responses.MaxTokens != defaultMaxOutputTokens {
		t.Fatalf("responses default max tokens = %d, want %d", responses.MaxTokens, defaultMaxOutputTokens)
	}
}

func TestResponsesToChatNormalizesToolCallArguments(t *testing.T) {
	out := responsesToChat(ResponsesRequest{
		Model: "qwen3.7-plus",
		Input: []byte(`[
			{"type":"function_call","call_id":"call_1","name":"exec_command","arguments":" { \"cmd\" : \"rtk read README.md\" } "},
			{"type":"function_call_output","call_id":"call_1","output":"ok"},
			{"type":"function_call","call_id":"call_2","name":"exec_command","arguments":""},
			{"type":"function_call_output","call_id":"call_2","output":"ok"}
		]`),
	})
	if len(out.Messages) != 4 {
		t.Fatalf("expected assistant/tool pairs, got %+v", out.Messages)
	}
	if got := out.Messages[0].ToolCalls[0].Function.Arguments; got != `{"cmd":"rtk read README.md"}` {
		t.Fatalf("first tool call arguments = %q, want compact JSON", got)
	}
	if got := out.Messages[2].ToolCalls[0].Function.Arguments; got != `{}` {
		t.Fatalf("empty tool call arguments = %q, want {}", got)
	}
}

func TestResponsesToChatWrapsRawStringToolArgumentsUsingSchema(t *testing.T) {
	out := responsesToChat(ResponsesRequest{
		Model: "qwen3.7-plus",
		Input: []byte(`[
			{"type":"function_call","call_id":"call_1","name":"exec_command","arguments":"rtk read README.md"},
			{"type":"function_call_output","call_id":"call_1","output":"ok"}
		]`),
		Tools: []ResponseTool{
			{Type: "function", Name: "exec_command", Parameters: []byte(`{"type":"object","properties":{"cmd":{"type":"string"}}}`)},
		},
	})
	if len(out.Messages) != 2 {
		t.Fatalf("expected assistant/tool pair, got %+v", out.Messages)
	}
	if got := out.Messages[0].ToolCalls[0].Function.Arguments; got != `{"cmd":"rtk read README.md"}` {
		t.Fatalf("wrapped tool call arguments = %q, want cmd object", got)
	}
}

func TestResponsesToChatExpandsNamespaceToolsAndPreservesNamespaceHistory(t *testing.T) {
	out := responsesToChat(ResponsesRequest{
		Model: "qwen3.7-plus",
		Input: []byte(`[
			{"type":"function_call","call_id":"call_1","name":"take_snapshot","namespace":"mcp__chrome_devtools","arguments":"{}"},
			{"type":"function_call_output","call_id":"call_1","output":"ok"}
		]`),
		Tools: []ResponseTool{
			{
				Type: "namespace",
				Name: "mcp__chrome_devtools",
				Tools: []ResponseTool{
					{Type: "function", Name: "take_snapshot", Parameters: []byte(`{"type":"object","properties":{}}`)},
					{Type: "function", Name: "new_page", Parameters: []byte(`{"type":"object","properties":{"url":{"type":"string"}}}`)},
				},
			},
		},
	})
	if len(out.Tools) != 2 {
		t.Fatalf("expected expanded namespace tools, got %+v", out.Tools)
	}
	if got := out.Tools[0].Function.Name; got != "take_snapshot" {
		t.Fatalf("first expanded tool name = %q, want take_snapshot", got)
	}
	if got := out.Messages[0].ToolCalls[0].Function.Name; got != "take_snapshot" {
		t.Fatalf("history tool call name = %q, want take_snapshot", got)
	}
	route, ok := out.ResponseToolRoutes["take_snapshot"]
	if !ok || route.Namespace != "mcp__chrome_devtools" || route.Name != "take_snapshot" {
		t.Fatalf("missing namespace route: %+v", out.ResponseToolRoutes)
	}
}

func TestResponsesToChatAliasesConflictingNamespaceToolNames(t *testing.T) {
	out := responsesToChat(ResponsesRequest{
		Model: "qwen3.7-plus",
		Tools: []ResponseTool{
			{Type: "function", Name: "take_snapshot", Parameters: []byte(`{"type":"object","properties":{}}`)},
			{
				Type: "namespace",
				Name: "mcp__chrome_devtools",
				Tools: []ResponseTool{
					{Type: "function", Name: "take_snapshot", Parameters: []byte(`{"type":"object","properties":{}}`)},
				},
			},
		},
	})
	if len(out.Tools) != 2 {
		t.Fatalf("expected two tools, got %+v", out.Tools)
	}
	if got := out.Tools[0].Function.Name; got != "take_snapshot" {
		t.Fatalf("plain tool name = %q, want take_snapshot", got)
	}
	if got := out.Tools[1].Function.Name; got != "mcp__chrome_devtools__take_snapshot" {
		t.Fatalf("namespaced alias = %q, want prefixed alias", got)
	}
	if got := out.ResponseToolAliases[responseToolKey("mcp__chrome_devtools", "take_snapshot")]; got != "mcp__chrome_devtools__take_snapshot" {
		t.Fatalf("bad namespace alias map: %+v", out.ResponseToolAliases)
	}
}

func TestResponsesToChatWrapsUnknownRawStringToolArguments(t *testing.T) {
	out := responsesToChat(ResponsesRequest{
		Model: "qwen3.7-plus",
		Input: []byte(`[
			{"type":"function_call","call_id":"call_1","name":"unknown_tool","arguments":"plain text args"},
			{"type":"function_call_output","call_id":"call_1","output":"ok"}
		]`),
	})
	if len(out.Messages) != 2 {
		t.Fatalf("expected assistant/tool pair, got %+v", out.Messages)
	}
	if got := out.Messages[0].ToolCalls[0].Function.Arguments; got != `{"input":"plain text args"}` {
		t.Fatalf("unknown tool arguments = %q, want generic input object", got)
	}
}

func TestResponsesToChatCompactsLargeExecCommandArguments(t *testing.T) {
	large := strings.Repeat("a", maxToolArgumentStringChars+32)
	rawArgs, err := json.Marshal(map[string]string{"cmd": large})
	if err != nil {
		t.Fatal(err)
	}
	out := responsesToChat(ResponsesRequest{
		Model: "qwen3.7-plus",
		Input: []byte(fmt.Sprintf(`[
			{"type":"function_call","call_id":"call_1","name":"exec_command","arguments":%q},
			{"type":"function_call_output","call_id":"call_1","output":"ok"}
		]`, string(rawArgs))),
	})
	if len(out.Messages) != 2 {
		t.Fatalf("expected assistant/tool pair, got %+v", out.Messages)
	}
	got := out.Messages[0].ToolCalls[0].Function.Arguments
	if !strings.Contains(got, "ocgo omitted previous large tool cmd") {
		t.Fatalf("large exec_command arguments were not compacted: %q", got)
	}
	if strings.Contains(got, large) {
		t.Fatalf("large exec_command arguments should not be preserved verbatim")
	}
}

func TestAnthropicContentPreservesImages(t *testing.T) {
	messages := contentToOpenAI(AMessage{Role: "user", Content: []byte(`[{"type":"text","text":"what is this?"},{"type":"image","source":{"type":"base64","media_type":"image/jpeg","data":"abc"}}]`)})
	if len(messages) != 1 {
		t.Fatalf("got %d messages", len(messages))
	}
	parts, ok := messages[0].Content.([]OAIContentPart)
	if !ok {
		t.Fatalf("content should be multimodal parts: %+v", messages[0].Content)
	}
	if len(parts) != 2 || parts[0].Text != "what is this?" {
		t.Fatalf("bad text part: %+v", parts)
	}
	if parts[1].ImageURL == nil || parts[1].ImageURL.URL != "data:image/jpeg;base64,abc" {
		t.Fatalf("bad image part: %+v", parts[1])
	}
}

func TestAnthropicImageKeepsKimiModel(t *testing.T) {
	out := convertRequest(AnthropicRequest{Model: "kimi-k2.6", Messages: []AMessage{{Role: "user", Content: []byte(`[{"type":"text","text":"what is this?"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"abc"}}]`)}}})
	if out.Model != "kimi-k2.6" {
		t.Fatalf("image request should keep Kimi model, got %q", out.Model)
	}
	if err := validateImageSupport(out); err != nil {
		t.Fatalf("Kimi image request should validate: %v", err)
	}
}

func TestAnthropicImageRejectsUnsupportedModel(t *testing.T) {
	out := convertRequest(AnthropicRequest{Model: "deepseek-v4-pro", Messages: []AMessage{{Role: "user", Content: []byte(`[{"type":"text","text":"what is this?"},{"type":"image","source":{"type":"base64","media_type":"image/png","data":"abc"}}]`)}}})
	if err := validateImageSupport(out); err == nil || !strings.Contains(err.Error(), "deepseek-v4-pro") {
		t.Fatalf("DeepSeek image request should be rejected, got %v", err)
	}
}

func contentString(v any) string {
	s, _ := v.(string)
	return s
}

func TestParseWindowsNetstatPID(t *testing.T) {
	output := strings.Join([]string{
		"Proto  Local Address          Foreign Address        State           PID",
		"TCP    127.0.0.1:3456       0.0.0.0:0              LISTENING       4321",
		"TCP    [::1]:9999           [::]:0                 LISTENING       8765",
		"TCP    127.0.0.1:34560      0.0.0.0:0              LISTENING       1111",
	}, "\n")
	pid, err := parseWindowsNetstatPID(output, 3456)
	if err != nil {
		t.Fatal(err)
	}
	if pid != 4321 {
		t.Fatalf("pid = %d, want 4321", pid)
	}
}

func TestParseWindowsNetstatPIDMatchesIPv6(t *testing.T) {
	output := "TCP    [::]:3456             [::]:0                 LISTENING       2468\n"
	pid, err := parseWindowsNetstatPID(output, 3456)
	if err != nil {
		t.Fatal(err)
	}
	if pid != 2468 {
		t.Fatalf("pid = %d, want 2468", pid)
	}
}

func TestWriteAnthropicResponseIncludesUsage(t *testing.T) {
	body := strings.NewReader(`{"choices":[{"message":{"content":"done"}}],"usage":{"prompt_tokens":11,"completion_tokens":5,"total_tokens":16,"prompt_tokens_details":{"cached_tokens":4}}}`)
	w := httptest.NewRecorder()
	writeAnthropicResponse(w, body, "kimi-k2.6")
	var out map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	usage, ok := out["usage"].(map[string]any)
	if !ok {
		t.Fatalf("missing usage: %+v", out)
	}
	if usage["input_tokens"] != float64(11) || usage["output_tokens"] != float64(5) || usage["cache_read_input_tokens"] != float64(4) {
		t.Fatalf("bad anthropic usage: %+v", usage)
	}
}

func TestWriteResponsesResponseIncludesUsage(t *testing.T) {
	body := strings.NewReader(`{"choices":[{"message":{"content":"done"}}],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10,"input_tokens_details":{"cached_tokens":2}}}`)
	w := httptest.NewRecorder()
	writeResponsesResponse(w, body, "kimi-k2.6", nil)
	var out map[string]any
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	usage, ok := out["usage"].(map[string]any)
	if !ok {
		t.Fatalf("missing usage: %+v", out)
	}
	if usage["input_tokens"] != float64(7) || usage["output_tokens"] != float64(3) || usage["total_tokens"] != float64(10) {
		t.Fatalf("bad responses usage: %+v", usage)
	}
	details, ok := usage["input_tokens_details"].(map[string]any)
	if !ok || details["cached_tokens"] != float64(2) {
		t.Fatalf("bad cached details: %+v", usage["input_tokens_details"])
	}
}

func TestWriteResponsesResponseDropsMalformedToolCalls(t *testing.T) {
	body := strings.NewReader(`{"choices":[{"message":{"content":"","tool_calls":[{"id":"call_bad","type":"function","function":{"name":"exec_command","arguments":"{\"cmd\":\"cat > file"}}]}}]}`)
	w := httptest.NewRecorder()
	writeResponsesResponse(w, body, "qwen3.7-plus", nil)
	var out struct {
		Output []struct {
			Type    string `json:"type"`
			Name    string `json:"name"`
			Content []struct {
				Text string `json:"text"`
			} `json:"content"`
		} `json:"output"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Output) != 1 || out.Output[0].Type != "message" {
		t.Fatalf("expected warning message only, got %+v", out.Output)
	}
	if !strings.Contains(out.Output[0].Content[0].Text, "ocgo dropped a malformed upstream tool call") {
		t.Fatalf("missing malformed tool warning in %+v", out.Output)
	}
}

func TestWriteResponsesResponseIncludesNamespaceForMappedToolCalls(t *testing.T) {
	body := strings.NewReader(`{"choices":[{"message":{"tool_calls":[{"id":"call_1","type":"function","function":{"name":"take_snapshot","arguments":"{}"}}]}}]}`)
	w := httptest.NewRecorder()
	writeResponsesResponse(w, body, "qwen3.7-plus", map[string]responseToolRoute{
		"take_snapshot": {Name: "take_snapshot", Namespace: "mcp__chrome_devtools"},
	})
	var out struct {
		Output []struct {
			Type      string `json:"type"`
			Name      string `json:"name"`
			Namespace string `json:"namespace"`
		} `json:"output"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &out); err != nil {
		t.Fatal(err)
	}
	if len(out.Output) != 1 || out.Output[0].Namespace != "mcp__chrome_devtools" || out.Output[0].Name != "take_snapshot" {
		t.Fatalf("missing namespace in output: %+v", out.Output)
	}
}

func TestParseOpenAIStreamChunkReadsUsageOnly(t *testing.T) {
	chunk := parseOpenAIStreamChunk([]byte(`{"choices":[],"usage":{"prompt_tokens":8,"completion_tokens":4,"total_tokens":12}}`))
	if !chunk.Usage.Present || chunk.Usage.InputTokens != 8 || chunk.Usage.OutputTokens != 4 || chunk.Usage.TotalTokens != 12 {
		t.Fatalf("bad stream usage: %+v", chunk.Usage)
	}
	if chunk.Content != "" || len(chunk.ToolCalls) != 0 {
		t.Fatalf("usage-only chunk should not include deltas: %+v", chunk)
	}
}

func TestStreamAnthropicIncludesFinalUsage(t *testing.T) {
	body := strings.NewReader(strings.Join([]string{
		`data: {"choices":[{"delta":{"content":"hi"}}]}`,
		`data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}`,
		`data: [DONE]`,
		``,
	}, "\n\n"))
	w := httptest.NewRecorder()
	streamAnthropic(w, body, "kimi-k2.6")
	out := w.Body.String()
	for _, want := range []string{`"input_tokens":7`, `"output_tokens":3`} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in:\n%s", want, out)
		}
	}
}

func TestStreamResponsesIncludesCompletedUsage(t *testing.T) {
	body := strings.NewReader(strings.Join([]string{
		`data: {"choices":[{"delta":{"content":"hi"}}]}`,
		`data: {"choices":[],"usage":{"prompt_tokens":7,"completion_tokens":3,"total_tokens":10}}`,
		`data: [DONE]`,
		``,
	}, "\n\n"))
	w := httptest.NewRecorder()
	streamResponses(w, body, "kimi-k2.6", nil)
	out := w.Body.String()
	for _, want := range []string{`event: response.completed`, `"input_tokens":7`, `"output_tokens":3`, `"total_tokens":10`} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in:\n%s", want, out)
		}
	}
}

func TestStreamResponsesHandlesLargeSSEChunks(t *testing.T) {
	large := strings.Repeat("a", 100000)
	body := strings.NewReader(strings.Join([]string{
		`data: {"choices":[{"delta":{"content":"` + large + `"}}]}`,
		`data: [DONE]`,
		``,
	}, "\n\n"))
	w := httptest.NewRecorder()
	streamResponses(w, body, "kimi-k2.6", nil)
	out := w.Body.String()
	for _, want := range []string{`event: response.output_text.done`, `"text":"` + large[:64], large[len(large)-64:] + `"`, `event: response.completed`} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in large SSE output", want)
		}
	}
}

func TestStreamAnthropicForwardsToolCalls(t *testing.T) {
	reasoningContentCache.Lock()
	reasoningContentCache.byCallID = map[string]string{}
	reasoningContentCache.Unlock()
	body := strings.NewReader(strings.Join([]string{
		`data: {"choices":[{"delta":{"reasoning_content":"Need pwd.","tool_calls":[{"index":0,"id":"call_abc","type":"function","function":{"name":"Bash","arguments":"{\"command\":"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"pwd\"}"}}]}}]}`,
		`data: [DONE]`,
		``,
	}, "\n\n"))
	w := httptest.NewRecorder()
	streamAnthropic(w, body, "deepseek-v4-flash")
	out := w.Body.String()
	for _, want := range []string{
		`"type":"tool_use"`,
		`"name":"Bash"`,
		`"type":"input_json_delta"`,
		`"partial_json":"{\"command\":"`,
		`"stop_reason":"tool_use"`,
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in:\n%s", want, out)
		}
	}
	messages := responsesInputToMessages([]byte(`[{"type":"function_call","call_id":"call_abc","name":"Bash","arguments":"{\"command\":\"pwd\"}"},{"type":"function_call_output","call_id":"call_abc","output":"/tmp"}]`))
	if messages[0].ReasoningContent != "Need pwd." {
		t.Fatalf("missing cached reasoning content: %+v", messages[0])
	}
}

func TestStreamResponsesForwardsToolCalls(t *testing.T) {
	reasoningContentCache.Lock()
	reasoningContentCache.byCallID = map[string]string{}
	reasoningContentCache.Unlock()
	body := strings.NewReader(strings.Join([]string{
		`data: {"choices":[{"delta":{"reasoning_content":"I should call the tool.","tool_calls":[{"index":0,"id":"call_abc","type":"function","function":{"name":"shell","arguments":"{\"cmd\":"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"pwd\"}"}}]}}]}`,
		`data: [DONE]`,
		``,
	}, "\n\n"))
	w := httptest.NewRecorder()
	streamResponses(w, body, "deepseek-v4-flash", nil)
	out := w.Body.String()
	for _, want := range []string{
		"event: response.output_item.added",
		`"type":"function_call"`,
		"event: response.function_call_arguments.delta",
		"event: response.function_call_arguments.done",
		`"arguments":"{\"cmd\":\"pwd\"}"`,
		"event: response.completed",
	} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in:\n%s", want, out)
		}
	}
	if strings.Contains(out, "response.output_text.delta") {
		t.Fatalf("tool-only stream should not emit text deltas:\n%s", out)
	}
	messages := responsesInputToMessages([]byte(`[{"type":"function_call","call_id":"call_abc","name":"shell","arguments":"{\"cmd\":\"pwd\"}"},{"type":"function_call_output","call_id":"call_abc","output":"/tmp"}]`))
	if messages[0].ReasoningContent != "I should call the tool." {
		t.Fatalf("missing cached reasoning content: %+v", messages[0])
	}
}

func TestStreamResponsesIncludesNamespaceForMappedToolCalls(t *testing.T) {
	body := strings.NewReader(strings.Join([]string{
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_abc","type":"function","function":{"name":"take_snapshot","arguments":"{"}}]}}]}`,
		`data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"}"}}]}}]}`,
		`data: [DONE]`,
		``,
	}, "\n\n"))
	w := httptest.NewRecorder()
	streamResponses(w, body, "qwen3.7-plus", map[string]responseToolRoute{
		"take_snapshot": {Name: "take_snapshot", Namespace: "mcp__chrome_devtools"},
	})
	out := w.Body.String()
	if !strings.Contains(out, `"namespace":"mcp__chrome_devtools"`) {
		t.Fatalf("missing namespace in streamed response:\n%s", out)
	}
}

func TestStreamResponsesDropsMalformedToolCallsAndEmitsWarning(t *testing.T) {
	reasoningContentCache.Lock()
	reasoningContentCache.byCallID = map[string]string{}
	reasoningContentCache.Unlock()
	body := strings.NewReader(strings.Join([]string{
		`data: {"choices":[{"delta":{"reasoning_content":"Need a big edit.","tool_calls":[{"index":0,"id":"call_bad","type":"function","function":{"name":"exec_command","arguments":"{\"cmd\":\"cat > file"}}]}}]}`,
		`data: [DONE]`,
		``,
	}, "\n\n"))
	w := httptest.NewRecorder()
	streamResponses(w, body, "qwen3.7-plus", nil)
	out := w.Body.String()
	if strings.Contains(out, `"type":"function_call"`) {
		t.Fatalf("malformed tool call should not be forwarded:\n%s", out)
	}
	if !strings.Contains(out, "ocgo dropped a malformed upstream tool call") {
		t.Fatalf("missing malformed tool warning in:\n%s", out)
	}
	if !strings.Contains(out, "event: response.completed") {
		t.Fatalf("stream should still complete:\n%s", out)
	}
}

func TestStreamResponsesEmitsFailureOnScannerError(t *testing.T) {
	large := strings.Repeat("a", maxSSEScanTokenSize+256)
	body := strings.NewReader("data: " + large + "\n\n")
	w := httptest.NewRecorder()
	streamResponses(w, body, "qwen3.7-plus", nil)
	out := w.Body.String()
	if !strings.Contains(out, "event: response.failed") {
		t.Fatalf("missing response.failed event:\n%s", out)
	}
	if strings.Contains(out, "event: response.completed") {
		t.Fatalf("stream must not complete after scanner error:\n%s", out)
	}
	if !strings.Contains(out, "stream chunk exceeded") {
		t.Fatalf("missing scanner error detail:\n%s", out)
	}
}

func TestStreamResponsesFromAnthropicEmitsFailureOnScannerError(t *testing.T) {
	large := strings.Repeat("a", maxSSEScanTokenSize+256)
	body := strings.NewReader("data: " + large + "\n\n")
	w := httptest.NewRecorder()
	streamResponsesFromAnthropic(w, body, "qwen3.7-max", nil)
	out := w.Body.String()
	if !strings.Contains(out, "event: response.failed") {
		t.Fatalf("missing response.failed event:\n%s", out)
	}
	if strings.Contains(out, "event: response.completed") {
		t.Fatalf("stream must not complete after scanner error:\n%s", out)
	}
	if !strings.Contains(out, "stream chunk exceeded") {
		t.Fatalf("missing scanner error detail:\n%s", out)
	}
}

func TestStreamResponsesWithRecoveryRetriesBeforeVisibleOutput(t *testing.T) {
	attempts := 0
	w := httptest.NewRecorder()
	streamResponsesWithRecovery(w, "qwen3.7-plus", nil, json.RawMessage(`{"model":"qwen3.7-plus","stream":true}`), func() (*http.Response, error) {
		attempts++
		if attempts == 1 {
			large := strings.Repeat("a", maxSSEScanTokenSize+256)
			return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader("data: " + large + "\n\n")), Header: make(http.Header)}, nil
		}
		body := strings.NewReader(strings.Join([]string{
			`data: {"choices":[{"delta":{"content":"recovered"}}]}`,
			`data: {"choices":[],"usage":{"prompt_tokens":4,"completion_tokens":2,"total_tokens":6}}`,
			`data: [DONE]`,
			``,
		}, "\n\n"))
		return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(body), Header: make(http.Header)}, nil
	})
	out := w.Body.String()
	if attempts != 2 {
		t.Fatalf("attempts = %d, want 2", attempts)
	}
	if strings.Contains(out, "event: response.failed") {
		t.Fatalf("recovered stream must not fail:\n%s", out)
	}
	for _, want := range []string{"event: response.completed", `recovered`} {
		if !strings.Contains(out, want) {
			t.Fatalf("missing %q in:\n%s", want, out)
		}
	}
}

func TestStreamResponsesWithRecoveryPersistsCheckpointAfterFinalFailure(t *testing.T) {
	withTempHome(t)
	w := httptest.NewRecorder()
	streamResponsesWithRecovery(w, "qwen3.7-plus", nil, json.RawMessage(`{"model":"qwen3.7-plus","stream":true}`), func() (*http.Response, error) {
		large := strings.Repeat("a", maxSSEScanTokenSize+256)
		return &http.Response{StatusCode: http.StatusOK, Body: io.NopCloser(strings.NewReader("data: " + large + "\n\n")), Header: make(http.Header)}, nil
	})
	out := w.Body.String()
	if !strings.Contains(out, "event: response.failed") {
		t.Fatalf("missing response.failed event:\n%s", out)
	}
	if !strings.Contains(out, "recovery_id=resp-") {
		t.Fatalf("missing recovery id in failure:\n%s", out)
	}
	entries, err := os.ReadDir(recoveryDir())
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 {
		t.Fatalf("recovery entries = %d, want 1", len(entries))
	}
}

func TestStreamResponsesWithRecoveryRetriesFetchErrorBeforeFailure(t *testing.T) {
	withTempHome(t)
	attempts := 0
	w := httptest.NewRecorder()
	streamResponsesWithRecovery(w, "qwen3.7-plus", nil, json.RawMessage(`{"model":"qwen3.7-plus","stream":true}`), func() (*http.Response, error) {
		attempts++
		return nil, io.EOF
	})
	out := w.Body.String()
	if attempts != 2 {
		t.Fatalf("attempts = %d, want 2", attempts)
	}
	if !strings.Contains(out, "event: response.failed") {
		t.Fatalf("missing response.failed event:\n%s", out)
	}
	if !strings.Contains(out, "recovery_id=resp-") {
		t.Fatalf("missing recovery id in failure:\n%s", out)
	}
}

func TestSanitizeOAIToolMessagesInsertsMissingBeforeNextMessage(t *testing.T) {
	in := []OAIMessage{
		{Role: "user", Content: "run pwd"},
		{Role: "assistant", ToolCalls: []OAIToolCall{{ID: "call_missing", Type: "function", Function: OAICallFunction{Name: "Bash"}}}},
		{Role: "assistant", Content: "done"},
	}
	out := sanitizeOAIToolMessages(in)
	if len(out) != 4 {
		t.Fatalf("expected placeholder insertion, got %+v", out)
	}
	if out[2].Role != "tool" || out[2].ToolCallID != "call_missing" || out[2].Content != unavailableToolResultContent {
		t.Fatalf("bad placeholder at index 2: %+v", out[2])
	}
}

func TestSanitizeOAIToolMessagesDropsLateToolMessage(t *testing.T) {
	in := []OAIMessage{
		{Role: "assistant", ToolCalls: []OAIToolCall{{ID: "call_1", Type: "function", Function: OAICallFunction{Name: "Bash"}}}},
		{Role: "assistant", Content: "done"},
		{Role: "tool", ToolCallID: "call_1", Content: "late result"},
	}
	out := sanitizeOAIToolMessages(in)
	if len(out) != 3 {
		t.Fatalf("expected placeholder plus assistant only, got %+v", out)
	}
	if out[1].Role != "tool" || out[1].ToolCallID != "call_1" || out[1].Content != unavailableToolResultContent {
		t.Fatalf("expected placeholder before next assistant, got %+v", out[1])
	}
	if out[2].Role != "assistant" || out[2].Content != "done" {
		t.Fatalf("assistant message not preserved after placeholder: %+v", out[2])
	}
}

func TestSanitizeOAIToolMessagesPreservesValidConsecutiveResults(t *testing.T) {
	in := []OAIMessage{
		{Role: "assistant", ToolCalls: []OAIToolCall{
			{ID: "call_a", Type: "function", Function: OAICallFunction{Name: "Bash"}},
			{ID: "call_b", Type: "function", Function: OAICallFunction{Name: "Read"}},
		}},
		{Role: "tool", ToolCallID: "call_b", Content: "b"},
		{Role: "tool", ToolCallID: "call_a", Content: "a"},
		{Role: "user", Content: "thanks"},
	}
	out := sanitizeOAIToolMessages(in)
	if len(out) != len(in) {
		t.Fatalf("valid sequence should remain same length, got %+v", out)
	}
	if out[1].Content != "b" || out[2].Content != "a" {
		t.Fatalf("existing tool result order should be preserved: %+v", out)
	}
}

func TestSanitizeRawChatToolMessagesPreservesUnknownFields(t *testing.T) {
	body := []byte(`{"model":"deepseek-v4-pro","messages":[{"role":"assistant","content":"","name":"assistant-name","tool_calls":[{"id":"call_1","type":"function","function":{"name":"Bash","arguments":"{}"}}],"audio":{"id":"aud"}},{"role":"assistant","content":"done","refusal":"no"}]}`)
	out := sanitizeRawChatToolMessages(body)
	var req map[string]json.RawMessage
	if err := json.Unmarshal(out, &req); err != nil {
		t.Fatal(err)
	}
	var messages []map[string]json.RawMessage
	if err := json.Unmarshal(req["messages"], &messages); err != nil {
		t.Fatal(err)
	}
	if len(messages) != 3 {
		t.Fatalf("expected inserted placeholder, got %d messages: %s", len(messages), out)
	}
	if _, ok := messages[0]["name"]; !ok {
		t.Fatalf("unknown assistant field name was dropped: %s", messages[0])
	}
	if _, ok := messages[0]["audio"]; !ok {
		t.Fatalf("unknown assistant field audio was dropped: %s", messages[0])
	}
	if _, ok := messages[2]["refusal"]; !ok {
		t.Fatalf("unknown later assistant field refusal was dropped: %s", messages[2])
	}
	var placeholder struct {
		Role       string `json:"role"`
		ToolCallID string `json:"tool_call_id"`
		Content    string `json:"content"`
	}
	if err := json.Unmarshal(marshalJSON(messages[1]), &placeholder); err != nil {
		t.Fatal(err)
	}
	if placeholder.Role != "tool" || placeholder.ToolCallID != "call_1" || placeholder.Content != unavailableToolResultContent {
		t.Fatalf("bad placeholder: %+v", placeholder)
	}
}

func TestSanitizeRawChatToolMessagesDropsLateToolMessage(t *testing.T) {
	body := []byte(`{"messages":[{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"Bash","arguments":"{}"}}]},{"role":"assistant","content":"done"},{"role":"tool","tool_call_id":"call_1","content":"late"}]}`)
	out := sanitizeRawChatToolMessages(body)
	var req map[string]json.RawMessage
	if err := json.Unmarshal(out, &req); err != nil {
		t.Fatal(err)
	}
	var roles []struct {
		Role       string `json:"role"`
		ToolCallID string `json:"tool_call_id"`
		Content    string `json:"content"`
	}
	if err := json.Unmarshal(req["messages"], &roles); err != nil {
		t.Fatal(err)
	}
	if len(roles) != 3 {
		t.Fatalf("late tool should be dropped and placeholder inserted, got %+v", roles)
	}
	if roles[1].Role != "tool" || roles[1].ToolCallID != "call_1" || roles[1].Content != unavailableToolResultContent {
		t.Fatalf("expected placeholder at index 1, got %+v", roles[1])
	}
	if roles[2].Role != "assistant" || roles[2].Content != "done" {
		t.Fatalf("expected assistant after placeholder, got %+v", roles[2])
	}
}

func TestPrepareChatBodyNormalizesAssistantToolCallArguments(t *testing.T) {
	body, err := prepareChatBody([]byte(`{"model":"qwen3.7-plus","messages":[{"role":"assistant","tool_calls":[{"id":"call_1","type":"function","function":{"name":"exec_command","arguments":" { \"cmd\" : \"rtk read README.md\" } "}},{"id":"call_2","type":"function","function":{"name":"exec_command","arguments":""}}]},{"role":"tool","tool_call_id":"call_1","content":"ok"},{"role":"tool","tool_call_id":"call_2","content":"ok"}]}`))
	if err != nil {
		t.Fatal(err)
	}
	var req struct {
		Messages []struct {
			Role      string        `json:"role"`
			ToolCalls []OAIToolCall `json:"tool_calls"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	if len(req.Messages) == 0 || len(req.Messages[0].ToolCalls) != 2 {
		t.Fatalf("missing assistant tool calls in %s", string(body))
	}
	if got := req.Messages[0].ToolCalls[0].Function.Arguments; got != `{"cmd":"rtk read README.md"}` {
		t.Fatalf("first tool call arguments = %q, want compact JSON", got)
	}
	if got := req.Messages[0].ToolCalls[1].Function.Arguments; got != `{}` {
		t.Fatalf("empty tool call arguments = %q, want {}", got)
	}
}

func TestPrepareChatBodyWrapsRawStringToolArgumentsUsingSchema(t *testing.T) {
	body, err := prepareChatBody([]byte(`{
		"model":"qwen3.7-plus",
		"tools":[
			{"type":"function","function":{"name":"exec_command","parameters":{"type":"object","properties":{"cmd":{"type":"string"}}}}},
			{"type":"function","function":{"name":"Bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}
		],
		"messages":[
			{"role":"assistant","tool_calls":[
				{"id":"call_1","type":"function","function":{"name":"exec_command","arguments":"rtk read README.md"}},
				{"id":"call_2","type":"function","function":{"name":"Bash","arguments":"pwd"}}
			]},
			{"role":"tool","tool_call_id":"call_1","content":"ok"},
			{"role":"tool","tool_call_id":"call_2","content":"ok"}
		]
	}`))
	if err != nil {
		t.Fatal(err)
	}
	var req struct {
		Messages []struct {
			Role      string        `json:"role"`
			ToolCalls []OAIToolCall `json:"tool_calls"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	if len(req.Messages) == 0 || len(req.Messages[0].ToolCalls) != 2 {
		t.Fatalf("missing assistant tool calls in %s", string(body))
	}
	if got := req.Messages[0].ToolCalls[0].Function.Arguments; got != `{"cmd":"rtk read README.md"}` {
		t.Fatalf("exec_command arguments = %q, want cmd object", got)
	}
	if got := req.Messages[0].ToolCalls[1].Function.Arguments; got != `{"command":"pwd"}` {
		t.Fatalf("Bash arguments = %q, want command object", got)
	}
}

func TestPrepareChatBodyWrapsUnknownRawStringToolArguments(t *testing.T) {
	body, err := prepareChatBody([]byte(`{
		"model":"qwen3.7-plus",
		"messages":[
			{"role":"assistant","tool_calls":[
				{"id":"call_1","type":"function","function":{"name":"unknown_tool","arguments":"plain text args"}}
			]},
			{"role":"tool","tool_call_id":"call_1","content":"ok"}
		]
	}`))
	if err != nil {
		t.Fatal(err)
	}
	var req struct {
		Messages []struct {
			Role      string        `json:"role"`
			ToolCalls []OAIToolCall `json:"tool_calls"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	if len(req.Messages) == 0 || len(req.Messages[0].ToolCalls) != 1 {
		t.Fatalf("missing assistant tool calls in %s", string(body))
	}
	if got := req.Messages[0].ToolCalls[0].Function.Arguments; got != `{"input":"plain text args"}` {
		t.Fatalf("unknown tool arguments = %q, want generic input object", got)
	}
}

func TestPrepareChatBodyCompactsLargeExecCommandArguments(t *testing.T) {
	large := strings.Repeat("a", maxToolArgumentStringChars+32)
	rawArgs, err := json.Marshal(map[string]string{"cmd": large})
	if err != nil {
		t.Fatal(err)
	}
	body, err := prepareChatBody([]byte(fmt.Sprintf(`{
		"model":"qwen3.7-plus",
		"messages":[
			{"role":"assistant","tool_calls":[
				{"id":"call_1","type":"function","function":{"name":"exec_command","arguments":%q}}
			]},
			{"role":"tool","tool_call_id":"call_1","content":"ok"}
		]
	}`, string(rawArgs))))
	if err != nil {
		t.Fatal(err)
	}
	var req struct {
		Messages []struct {
			Role      string        `json:"role"`
			ToolCalls []OAIToolCall `json:"tool_calls"`
		} `json:"messages"`
	}
	if err := json.Unmarshal(body, &req); err != nil {
		t.Fatal(err)
	}
	if len(req.Messages) == 0 || len(req.Messages[0].ToolCalls) != 1 {
		t.Fatalf("missing assistant tool calls in %s", string(body))
	}
	got := req.Messages[0].ToolCalls[0].Function.Arguments
	if !strings.Contains(got, "ocgo omitted previous large tool cmd") {
		t.Fatalf("large exec_command arguments were not compacted: %q", got)
	}
	if strings.Contains(got, large) {
		t.Fatalf("large exec_command arguments should not be preserved verbatim")
	}
}
