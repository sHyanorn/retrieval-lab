package main

import (
	"runtime/debug"
	"strings"
	"testing"
)

func info(rev, modified string) *debug.BuildInfo {
	b := &debug.BuildInfo{GoVersion: "go1.27.3"}
	if rev != "" {
		b.Settings = append(b.Settings, debug.BuildSetting{Key: "vcs.revision", Value: rev})
	}
	if modified != "" {
		b.Settings = append(b.Settings, debug.BuildSetting{Key: "vcs.modified", Value: modified})
	}
	return b
}

func TestCommitOf(t *testing.T) {
	builds, commit, err := commitOf(map[string]*debug.BuildInfo{"a": info("abc", "false"), "b": info("abc", "false")})
	if err != nil || commit != "abc" || builds["a"].Revision != "abc" || builds["b"].Go != "go1.27.3" {
		t.Fatalf("same commit: %v %q %v", builds, commit, err)
	}
	for name, tc := range map[string]struct {
		infos map[string]*debug.BuildInfo
		want  string
	}{
		"no revision": {map[string]*debug.BuildInfo{"a": info("", "")}, "no commit"},
		"modified":    {map[string]*debug.BuildInfo{"a": info("abc", "true")}, "uncommitted"},
		"no modified": {map[string]*debug.BuildInfo{"a": info("abc", "")}, "uncommitted"},
		"two commits": {map[string]*debug.BuildInfo{"a": info("abc", "false"), "b": info("def", "false")}, "another binary"},
	} {
		if _, _, err := commitOf(tc.infos); err == nil || !strings.Contains(err.Error(), tc.want) {
			t.Errorf("%s: %v, want %q", name, err, tc.want)
		}
	}
}

func TestValidateImage(t *testing.T) {
	plan := Plan{Out: "o", Probe: "p", ServeBin: "s", LoadBin: "l", Server: 1, LoadN: 1}
	if err := validate(plan); err == nil {
		t.Error("a plan without an image passed")
	}
	plan.Image = "runpod/base@sha256:00"
	if err := validate(plan); err != nil {
		t.Error(err)
	}
}
