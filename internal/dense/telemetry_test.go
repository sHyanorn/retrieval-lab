package dense

import (
	"os"
	"path/filepath"
	"testing"
)

// Init sets ORT_DISABLE_TELEMETRY before it loads the library, here one that
// is not there, and leaves a value that the user has set (D089).
func TestInitTurnsTelemetryOff(t *testing.T) {
	const name = "ORT_DISABLE_TELEMETRY"
	for _, c := range []struct {
		set        bool
		user, want string
	}{{false, "", "1"}, {true, "0", "0"}} {
		t.Setenv(name, c.user) // restores the variable after the test
		if !c.set {
			if err := os.Unsetenv(name); err != nil {
				t.Fatal(err)
			}
		}
		if err := Init(filepath.Join(t.TempDir(), "libonnxruntime.so")); err == nil {
			t.Fatal("a missing library loaded")
		}
		if got := os.Getenv(name); got != c.want {
			t.Errorf("set by the user %v to %q: %s is %q after Init, want %q", c.set, c.user, name, got, c.want)
		}
	}
}
