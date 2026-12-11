package expression_fingerprint

import (
	"sync"
	"testing"

	"github.com/stretchr/testify/require"
)

func encoded(t *testing.T, domain uint64, fields ...string) Fingerprint {
	t.Helper()
	e := newFingerprintBuilder(domain)
	for _, field := range fields {
		e.string(field)
	}
	fp := e.result()
	return fp
}

func TestFraming(t *testing.T) {
	// These payload concatenations would be ambiguous without framing.
	inputs := [][]string{{"ab", "c"}, {"a", "bc"}, {"abc"}, {"", "abc"}, {"abc", ""}, {}, {""}, {"\x00"}}
	seen := map[Fingerprint]bool{}
	for _, fields := range inputs {
		fp := encoded(t, 1, fields...)
		require.False(t, seen[fp])
		seen[fp] = true
		require.Equal(t, fp, encoded(t, 1, fields...))
		require.NotEqual(t, fp, encoded(t, 2, fields...))
	}
	e := newFingerprintBuilder(1)
	e.uint64(0)
	fp := e.result()
	require.NotEqual(t, encoded(t, 1, "\x00\x00\x00\x00\x00\x00\x00\x00"), fp)
}

func TestLocalCollisionInjection(t *testing.T) {
	for _, value := range []string{"a", "b"} {
		e := newFingerprintBuilder(1)
		e.finish = func(uint64) uint64 { return 0 }
		e.string(value)
		fp := e.result() // A zero digest is valid.
		require.Equal(t, Fingerprint{}, fp)
	}
	require.NotEqual(t, encoded(t, 1, "a"), encoded(t, 1, "b"))
}

func TestIndependentConcurrentEncoding(t *testing.T) {
	want := encoded(t, 1, "same", "payload")
	var wg sync.WaitGroup
	for range 32 {
		wg.Go(func() {
			require.Equal(t, want, encoded(t, 1, "same", "payload"))
		})
	}
	wg.Wait()
}
