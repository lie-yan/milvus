// Package expression_fingerprint provides structural fingerprint infrastructure.
package expression_fingerprint

import (
	"encoding/binary"
	"hash/maphash"
)

// Selects candidate matches within this process; equality requires exact verification.
// Zero is a valid digest. Never persist a fingerprint.
type Fingerprint struct {
	// Process-seeded digest, deliberately inaccessible to consumers.
	digest uint64
}

// Initialized once; mutable hashers remain operation-local.
var processSeed = maphash.MakeSeed()

// Distinguishes scalar encodings independently of their payload bytes.
const (
	uintField byte = iota + 1
	stringField
)

// Streams framed fields without buffering the complete encoding.
type fingerprintBuilder struct {
	// Private mutable hasher using the immutable process seed.
	hash maphash.Hash
	// Local collision-injection seam; nil uses the unmodified digest.
	finish func(uint64) uint64
}

// Initializes hashing for the selected structural domain.
func newFingerprintBuilder(domain uint64) *fingerprintBuilder {
	e := &fingerprintBuilder{}
	e.hash.SetSeed(processSeed)
	e.uint64(domain)
	return e
}

// Encodes a tagged fixed-width unsigned value in little-endian order.
func (e *fingerprintBuilder) uint64(value uint64) {
	var data [9]byte
	data[0] = uintField
	binary.LittleEndian.PutUint64(data[1:], value)
	_, _ = e.hash.Write(data[:])
}

// Encodes a tagged byte length followed by the string without a payload copy.
func (e *fingerprintBuilder) string(value string) {
	var header [9]byte
	header[0] = stringField
	binary.LittleEndian.PutUint64(header[1:], uint64(len(value)))
	_, _ = e.hash.Write(header[:])
	_, _ = e.hash.WriteString(value)
}

// Returns the digest of the encoded fields.
func (e *fingerprintBuilder) result() Fingerprint {
	digest := e.hash.Sum64()
	if e.finish != nil {
		digest = e.finish(digest)
	}
	return Fingerprint{digest: digest}
}
