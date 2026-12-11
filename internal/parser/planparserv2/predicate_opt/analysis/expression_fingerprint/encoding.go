// Package expression_fingerprint provides structural fingerprint infrastructure.
package expression_fingerprint

import (
	"encoding/binary"
	"hash/maphash"
	"math"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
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

// Encodes a Boolean discriminator.
func (b *fingerprintBuilder) boolean(value bool) {
	if value {
		b.uint64(1)
	} else {
		b.uint64(0)
	}
}

// Includes the complete type, including nested nullability and ordered field names.
func (b *fingerprintBuilder) typ(typ *semantics.Type) {
	b.uint64(uint64(typ.Kind()))
	b.boolean(typ.Nullable())
	switch typ.Kind() {
	case schemapb.DataType_VarChar:
		bound, present := typ.MaxBytes()
		b.boolean(present)
		b.uint64(bound)
	case schemapb.DataType_Array:
		element, _ := typ.Element()
		b.typ(element)
	case schemapb.DataType_Struct:
		fields := typ.Fields()
		b.uint64(uint64(len(fields)))
		for _, field := range fields {
			b.string(field.Name)
			b.typ(field.Type)
		}
	}
}

// Encodes ordered literal content using the same stored float bits as Value.Equal.
func (b *fingerprintBuilder) value(value *semantics.Value) {
	b.boolean(value.IsNull())
	if value.IsNull() {
		return
	}
	switch value.Type().Kind() {
	case schemapb.DataType_Bool:
		b.boolean(value.Bool())
	case schemapb.DataType_Int8, schemapb.DataType_Int16, schemapb.DataType_Int32, schemapb.DataType_Int64:
		b.uint64(uint64(value.Integer()))
	case schemapb.DataType_Float, schemapb.DataType_Double:
		b.uint64(math.Float64bits(value.Float()))
	case schemapb.DataType_VarChar:
		b.string(value.VarChar())
	case schemapb.DataType_Timestamptz:
		b.uint64(uint64(value.UnixMicros()))
	case schemapb.DataType_Array:
		b.uint64(uint64(value.ElementCount()))
		for i := 0; i < value.ElementCount(); i++ {
			b.value(value.ElementAt(i))
		}
	case schemapb.DataType_Struct:
		fields := value.Fields()
		b.uint64(uint64(len(fields)))
		for _, field := range fields {
			b.value(field)
		}
	}
}
