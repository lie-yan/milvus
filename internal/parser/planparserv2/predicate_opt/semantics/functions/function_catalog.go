package functions

import (
	"slices"

	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/internal/assertions"
	functionutils "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
)

// Owns canonical declarations and immutable lookup routes; construct before use.
type FunctionCatalog struct {
	// Registration-ordered entries with independently owned policies.
	entries []FunctionDeclaration
	// Qualified-name candidate IDs.
	byName map[functionutils.FunctionName][]int
	// Built-in identity candidate IDs.
	byBuiltIn map[functionutils.BuiltInFunctionName][]int
	// Scalar operator candidate IDs.
	byOperator map[functionutils.OperatorType][]int
}

// Copies registrations, canonicalizes equivalent declarations and builds immutable routes.
func NewFunctionCatalog(definitions []FunctionDeclaration) *FunctionCatalog {
	c := &FunctionCatalog{
		byName:     make(map[functionutils.FunctionName][]int),
		byBuiltIn:  make(map[functionutils.BuiltInFunctionName][]int),
		byOperator: make(map[functionutils.OperatorType][]int),
	}
	for _, definition := range definitions {
		duplicate := false
		for _, index := range c.byName[definition.Name] {
			previous := c.entries[index]
			if previous.Signature.EqualsTo(definition.Signature) {
				if assertions.Enabled {
					assertions.True(previous.BuiltInName == definition.BuiltInName && previous.Operator == definition.Operator && slices.Equal(previous.NullPolicies, definition.NullPolicies), "conflicting duplicate function declaration")
				}
				duplicate = true
				break
			}
		}
		if duplicate {
			continue
		}
		definition.NullPolicies = append([]functionutils.NullPolicy(nil), definition.NullPolicies...)
		index := len(c.entries)
		c.entries = append(c.entries, definition)
		c.byName[definition.Name] = append(c.byName[definition.Name], index)
		if name, ok := definition.BuiltInName.Get(); ok {
			c.byBuiltIn[name] = append(c.byBuiltIn[name], index)
		}
		if operator, ok := definition.Operator.Get(); ok {
			c.byOperator[operator] = append(c.byOperator[operator], index)
		}
	}
	return c
}
