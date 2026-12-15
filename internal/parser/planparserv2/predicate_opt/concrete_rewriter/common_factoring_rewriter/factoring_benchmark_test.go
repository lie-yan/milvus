package common_factoring_rewriter

import (
	"fmt"
	"strings"
	"testing"

	"github.com/milvus-io/milvus-proto/go-api/v3/schemapb"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/expressions"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/rewriter"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/runtime"
	"github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics"
	fu "github.com/milvus-io/milvus/internal/parser/planparserv2/predicate_opt/semantics/functions/utils"
	"github.com/milvus-io/milvus/pkg/v3/proto/planpb"
)

// Includes traversal, admission, matching and safety checks; excludes fixture construction.
func BenchmarkCommonFactoring(b *testing.B) {
	integer := func(v int64) expressions.Expression {
		return expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, v))
	}
	term := func(id int64, values ...expressions.Expression) expressions.Expression {
		ref := expressions.NewReferenceExpression(&planpb.ColumnInfo{FieldId: id, DataType: schemapb.DataType_Int64}, semantics.Int64Type, "")
		return admissionIN(ref, values...)
	}
	one := integer(1)
	cases := map[string]expressions.Expression{}
	for _, n := range []int{16, 64, 256} {
		branches := make([]expressions.Expression, n)
		for i := range branches {
			branches[i] = logical(expressions.And, term(int64(2*i+1), one), term(int64(2*i+2), one))
		}
		cases[fmt.Sprintf("nonmatching/%d", n)] = logical(expressions.Or, branches...)
	}
	for _, n := range []int{128, 1024} {
		values := make([]expressions.Expression, n)
		for i := range values {
			values[i] = integer(int64(i))
		}
		factor := term(1, values...)
		var branches []expressions.Expression
		for i := 0; i < 16; i++ {
			branches = append(branches, logical(expressions.And, factor, term(int64(i+2), one)))
		}
		cases[fmt.Sprintf("shared_IN/%d", n)] = logical(expressions.Or, branches...)
	}
	for _, n := range []int{1024, 65536} {
		typ := semantics.NewVarCharType(nil, false)
		ref := expressions.NewReferenceExpression(&planpb.ColumnInfo{FieldId: 1, DataType: schemapb.DataType_VarChar}, typ, "")
		factor := admissionIN(ref, expressions.NewLiteralExpression(semantics.NewVarChar(typ, strings.Repeat("x", n))))
		cases[fmt.Sprintf("string/%d", n)] = logical(expressions.Or, logical(expressions.And, factor, term(2, one)), logical(expressions.And, factor, term(3, one)))
	}
	for _, depth := range []int{64, 256} {
		var node expressions.Expression = logical(expressions.Or, logical(expressions.And, term(1, one), term(2, one)), logical(expressions.And, term(1, one), term(3, one)))
		for i := 0; i < depth; i++ {
			node = logical(expressions.Not, node)
		}
		cases[fmt.Sprintf("nested_NOT/%d", depth)] = node
	}
	for _, depth := range []int{4, 8} {
		node := term(1, one)
		for i := 0; i < depth; i++ {
			op := expressions.And
			if i%2 == 0 {
				op = expressions.Or
			}
			node = logical(op, node, node)
		}
		cases[fmt.Sprintf("shared_DAG/%d", depth)] = node
	}
	context := runtime.SharedFunctionContext()
	for name, node := range cases {
		b.Run(name, func(b *testing.B) {
			b.ReportAllocs()
			for b.Loop() {
				_, err := rewriter.NewExpressionTreeRewriter[struct{}](NewCommonFactoringRewriter(context)).Rewrite(node, struct{}{})
				if err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

// Separates repeated admission from workloads that examine each occurrence only once.
func BenchmarkFactorAdmission(b *testing.B) {
	ctx := runtime.SharedFunctionContext()
	for _, size := range []int{1, 32} {
		for _, shape := range []string{"comparison", "IN", "opaque"} {
			nodes := make([]expressions.Expression, size)
			for i := range nodes {
				ref := admissionRef(semantics.Int64Type)
				literal := expressions.NewLiteralExpression(semantics.NewInteger(semantics.Int64Type, int64(i)))
				switch shape {
				case "comparison":
					handle, err := ctx.ComparisonFunction(fu.Equal, ref.Type(), literal.Type())
					if err != nil {
						b.Fatal(err)
					}
					nodes[i], err = expressions.NewCallExpression(ctx, handle, []expressions.Expression{ref, literal})
					if err != nil {
						b.Fatal(err)
					}
				case "IN":
					nodes[i] = admissionIN(ref, literal)
				case "opaque":
					nodes[i] = admissionSampling()
				}
			}
			for _, visits := range []int{1, 4} {
				b.Run(fmt.Sprintf("%s/n=%d/visits=%d", shape, size, visits), func(b *testing.B) {
					b.ReportAllocs()
					for b.Loop() {
						a := newFactorAnalyzer(ctx)
						for range visits {
							for _, node := range nodes {
								if _, err := a.isEligibleFactor(node); err != nil {
									b.Fatal(err)
								}
							}
						}
					}
				})
			}
		}
	}
}
