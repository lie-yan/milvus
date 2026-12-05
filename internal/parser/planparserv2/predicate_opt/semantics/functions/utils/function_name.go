package utils

// Identifies a function by its exact namespace and name, independently of display text.
// Both fields must be nonempty; normalization belongs to the caller.
type FunctionName struct {
	// Exact semantic namespace.
	Namespace string
	// Exact name within the namespace.
	Name string
}
