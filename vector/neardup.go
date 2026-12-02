package vectors

import (
	"cmp"
	"slices"
)

// NearDuplicateGroups groups input vectors into clusters of mutual near-duplicates
// by cosine similarity. Two vectors are linked when their cosine >= threshold;
// groups are the connected components of that graph (singletons omitted).
// Returns indices into vecs. Each equal-dimension pair is compared with Cosine32.
//
// Guards: nil/empty input or fewer than 2 usable vectors returns an empty
// result; nil or zero-length member vectors are skipped (never linked).
func NearDuplicateGroups(vecs [][]float32, cosineThreshold float32) [][]int {
	pairs := NearDuplicatePairs(vecs, cosineThreshold)
	if len(pairs) == 0 {
		return [][]int{}
	}

	uf := newUnionFind(len(vecs))
	for _, p := range pairs {
		uf.union(p[0], p[1])
	}

	// Collect members per connected-component root, preserving ascending index
	// order within each group for deterministic output.
	members := make(map[int][]int)
	for _, p := range pairs {
		for _, idx := range []int{p[0], p[1]} {
			root := uf.find(idx)
			members[root] = append(members[root], idx)
		}
	}

	groups := make([][]int, 0, len(members))
	for _, raw := range members {
		seen := make(map[int]struct{}, len(raw))
		uniq := make([]int, 0, len(raw))
		for _, idx := range raw {
			if _, ok := seen[idx]; ok {
				continue
			}
			seen[idx] = struct{}{}
			uniq = append(uniq, idx)
		}
		if len(uniq) < 2 {
			continue
		}
		slices.Sort(uniq)
		groups = append(groups, uniq)
	}

	// Deterministic group order: by first (smallest) member index.
	slices.SortFunc(groups, func(a, b []int) int {
		return cmp.Compare(a[0], b[0])
	})
	return groups
}

// NearDuplicatePairs returns the linked index pairs (i<j, cosine>=threshold)
// rather than connected-component groups. Pairs are returned in ascending
// (i, j) order. Same guards as NearDuplicateGroups.
func NearDuplicatePairs(vecs [][]float32, cosineThreshold float32) [][2]int {
	out := [][2]int{}
	for i := 0; i < len(vecs); i++ {
		if len(vecs[i]) == 0 {
			continue
		}
		for j := i + 1; j < len(vecs); j++ {
			if len(vecs[i]) != len(vecs[j]) {
				continue
			}
			if Cosine32(vecs[i], vecs[j]) >= cosineThreshold {
				out = append(out, [2]int{i, j})
			}
		}
	}
	return out
}

// --- small internal union-find over vector indices ---

type unionFind struct {
	parent []int
	rank   []int
}

func newUnionFind(n int) *unionFind {
	uf := &unionFind{parent: make([]int, n), rank: make([]int, n)}
	for i := range uf.parent {
		uf.parent[i] = i
	}
	return uf
}

func (uf *unionFind) find(x int) int {
	for uf.parent[x] != x {
		uf.parent[x] = uf.parent[uf.parent[x]] // path halving
		x = uf.parent[x]
	}
	return x
}

func (uf *unionFind) union(a, b int) {
	ra, rb := uf.find(a), uf.find(b)
	if ra == rb {
		return
	}
	if uf.rank[ra] < uf.rank[rb] {
		ra, rb = rb, ra
	}
	uf.parent[rb] = ra
	if uf.rank[ra] == uf.rank[rb] {
		uf.rank[ra]++
	}
}
