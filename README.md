# gsoc-cgal-gpu

Pre-application work for **GSoC 2026: Spatial Searching on GPU** (CGAL).

**Applicant:** Aashrith Bandaru (bandaru6@illinois.edu)
**Mentors:** Mael Rouxel-Labbe, Sven Oesau, Pierre Alliez

## What is here

### `morton_lbvh.cu`

CUDA implementation of the first two stages of the Linear BVH (LBVH) build pipeline:

1. **Morton code computation** -- each triangle centroid (normalized to the unit cube) is mapped to a 64-bit Morton code by interleaving its x/y/z coordinates bitwise. This spatial key preserves locality so that nearby triangles get adjacent codes and end up near each other in the sorted BVH array.

2. **Parallel prefix sum (scan)** -- a single-block Blelloch-style exclusive scan over the Morton code array. In the full LBVH pipeline this feeds the radix sort stage (via CUB `DeviceRadixSort`) and the tree topology construction (Karras 2012 delta-based approach).

To build (requires CUDA toolkit >= 11.0):

```bash
nvcc -O2 -o morton_lbvh morton_lbvh.cu
./morton_lbvh
```

## Next steps (to be built during GSoC)

- Radix sort pass (wrapping CUB `DeviceRadixSort::SortPairs`)
- Karras-style parallel internal node construction
- Bottom-up bounding box fitting
- GPU traversal kernels for box-box overlap and triangle-triangle candidate pair generation
- Integration with `PMP::self_intersections()` via a `GPU_tag` named parameter

## References

- Tero Karras, "Maximizing Parallelism in the Construction of BVHs, Octrees, and k-d Trees," HPG 2012
- de Matos Menezes et al., "GPU-based exact and hybrid geometric predicates," CAD 2022
- CGAL AABB_tree documentation and `PMP::self_intersections` headers
