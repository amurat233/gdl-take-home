# Parity, Not Just Body Order: A Hierarchy of Geometric Features for Chirality-Sensitive Molecular Property Prediction

### 1. Introduction (~1 page)

- Motivate the problem: geometric GNNs for molecular property prediction.
- State the gap: GWL framework characterises body order and tensor order, but not parity. The distinction between E(3)- and SE(3)-invariance — which determines chirality sensitivity — is an unaddressed axis.
- State the contribution: a two-dimensional taxonomy (body order × parity), formal proofs that chirality requires parity sensitivity and cannot be achieved by body order alone, and controlled experiments confirming the theory.
- Present the 2×4 table as a visual summary of the contribution.

### 2. Background and Related Work (~1.5 pages)

**2.1 Geometric GNNs and Invariant Message Passing**
- Define geometric graphs, message passing, G-invariance vs G-equivariance.
- IGWL vs GWL distinction (Joshi et al.): invariant layers discard orientation between iterations; equivariant layers preserve it. All our models are IGWL-class.
- IGWL(k) body-order hierarchy: IGWL(2) = distances, IGWL(3) = angles, etc. Proposition 12: strictly increasing expressivity for k ≤ 5.
- Proposition 6: IGWL cannot distinguish 1-hop identical graphs regardless of depth. This is the ceiling our hierarchy lives under.

**2.2 Chirality in Geometric Deep Learning**
- Chirality definition: enantiomers are E(3)-equivalent (related by reflection) but not SE(3)-equivalent (no proper rigid motion maps one to the other). An E(3)-invariant model maps them to the same representation; an SE(3)-invariant model can distinguish them.
- ChIRo (Adams et al.): E(3)-invariant representations provably cannot distinguish enantiomers; introduces chirality benchmarks.
- SchNet as canonical 2-body E(3)-invariant baseline.
- SphereNet (Liu et al., ICLR 2022): claimed invariant to "translation and rotation," but the oriented torsion angle construction (anticlockwise ordering of projected neighbours, Section 3.1) implicitly uses a parity-sensitive operation. R/S accuracy of 98.2% confirms de facto SE(3)-invariance. This supports our thesis: SphereNet's chirality sensitivity comes not from using torsion angles per se (a 4-body feature) but from the *oriented* ordering, which breaks reflection symmetry. Its weaker l/d performance (65.5%) reflects the distinction between chirality *detection* (local) and chirality-dependent *property prediction* (global).
- Pozdnyakov et al.: insufficiency of distance-only representations.
- MolKGNN: signed volume computation reference.

**2.3 Local Reference Frames and Frame Averaging**
- Frame Averaging (Puny et al., ICLR 2022): PCA-based LRFs have 2^d sign ambiguity; rather than resolving to a single frame, average the network output over all valid frames. Provably preserves invariance (Theorem 1) and backbone expressivity (Theorem 4). For E(d): average over all 2^d frames. For SE(d): average over the 2^(d-1) right-handed frames.
- ClofNet (Du et al.): cross-product frames avoid sign ambiguity but depend on neighbour ordering.
- Mian/Tombari: covariance-based LRF provenance from 3D computer vision.
- Our Levels 3a/3b instantiate FA within invariant message passing, using the E(3) vs SE(3) frame restriction to isolate parity.

**2.4 Equivariant Architectures as Theoretical Ceiling**
- SEGNN (Brandstetter et al.): GWL-class. Represents the ceiling invariant architectures cannot reach (Theorem 8, Joshi et al.).
- Our hierarchy approximates this from below within the invariant setting.

### 3. Theory (~2 pages)

**3.1 Parity as an Axis of Expressivity**
- Define parity: behaviour under improper rotations. True scalar (O(3)-invariant) vs pseudoscalar (flips under reflection).
- Central claim: GWL/IGWL(k) characterises body order but not parity. Parity is complementary to body order: neither axis subsumes the other, though parity sensitivity requires a minimum body order of 4.
- Present the 2×4 table formally.

```markdown
**3.1 Parity as an Axis of Expressivity**

Joshi et al. explore two classes of geometric GNNs: $\mathfrak{G}$-equivariant models and $\mathfrak{G}$-invariant models. Under the GWL framework, equivariant models are provably strictly more expressive than invariant ones (Theorem 8). Each class is further stratified by body order, with IGWL$(k)$ strictly more powerful than IGWL$(k-1)$ for $k \leq 5$ (Proposition 12). However, the GWL framework treats the symmetry group $\mathfrak{G}$ as a fixed choice, either $O(3)$ or $SO(3)$, and does not address what happens when the same geometric feature is analysed under different symmetry groups. We propose that this choice constitutes a complementary axis of expressivity: **parity sensitivity**.

The group $SO(3)$ consists of all proper rotations, these are orthogonal matrices $Q$ satisfying $Q^\top Q = I$ and $\det(Q) = 1$. The group $O(3)$ additionally includes improper rotations (reflections and rotoinversions), where $\det(Q) = \pm 1$. Since $SO(3) \subset O(3)$, every $O(3)$-invariant function is also $SO(3)$-invariant, but the converse does not hold.

We define a feature $f$ as parity sensitive if it is $SO(3)$-invariant but not $O(3)$-invariant. Adopting standard terminology from chemistry, these types of features enable the model to distinguish between enantiomers of geometric graphs. Two geometric graphs are enantiomers of each other if they are related by an improper rotation but no proper rotation maps one to the other, i.e. they lie in the same O(3)-orbit but different SO(3)-orbits. In particular, for parity sensitivity we must have:

- SO(3)-invariance: $f(QX) = f(X)$ for all $Q$ with $\det(Q) = 1$
- Not O(3)-invariant: there exists some $Q$ with $\det(Q) = −1$ such that $f(QX) \neq f(X)$

One such example of geometric feature $f$ is a **pseudoscalar**, where for any $Q \in O(3)$:

$$f(QX) = \det(Q) f(X)$$

For proper rotations ($\det(Q) = 1$), $f$ is invariant, but for improper rotations ($\det(Q) = -1$), $f$ changes sign. A pseudoscalar is therefore a parity sensitive feature.

Crucially, parity sensitivity is complementary to body order: neither axis subsumes the other. A model can use high body-order features — even encoding the full local neighbourhood geometry via covariance-based local reference frames — while remaining $O(3)$-invariant and therefore chirality-blind. Conversely, the signed tetrahedral volume, requires only 4-body information. The formal table below summarises this two-dimensional taxonomy by giving examples of the types of features/models that fall within each category.

| Body order | $O(3)$-invariant (parity-even) | $SO(3)$-invariant, not $O(3)$-invariant (parity-sensitive) |
|---|---|---|
| **2-body** (pairs) | Pairwise distance $\|r_{ij}\|$ | *Empty* |
| **3-body** (triples) | Bond angle $\theta_{ijk} = \arccos(\hat{r}_{ij} \cdot \hat{r}_{ik})$ | *Empty* |
| **4-body** (quadruples) | Unsigned dihedral angle; unsigned volume $|\det[\cdots]|$ | Signed tetrahedral volume $\chi = \det[r_1 - r_4,\, r_2 - r_4,\, r_3 - r_4]$; oriented torsion angle |
| **$n$-body** (full neighbourhood) | Frame-averaged covariance LRF (all $2^3 = 8$ sign-flip frames) | Chiral frame-averaged covariance LRF (restricted to the $4$ right-handed frames) |

Note there are no parity sensitive features that have a body order $<4$, this is proved in section 3.3.

Here is the same table categorising previous work into this framework:

| Body order | $O(3)$-invariant (parity-even) | $SO(3)$-invariant, not $O(3)$-invariant (parity-sensitive) |
|---|---|---|
| **2-body** | SchNet, CGCNN | — |
| **3-body** | DimeNet, GemNet-T | — |
| **4-body** | — | SphereNet (oriented torsion angles); ChIRo; MolKGNN (signed volumes) |
| **$n$-body** | — | — |

Models propagating equivariant features (tensor order $> 0$) **between layers** fall outside this taxonomy into the GWL class: E(n)-GNN, PaiNN (Cartesian vectors); TFN, SEGNN, SE(3)-Transformer, MACE (spherical tensors).

**3.2 Level 1: Distances Are Chirality-Blind**
- Theorem: ‖rᵢⱼ‖ is O(3)-invariant (true scalar).
- Corollary: any function of pairwise distances cannot distinguish enantiomers.
- Connection to IGWL(2).

**3.3 No Chirality-Sensitive Scalar Below 4-Body Order**
- Theorem: the simplest pseudoscalar in 3D requires three linearly independent vectors, hence four atomic positions.
- Proof sketch: at 2-body, only ‖r‖ exists. At 3-body, cross product is a pseudovector not a scalar; contraction requires a 4th vector.

**3.4 Level 2: Signed Volume Is Chirality-Sensitive**
- Theorem: χ = det[r₁−r₄, r₂−r₄, r₃−r₄] is SO(3)-invariant and flips under reflection.
- Proof via det(RX) = det(R)det(X).
- Separation result for enantiomers.
- Discuss canonical ordering and <4 neighbour fallback.

**3.5 Level 3a: The Parity Trap (Frame Averaging over All 8 Frames)**
- Covariance eigenvalues are O(3)-invariant; eigenvectors are defined up to sign, giving 2³ = 8 possible frames.
- The set of all 8 frames is E(3)-equivariant (Puny et al., Proposition 1): under any rotation or reflection, the frame set maps to itself (set-wise). By Theorem 1, averaging mlp_msg over all 8 frames yields an E(3)-invariant message.
- Key negative result: despite using rich n-body geometric information (full neighbourhood covariance), the model is chirality-blind because both orientations are included in the average. High body order ≠ chirality sensitivity.
- Note: averaging raw projections over all 8 sign flips gives zero; the averaging must occur after the nonlinear message function to preserve expressivity (Puny et al., Theorem 4).

**3.6 Level 3b: Restricting to Right-Handed Frames**
- Construction: from the 8 frames, keep only the 4 with det(g) = +1. This is the SE(3)-equivariant frame from Puny et al. (Section 3.1, SE(d) case).
- Under R ∈ SO(3): right-handed frames map to right-handed frames → average is SO(3)-invariant.
- Under reflection P (det = −1): right-handed frames become left-handed → the frame set changes, the average changes → NOT O(3)-invariant, hence chirality-sensitive.
- Connection: Level 3b uses a strict subset (4 of 8) of Level 3a's frames. The excluded 4 frames are exactly the parity-flipped (left-handed) versions. This restriction encodes the same type of parity information as Level 2's signed volume — both depend on behaviour under improper rotations. The difference between 3a and 3b is purely the parity treatment, with body order held constant.

### 4. Methodology (~1 page)

- `InvariantMPNNLayer` backbone (from Practical 4) and IGWL classification.
- Feature implementations (concise, referencing Section 3). For Levels 3a/3b: covariance eigendecomposition is precomputed per atom; the 8 (or 4) frame projections are batched along the edge dimension and processed through mlp_msg in parallel, then mean-reduced. This is a constant-factor overhead (8× or 4× per edge) over Level 1.
- CIP canonical ordering for Level 2 is precomputed once per dataset.
- Degenerate eigenvalue fallback: if min|λᵢ − λⱼ| < ε for an atom, drop LRF features for that atom and fall back to distance-only message.
- Hyperparameters, datasets (QM9, ChIRo), training details.

### 5. Results (~1.5 pages)

- Table 1: QM9 MAE for all four levels.
- Table 2: ChIRo R/S accuracy.
- Table 3: ChIRo optical rotation MAE + sign accuracy.
- Highlight Level 3a at chance on chirality as empirical centrepiece.

### 6. Discussion (~1 page)

**6.1 Do Results Match Theory?** Walk through each level's prediction vs outcome. Discuss the distinction between chirality *detection* (R/S classification — can the model tell enantiomers apart?) and chirality-sensitive *property prediction* (optical rotation — can it use chirality information for a downstream physical task?). SphereNet's 98.2% R/S vs 65.5% l/d illustrates that detection is necessary but not sufficient for prediction.

**6.2 Limitations:**
- CIP canonical ordering for Level 2: requires molecular graph structure, not purely geometric.
- χ = 0 fallback for atoms with <4 neighbours (mitigated by re-injecting features at every layer).
- Degenerate covariance eigenvalues: frame undefined at atoms with repeated eigenvalues (co-dimension 2, rare in practice); handled by distance-only fallback.
- Frame averaging computational overhead: 8× (Level 3a) or 4× (Level 3b) message function evaluations per edge.
- IGWL ceiling (Proposition 6): equivariant architectures remain strictly more powerful.

**6.3 Relation to Course Concepts:**
- Invariance vs equivariance, message passing, WL hierarchy, group theory (O(3) vs SO(3)).

### 7. Conclusion and Outlook (~0.5 pages)

- Parity is complementary to body order and tensor order — neither subsumes the other.
- The taxonomy classifies geometric features along both axes.
- Future: combine parity-sensitive features with equivariant propagation; drug design applications.