# Parity, Not Just Body Order: A Hierarchy of Geometric Features for Chirality-Sensitive Molecular Property Prediction

## Research Direction

Many invariant geometric GNNs construct molecular representations from local invariant scalars — distances (SchNet), angles (DimeNet), torsions (SphereNet) — which are then passed through message-passing layers. The Geometric Weisfeiler-Leman (GWL) framework of Joshi et al. (2023) characterises the expressivity of such architectures along axes of body order, tensor order, and depth, but treats the symmetry group G as a fixed choice. It does not address the distinction between E(3)- and SE(3)-invariance, which determines whether a model can distinguish enantiomers — mirror-image molecules with identical distances but distinct chemical properties.

We propose a complementary axis of expressivity: **parity sensitivity**, i.e. whether a geometric descriptor changes under improper rotations (reflections). We study a two-dimensional taxonomy of local geometric features, varying both body order and parity behaviour, within a fixed invariant message-passing backbone. The central claim is that chirality sensitivity is governed by parity, not body order: higher body-order features can remain chirality-blind (e.g. covariance-based LRFs), while the minimal chirality-sensitive feature requires exactly 4-body order (the signed tetrahedral volume). We formalise this via proofs of each feature's invariance group and separation properties, and test the theoretical predictions experimentally.

---

## Feature Taxonomy (2 × 4 Table)

Rows = body order; columns = symmetry group. Each cell contains the geometric feature and its chirality behaviour.

| Body order | E(3)-invariant (chirality-blind) | SE(3)-invariant (chirality-sensitive) |
|---|---|---|
| **2-body** (pairs) | Pairwise distances ‖rᵢⱼ‖ | *Empty* — no 2-body pseudoscalar exists in 3D |
| **3-body** (triples) | Bond angles θᵢⱼₖ = arccos(r̂ᵢⱼ · r̂ᵢₖ) | *Empty* — cross product is a pseudovector (not scalar); contraction to a scalar requires a 4th atom |
| **4-body** (quadruples) | Unsigned volume \|det[...]\|; unsigned dihedral angles | **Signed tetrahedral volume** χ = det[r₁−r₄, r₂−r₄, r₃−r₄] (pseudoscalar); **oriented torsion angles** (anticlockwise convention defines a pseudoscalar via implicit cross product) |
| **n-body** (full neighbourhood) | Frame-averaged covariance LRF (average over all 8 sign-flip frames → E(3)-invariant) | **Chiral frame-averaged LRF** (average over 4 right-handed frames only → SE(3)-invariant) |

**Positioning of existing models in this framework:**

- **SchNet** — 2-body, E(3)-invariant. Distances only. ~50% on R/S classification (chance), confirming chirality-blindness.
- **DimeNet++** — 3-body, E(3)-invariant. Distances + angles. 65.7% on R/S — above chance but well below saturation; likely reflects atom-type correlations rather than genuine chirality sensitivity.
- **SphereNet** — 4-body, de facto SE(3)-invariant. Uses oriented torsion angles: the "anticlockwise" convention for ordering projected neighbours around each edge implicitly involves a cross-product-type operation, breaking reflection symmetry. The paper claims "invariant to translation and rotation" (correct for proper rotations/SO(3)) but does not claim invariance to reflections. 98.2% on R/S confirms chirality sensitivity. However, SphereNet underperforms on l/d classification (65.5% vs ChIRo's 79.3%) because l/d is a global physical property (optical rotation direction) requiring more than local chirality detection — see notes.md.
- **ChIRo** — 4-body, SE(3)-invariant. Purpose-built for chirality-sensitive property prediction.
- **SEGNN** — operates on a different axis entirely (tensor order / equivariant propagation). GWL-class, not IGWL-class. Represents an expressivity ceiling that no invariant architecture can reach regardless of body order or parity.

---

## Methodology

### Architecture

All experiments use the `InvariantMPNNLayer` from Practical 4 as a shared backbone. The only variable is the set of geometric features fed into the message function. This controlled design ensures performance differences are attributable to geometric features, not architectural choices. All models are IGWL-class (invariant message passing; no equivariant feature propagation between layers). We use covalent bond topology to define neighbourhoods (not radius cutoffs); since molecular graphs are not fully connected, the IGWL expressivity gap (Proposition 10, Joshi et al.) remains.

### Feature Implementations

**Level 1 — Distances (2-body, E(3)-invariant):**
Message function receives ‖rᵢⱼ‖ for each edge (i,j). SchNet-style baseline. Expanded via radial basis functions (Gaussian RBFs).

**Level 2 — Signed tetrahedral volume (4-body, SE(3)-invariant):**
For each atom i with ≥4 neighbours, compute χᵢ = det[r₁−r₄, r₂−r₄, r₃−r₄] using four neighbours with CIP-based canonical ordering (Cahn–Ingold–Prelog priority rules applied to the molecular graph). For atoms with <4 neighbours, χᵢ = 0. CIP ordering is precomputed once per dataset. Message function receives ‖rᵢⱼ‖ concatenated with χᵢ and χⱼ. Geometric features (distances and signed volumes) are recomputed from raw positions at every message-passing layer, so the chirality signal is freshly injected at each layer rather than diluted by aggregation.

**Level 3a — Frame-Averaged Covariance LRF (n-body, E(3)-invariant):**
Compute the 3×3 covariance matrix Σᵢ = (1/|Nᵢ|) Σⱼ rᵢⱼ rᵢⱼᵀ. Eigendecompose to get eigenvectors {e₁, e₂, e₃} ordered by eigenvalue magnitude. These eigenvectors have a 2³ = 8-fold sign ambiguity (each eₖ or −eₖ is equally valid). Generate all 8 sign-flip frames Fᵢ = {diag(α₁, α₂, α₃) · [e₁, e₂, e₃] | αₖ ∈ {±1}}. For each frame g ∈ Fᵢ, project the neighbour displacement: fᵢⱼᵍ = gᵀrᵢⱼ ∈ ℝ³. The message function concatenates [hᵢ, hⱼ, ‖rᵢⱼ‖, fᵢⱼᵍ, eᵢⱼ] and passes through mlp_msg; the output is averaged over all 8 frames:

mᵢⱼ = (1/8) Σ_{g ∈ Fᵢ} mlp_msg(hᵢ, hⱼ, ‖rᵢⱼ‖, fᵢⱼᵍ, eᵢⱼ)

The PCA-based frame set is E(3)-equivariant (Puny et al., Proposition 1), so by the Frame Averaging theorem (Puny et al., Theorem 1) the averaged message is provably E(3)-invariant. Because the 8 frames include both orientations (4 right-handed + 4 left-handed), parity information is averaged away → chirality-blind. In practice, all 8 projections are batched into a single tensor operation and processed through mlp_msg in parallel.

**Level 3b — Chiral Frame-Averaged LRF (n-body, SE(3)-invariant):**
Same covariance eigendecomposition as Level 3a, but restrict to the 4 right-handed frames: F⁺ᵢ = {g ∈ Fᵢ | det(g) = +1}. The message is averaged over these 4 frames only:

mᵢⱼ = (1/4) Σ_{g ∈ F⁺ᵢ} mlp_msg(hᵢ, hⱼ, ‖rᵢⱼ‖, fᵢⱼᵍ, eᵢⱼ)

Under proper rotations R ∈ SO(3), right-handed frames map to right-handed frames, so the average is SO(3)-invariant. Under a reflection, right-handed frames become left-handed, so the frame set changes and the average changes → the output is SE(3)-invariant but NOT E(3)-invariant, hence chirality-sensitive. The only difference from Level 3a is which frames are included: 8 (both orientations) vs 4 (right-handed only). This directly isolates parity as the variable.

---

## Experiments

### Experiment 1: QM9 — General Molecular Property Prediction (Sanity Check)

**Purpose:** Validate the controlled experimental design. Most QM9 targets are achiral properties and should not benefit from chirality-sensitive features. If Level 3a ≈ Level 3b on achiral targets, that confirms chirality sensitivity is irrelevant here and the two differ only in parity behaviour.

**Setup:**
- Targets: 3–4 QM9 properties (e.g. HOMO-LUMO gap, U0, μ, α)
- All four feature levels on the same backbone
- Standard QM9 train/val/test split
- Metric: MAE
- Hyperparameters: fix across all levels. Tune once on Level 1, reuse.

**Expected results:** All levels roughly comparable. Small improvements from richer features acceptable.

### Experiment 2: ChIRo — R/S Classification

**Purpose:** Direct test of the theoretical separation results. The single most important experiment.

**Setup:**
- ChIRo R/S classification benchmark
- All four feature levels
- Metric: accuracy

**Expected results:**
- Level 1 (distances): ~50% (random chance). Provably cannot distinguish.
- Level 2 (signed volume): high accuracy.
- Level 3a (covariance LRF): ~50%. High body order, chirality-blind.
- Level 3b (hybrid LRF): high accuracy.

The Level 3a result is the key empirical evidence for "parity, not body order."

### Experiment 3: ChIRo — Optical Rotation Prediction

**Purpose:** Real-world chirality-sensitive regression task.

**Setup:**
- ChIRo optical rotation dataset
- Regression: predict [α]D
- All four feature levels
- Metric: MAE and sign accuracy

**Expected results:**
- Levels 1 and 3a: poor sign accuracy (chirality-blind)
- Levels 2 and 3b: good sign accuracy (chirality-sensitive)

### Experiment 4 (if time permits): Data Efficiency

**Purpose:** Practical value of richer features in low-data regimes.

**Setup:** Subsample QM9 training set at 1k, 5k, 10k, 50k, 110k. Plot MAE vs training size for each level.

---

## Report Structure (NeurIPS format, 9 pages max)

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

---

## 7-Day Schedule

| Day | Task | Deliverable |
|-----|------|-------------|
| **1** | Write Sections 3.1–3.6 (theory/proofs) + Section 1 (intro draft) | Theory section complete |
| **2** | Write Section 2 (related work) + Section 4 (methodology). Begin implementing Level 1 baseline. | Written sections done; Level 1 code running |
| **3** | Implement Levels 2, 3a, 3b features. Run Level 1 on QM9. | All feature code complete; Level 1 QM9 results |
| **4** | Run all levels on QM9. Run all levels on ChIRo R/S. | QM9 + R/S results collected |
| **5** | Run ChIRo optical rotation. Debug/re-run as needed. | All results collected |
| **6** | Write Sections 5 + 6. Create tables and figures. | Results + discussion drafted |
| **7** | Write Section 7. Polish intro. Proofread. NeurIPS formatting. Package code. | Submission-ready |

**If behind schedule:** Drop Experiment 3 (optical rotation). R/S classification alone demonstrates the thesis. Drop Experiment 4 (data efficiency) entirely.
