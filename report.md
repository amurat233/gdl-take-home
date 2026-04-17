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

Inspired by SchNet, we will use distance as a body-order 2 baseline to show that while increasing body-order may increase performance on predictions that don't depend on chirality, we should expect to see them perform equally poorly on tasks where chirality is critical.

As $||Q(r_i-r_j)|| = ||r_i-r_j||$ for all orthogonal matrices $Q$, distance is an O(3)-invariant feature, which is unable to distinguish graph enantiomers. A direct consequence of this is that distance cannot be a parity sensitive feature.

**3.3 No Chirality-Sensitive Scalar Below 4-Body Order**
- Theorem: the simplest pseudoscalar in 3D requires three linearly independent vectors, hence four atomic positions.
- Proof sketch: at 2-body, only ‖r‖ exists. At 3-body, cross product is a pseudovector not a scalar; contraction requires a 4th vector.

**3.3 No Parity-Sensitive Scalar Below 4-Body Order**

```latex
Using a geometric argument we show that parity-sensitive features require a body-order of at least 4.

\begin{lemma}
Let $\mathcal{V} \subseteq (\mathbb{R}^3)^m$ be a set of ordered $m$-tuples of vectors in $\mathbb{R}^3$. If $\mathcal{O}_{SO(3)}(V) = \mathcal{O}_{O(3)}(V)$ for every $V \in \mathcal{V}$, then no parity-sensitive function exists on $\mathcal{V}$.
\end{lemma}

\begin{proof}
Let $f$ be $SO(3)$-invariant and let $Q \in O(3)$ with $\det(Q) = -1$. By hypothesis, there exists $R \in SO(3)$ such that $QV = RV$. Then $f(QV) = f(RV) = f(V)$, where the second equality follows from $SO(3)$-invariance. Since this holds for all $V \in \mathcal{V}$ and all improper $Q$, $f$ is $O(3)$-invariant.
\end{proof}

\begin{theorem}
For $m \leq 2$ vectors in $\mathbb{R}^3$ (equivalently, body order $\leq 3$), the $SO(3)$-orbit and $O(3)$-orbit of every configuration coincide. Consequently, no parity-sensitive feature exists below 4-body order.
\end{theorem}

\begin{proof}
Let $V = (v_1, \ldots, v_m)$ with $m \leq 2$, and let $Q \in O(3)$ with $\det(Q) = -1$. We construct $R \in SO(3)$ such that $Rv_i = Qv_i$ for all $i$.

The vectors $v_1, \ldots, v_m$ span a subspace $W \subseteq \mathbb{R}^3$ of dimension $d \leq \min(m, 3) \leq 2$. Since $d \leq 2$, the orthogonal complement $W^\perp$ has dimension at least 1. Let $n \in W^\perp$ be a unit vector and define:
$$R = Q \cdot H_n$$
where $H_n = I - 2nn^\top$ is the Householder reflection through the plane orthogonal to $n$. Since $\det(Q) = -1$ and $\det(H_n) = -1$, we have $\det(R) = 1$, so $R \in SO(3)$. For any $v_i \in W$, since $n \in W^\perp$ we have $n^\top v_i = 0$, giving:
$$H_n v_i = v_i - 2(n^\top v_i)n = v_i$$
Hence $Rv_i = QH_n v_i = Qv_i$ for all $i$. This shows $QV \in \mathcal{O}_{SO(3)}(V)$, so the orbits coincide. The result then follows from the Lemma.
\end{proof}

```

For any $m \geq 3$, this construction no longer holds, and in fact we can find parity sensitive functions of body-order greater than 2.

**3.4 Body-Order 4: Signed Volume Is Chirality-Sensitive**
We define the signed volume function $\chi(v_1, v_2, v_3) = \det[v_1, v_2, v_3]$ where $v_1, v_2, v_3 \in \mathbb{R}^3$ (technically this is the signed volume of the parallelepiped defined by the vectors, but this is the same as the tetrahedral volume up to a constant factor of $\frac{1}{6}$). Given an ordered tuple of position vectors $(r_1, \ldots, r_4)$, where $r_4$ is the central atom, we define a body-order 4 function $f(r_1, \ldots, r_4) = \det[r_1 - r_4,\; r_2 - r_4,\; r_3 - r_4]$. Since $f$ depends only on displacement vectors from $r_4$, it is invariant to global translations $r_i \mapsto r_i + t$. For rotational symmetry, let $V = [r_1 - r_4,\; r_2 - r_4,\; r_3 - r_4]$ denote the $3 \times 3$ matrix of column vectors. Under a rotation $Q$, each displacement transforms as $Q(r_i - r_4)$, so $V \mapsto QV$. Given that $\det(QV) = \det(Q)\det(V)$, we have that for all $Q \in SO(3)$, $\det(QV) = \det(V)$; the same is clearly not true for $Q \in O(3) \setminus SO(3)$, as we may have $\det(Q) = -1$, giving $\det(QV) = -\det(V)$. Therefore, we have a function $f$ which is both SE(3)-invariant and **not** E(3)-invariant, implying parity sensitivity by definition.

This immediately yields a separation result for enantiomers: if a molecule and its mirror image are related by a reflection $P \in O(3)$ with $\det(P) = -1$, then $f$ maps the original configuration to $+\det(V)$ and the reflected configuration to $-\det(V)$. Whenever $\det(V) \neq 0$ (i.e. the four atoms are not coplanar), the two enantiomers are mapped to distinct values, so $f$ provably distinguishes them.

One caveat is that the parity-sensitivity of this function is dependent on having a deterministic ordering for the tuple of vectors, as swapping any two vectors $v_i, v_j$ negates the determinant. In order to establish an ordering for $(r_1, r_2, r_3)$ given central atom $r_4$, we use the Cahn–Ingold–Prelog (CIP) priority rules to order the neighbours in decreasing priority. When CIP cannot establish a strict total order over the neighbours — for instance, when two or more substituents are chemically identical or the node has fewer than 3 constituent neighbours — we set the signed volume feature to 0.

For our non-parity aware baseline, we simply take the magnitude of the signed volume feature to destroy the negation effect of an improper rotation.

**3.5 Frame Averaging over Local Reference Frames**

For our most expressive feature we use a Local Reference Frame (LRF) to encode full geometric information about our central atom. By taking averages of the encoded positions over different reference frames, we show that chirality sensitivity depends on which frames are included in the average and not just on the richness of the geometric information itself.

Given a node $i$ in our graph with a set of neighbours $\mathcal{N}_i$, we define the $3 \times 3$ matrix $\Sigma_i = \frac{1}{|\mathcal{N}_i|} \sum_{j \in \mathcal{N}_i} r_{ij}\, r_{ij}^\top$, where $r_{ij} = r_j - r_i$, known as the covariance matrix. Since this only uses relative positions, it is invariant under global translations. By taking the eigenvectors of $\Sigma_i$, $\{e_1, e_2, e_3\}$ (in order of decreasing eigenvalue) as a basis we are able to create an LRF into which we can project our neighbours' positions: given a neighbour $j$ and an LRF defined by the eigenvector matrix $g=[ e_1;  e_2; e_3]$, $g^\top r_{ij}$ is the position of $j$ in the coordinate system defined by our LRF. However the eigenvectors are only defined up to sign: $e_k$ and $-e_k$ are both valid eigenvectors. This creates a $2^3 = 8$-fold sign ambiguity. Rather than resolving to a single LRF via an arbitrary sign convention, we follow the Frame Averaging (FA) approach of Puny et al. (2022) and define the set of all 8 sign-flip frames $\mathcal{F}_i = \{ g = [\alpha_1 e_1, \alpha_2 e_2, \alpha_3 e_3] \mid \alpha_k \in \{\pm 1\} \}$.

Each frame is an $n$-body feature in the IGWL hierarchy, meaning we cannot achieve a more expressivity by increasing body-order further. We now show that having a maximal body-order is not sufficient for parity-sensitivity, by considering two sets of reference frames, one which produces a parity sensitive model and one which does not.

The **parity-insensitive** variant averages over all 8 frames:
$$m_{ij}^{\text{all}} = \frac{1}{8} \sum_{g \in \mathcal{F}_i} \psi\left(h_i,\ h_j,\ e_{ij},\ \|r_{ij}\|,\ g^\top r_{ij}\right).$$
The **parity-sensitive** variant restricts to the 4 right-handed frames $\mathcal{F}_i^+ = \{ g \in \mathcal{F}_i \mid \det(g) = +1 \}$:
$$m_{ij}^{\text{chiral}} = \frac{1}{4} \sum_{g \in \mathcal{F}_i^+} \psi\left(h_i,\ h_j,\ e_{ij},\ \|r_{ij}\|,\ g^\top r_{ij} \right).$$
Under $Q \in O(3)$, each eigenvector transforms as $e_k$ maps to  $Qe_k$, so each frame is transformed using the map $g \mapsto Qg$. The projection becomes $(Qg)^\top(Qr_{ij}) = g^\top Q^\top Q\, r_{ij} = g^\top r_{ij}$, so the LRF projections themselves are unchanged regardless of $Q$. However, by considering how the set of frames over which we take our average changes under improper rotations we can determine if the message is parity sensitive.

Under $Q \in O(3)$, we observe the following transformations $\Sigma_i \mapsto Q\Sigma_i Q^\top$, $e_k \mapsto Qe_k$ and $\mathcal{F}_i \mapsto Q\mathcal{F}_i$. The frame set is also rotated, but the bijection $g \leftrightarrow Qg$ pairs each original frame with a transformed frame through which the projection is identical: $(Qg)^\top(Qr_{ij}) = g^\top r_{ij}$, this equality holds because $Q^\top Q=I$. Since the parity-insensitive variant averages over all 8 sign-flip frames, and both the original and transformed molecules generate the same set of projected coordinates, the average is unchanged. The message $m_{ij}^{\text{all}}$ is therefore $E(3)$-invariant. The 8 frames comprise 4 right-handed ($\det(g)=+1$) and 4 left-handed ($\det(g)=-1$) orientations. Given this O(3) invariance we know that these messages are chirality-blind, despite its LRF projections encoding the full angular structure of the neighbourhood and being an n-body feature.

For the parity-sensitive variant, the same bijection $g \leftrightarrow Qg$ applies, with $(Qg)^\top(Qr_{ij}) = g^\top r_{ij}$. Under a proper rotation $Q \in SO(3)$, $\det(Qg) = \det(g)$. This means that each frame in $\mathcal{F}_i^+$ is paired with a frame in our transformed set $Q\mathcal{F}_i^+$. So under the transformation $Q$ we end up taking an average over frames in $Q\mathcal{F}_i^+$ which due to the bijection has the same projections as frames in $\mathcal{F}_i^+$, so $m_{ij}^{\text{chiral}}$ is $SO(3)$-invariant. On the other hand, under an improper rotation $P$ with $\det(P) = -1$, $\det(Pg) = -\det(g)$, so the bijection maps right-handed frames to left-handed frames. The transformed molecule's right-handed frames $P\mathcal{F}_i^+$ correspond to the original molecule's left-handed frames $\mathcal{F}_i^-$, and any sufficiently expressive function $\psi$ (such as an MLP) will have a different average over $\mathcal{F}_i^-$ than over $\mathcal{F}_i^+$. The message $m_{ij}^{\text{chiral}}$ is therefore **not** $O(3)$-invariant, making this variant $SE(3)$-invariant and chirality-sensitive.

Based on the IGWL framework both models are equally expressive, with the only difference being the set of reference frames over which we take our average, however we have now shown that one model is parity sensitive while the other one is not.

One practical consideration: when $\Sigma_i$ has degenerate eigenvalues (e.g. in planar or linear neighbourhoods), the eigenvectors are ill-defined, meaning no LRF can be constructed. We fall back to distance-only messages for such atoms by setting all LRF embeddings to 0; this is rare in practice for organic molecules.

### 4. Methodology

#### 4.1 Shared Backbone

In order to isolate the effects of the geometric features from other architectural decisions, all experiments will use the `InvariantMPNNLayer` from Practical 4 of the GDL Course (citation).

The update rule at layer $\ell$ is:

$$h_i^{(\ell+1)} = \phi\!\left(h_i^{(\ell)},\; \sum_{j \in \mathcal{N}_i} \psi\!\left(h_i^{(\ell)},\, h_j^{(\ell)},\, \mathbf{g}_{ij}\right)\right)$$

where $\psi: \mathbb{R}^{2d + d_g} \to \mathbb{R}^d$ and $\phi: \mathbb{R}^{2d} \to \mathbb{R}^d$ are two-layer MLPs with BatchNorm and ReLU activations. 

The geometric feature vector $\mathbf{g}_{ij} \in \mathbb{R}^{d_g}$ is the sole experimental variable; all other components ( such as MLP architectures, sum aggregation, residual connections, global mean-pool readout, and linear prediction head) remain fixed across conditions. Neighbourhoods $\mathcal{N}_i$ follow covalent bond topology. All models are IGWL-class as they have tensor order 0 and have no equivariant propagation between layers.

Like in the practical, geometric features are recomputed from raw atomic positions at every layer, ensuring chirality information is freshly injected rather than diluted by successive aggregations.

#### 4.2 Geometric Feature

We instantiate five models with different geometric features spanning the body-order × parity taxonomy from Section 3. Edge features (4-dimensional bond-type one-hot encoding) are concatenated with $\mathbf{g}_{ij}$ in all conditions.

**2-body, parity-insensitive.** The geometric feature is the scalar interatomic distance:
$$\mathbf{g}_{ij} = \left[\|r_{ij}\|\right] \in \mathbb{R}^1.$$
This corresponds to IGWL(2) and serves as the SchNet-class baseline.

**4-body, parity-sensitive.** For each atom $i$ with at least three CIP-orderable neighbours, we compute the signed volume $\chi_i = \det[r_{\pi(1)} - r_i,\; r_{\pi(2)} - r_i,\; r_{\pi(3)} - r_i]$ where $\pi$ is the CIP priority ordering. When CIP cannot establish a strict total order or $|\mathcal{N}_i| < 3$, we set $\chi_i = 0$. The geometric feature vector is:
$$\mathbf{g}_{ij} = \left[\|r_{ij}\|,\; \chi_i,\; \chi_j\right] \in \mathbb{R}^3.$$
Including both endpoint volumes allows the message function to capture interactions between chiral centres.

**4-body, parity-insensitive.** In order to remove the chirality sensitivity of the 4-body feature we take the magnitude of the volume $|\chi_i|$ instead:
$$\mathbf{g}_{ij} = \left[\|r_{ij}\|,\; |\chi_i|,\; |\chi_j|\right] \in \mathbb{R}^3.$$
Same body order, same information content up to sign. Any performance gap on chirality tasks is attributable purely to parity sensitivity.

**$n$-body, parity-insensitive.** Using the eigendecomposition of the covariance matrix and frame set $\mathcal{F}_i$ defined in Section 3.5, we get the following message for the parity-insensitive frame averaged LRF:
$$m_{ij} = \frac{1}{8} \sum_{g \in \mathcal{F}_i} \psi\!\left(h_i,\, h_j,\, \|r_{ij}\|,\, g^\top r_{ij}\right).$$
The 8 projections are stacked along a batch dimension and processed through $\psi$ in a single forward pass, then averaged into a single vector. When $\Sigma_i$ has degenerate eigenvalues ($\min_{k \neq l} |\lambda_k - \lambda_l| < 10^{-6}$), the LRF projection is zeroed out, falling back to distance-only.

**$n$-body, parity-sensitive.** Same as above, but we restrict our LRF set to $\mathcal{F}_i^+ = \{g \in \mathcal{F}_i \mid \det(g) = +1\}$:
$$m_{ij} = \frac{1}{4} \sum_{g \in \mathcal{F}_i^+} \psi\!\left(h_i,\, h_j,\, \|r_{ij}\|,\, g^\top r_{ij}\right).$$
The only difference from the parity-insensitive $n$-body condition is which frames are averaged over.

#### 4.3 Datasets and Tasks

**QM9 (sanity check).** QM9 is a dataset of ~130,000 small organic molecules with 19 quantum-chemical property labels computed at the DFT level of theory. We will only evaluate our models on a small subset of 3k molecules on the dipole moment magnitude target $\mu$. As the target is a scalar magnitude it is O(3) invariant so we should expect our parity sensitive models to perform the same as their corresponding parity insensitive models. Divergence would signal a confound rather than a parity effect. We will use a 1k/1k/1k split, MSE loss, and MAE as our evaluation metric in original physical units after de-normalisation.

**ChIRo R/S classification (primary experiment).** Binary classification of CIP stereodescriptors from Adams et al. (2022). A parity-insensitive model is provably limited to 50% (random chance), as R/S is a descriptor of molecule structure which is computed algorithmically, a parity-sensitive model with sufficient expressivity should reach near perfect accuracy. We use benchmark-provided splits, binary cross-entropy loss, and will report accuracy and ROC-AUC for each model.

**ChIRo enantiomer docking ranking (secondary experiment).** The l/d (optical-rotation sign) data from Adams et al. is not publicly redistributable — it must be extracted from Reaxys — so we substitute the authors' enantiomer-docking split as a simpler stand-in for a chirality-*dependent* downstream property. Each molecule has a top docking score $s$ against an enantiosensitive protein pocket; the pickled split pairs enantiomers whose scores differ by margin $\geq 3$, so the two members of each pair are guaranteed to be separable only by a parity-sensitive model. Following Adams et al., we frame this as **pairwise ranking**: the model is trained with MSE on (z-score normalised) $s$, and at evaluation time we average predictions across a stereoisomer's conformers, then compute **ranking accuracy** — the fraction of enantiomer pairs for which $\mathrm{sign}(\hat{s}_R - \hat{s}_S) = \mathrm{sign}(s_R - s_S)$. A parity-insensitive model produces identical predictions for the two enantiomers of each pair (their atomic graphs and distance matrices are identical), so its ranking accuracy is exactly 0.5; a parity-sensitive model can exceed this floor. We use the benchmark-provided splits and subsample 5,000 conformers per split at the *pair* level (so both enantiomers of every retained pair survive) to keep runtime comparable to QM9.

#### 4.4 Training Protocol

All models: 4 message-passing layers, hidden dimension $d = 64$, Adam optimiser (LR $10^{-3}$), ReduceLROnPlateau (factor 0.9, patience 5, min LR $10^{-5}$), batch size 32. QM9 trains for 100 epochs, ChIRo (both R/S and docking) for 50. Best checkpoint selected by validation performance. Hyperparameters are fixed across all conditions — no per-condition tuning. Each configuration is run with 3 random seeds; we report mean $\pm$ standard deviation. For FA-LRF conditions, the input dimension of $\psi$ increases by 3 (the projection); MLP width remains $d = 64$.

### 5. Results (~1.5 pages)

- Table 1: QM9 MAE for all five conditions.
- Table 2: ChIRo R/S accuracy + ROC-AUC.
- Table 3: ChIRo enantiomer-docking ranking accuracy.
- Highlight the parity-insensitive n-body condition at chance (0.5) on both R/S classification and docking ranking as the empirical centrepiece.

### 6. Discussion (~1 page)

**6.1 Do Results Match Theory?** Walk through each condition's prediction vs outcome. Discuss the distinction between chirality *detection* (R/S classification — can the model tell enantiomers apart?) and chirality-sensitive *property prediction* (enantiomer docking ranking — can it use chirality information to predict which enantiomer binds better?). SphereNet's 98.2% R/S vs 65.5% l/d (the closest published analogue to our docking split) illustrates that detection is necessary but not sufficient for prediction.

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