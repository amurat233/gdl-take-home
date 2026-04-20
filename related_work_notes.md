# Related Work — Key Points & Citations

Notes for the "Background and Related Work" section of *Parity, Not Just Body Order*. Organised by the four subsections you already outlined, plus a final section listing citations that are missing from `references.bib` and need to be added.

---

## 1. Geometric GNNs and Invariant Message Passing

**Framing moves:** start from general message passing, narrow to geometric GNNs, then narrow again to the invariant (tensor-order-0) sub-class that your experiments live inside.

- **MPNN as the general scaffolding.** `\citet{gilmer_neural_2017}` unified early molecular GNNs under the Message Passing Neural Network (MPNN) framework on 2D graphs. Anchor here as the ancestor — everything that follows adds geometry to the messages.
- **SchNet as the canonical 2-body invariant.** `\citet{schutt_schnet_2018}` uses only pairwise distances with continuous-filter convolutions. Good representative of the "body-order 2, parity-off" cell of your taxonomy. Worth noting that ChIRo shows SchNet collapses to ~54.5% on R/S classification — virtually random — which you already echo in your results section.
- **CGCNN as a crystals-side 2-body baseline.** `\citet{xie_crystal_2018}` same cell of your taxonomy, different domain; useful breadth citation.
- **DimeNet raises the body order to 3.** `\citet{gasteiger_directional_2019}` added bond-angle information via directional message passing and reported ~31% average improvement over SchNet on QM9. Fits your 3-body parity-off cell. DimeNet++ hits ~65.7% on R/S (per ChIRo), so *it helps* relative to SchNet but still doesn't crack chirality — exactly the body-order-alone-isn't-enough story you want to tell.
- **A parallel line of equivariant architectures propagates non-scalar (steerable/vector) features between layers** rather than only invariant scalars: Tensor Field Networks `\citep{thomas_tensor_2018}`, SE(3)-Transformers `\citep{fuchs_se3_2020}`, EGNN `\citep{satorras_egnn_2021}`, PaiNN `\citep{schutt_equivariant_2021}`, and more recently NequIP `\citep{batzner_e3_2022}` and MACE `\citep{batatia_mace_2022}`. These are typically more expressive but also more expensive; your experiments deliberately stay within the invariant (IGWL) class to isolate the effect of the geometric feature itself, so this line is context rather than a direct comparison. One sentence acknowledging them here is enough — §4 below brings SEGNN back as the theoretical ceiling.
- **GWL unifies both lineages.** `\citet{joshi_expressive_2023}` gives you the framework-level claim you build on: for geometric GNNs, expressivity stratifies by (i) invariant vs equivariant propagation and (ii) body order. You already lean on this. Your contribution is to argue this two-dimensional picture is missing a third axis, parity.
- **Geometric Deep Learning as the broader programme.** `\citet{bronstein_geometric_2021}` frames invariance/equivariance under physical symmetries as a first-class design principle — useful for motivating *why* the invariance group matters at all.

**Useful one-liners for the narrative:**
- MPNNs originally treated molecules as flat graphs; SchNet and successors added distance, then angles, then dihedrals.
- In parallel, equivariant architectures (TFN, SE(3)-Transformer, EGNN, PaiNN, NequIP, MACE) propagate steerable features between layers and sit above the invariant class in expressivity at higher computational cost.
- This upward march through body-order and the invariant/equivariant split are both captured by `\citet{joshi_expressive_2023}`'s GWL/IGWL hierarchy — but GWL treats the symmetry group as a fixed input rather than a variable axis of expressivity.

---

## 2. Chirality in Geometric Deep Learning

This is the core of your related work. Three threads to weave together.

### 2a. Why distance/angle-only models fail

- **Pozdnyakov et al.'s incompleteness result is the canonical motivation.** `\citet{pozdnyakov_incompleteness_2020}` *explicitly* constructs pairs of atomic environments ($X^+$ and $X^-$) that are mirror images, share *all* 2-body and 3-body scalar invariants, and are only distinguished by 4-body tetrahedral features. This paper is the single strongest citation for your Theorem — it is the chemistry-physics precursor of your "no parity-sensitive feature below body-order 4" result, expressed via completeness rather than parity. **Strongly recommend adding this citation**; your proof generalises/abstracts their specific construction. Worth saying: Pozdnyakov et al. prove the existence of a specific counterexample, whereas your lemma-and-theorem argument in §\ref{sec:parity_requires_high_body_proof} gives a group-theoretic proof covering *all* $m \leq 2$ (i.e. body order $\leq 3$).

### 2b. Explicit chirality-aware architectures

- **ChIRo — the main benchmark paper.** `\citet{adams_learning_2021}` is SE(3)-invariant (parity-sensitive), models chirality via coupled *torsion angles*, and establishes the R/S classification and enantiomer-docking benchmarks you use. Key numbers to anchor your table against: ChIRo 98.5% on R/S, SchNet 54.5%, DimeNet++ 65.7%, SphereNet 98.2%. Their critique of 2D chiral tags ("using chiral tags as the only indication of chirality…does not improve performance") is a nice quotable claim about why *structural* chirality encoding beats *labelled* chirality.
- **SphereNet — 4-body parity-sensitive via oriented torsions.** `\citet{liu_spherical_2022}` parameterises each atom in spherical coordinates $(d, \theta, \varphi)$, where $\varphi$ is a *directed* (signed) torsion angle; the paper states explicitly "by using angle and torsion, SMP can easily recognize the chirality property." Fits your 4-body parity-on cell.
- **MolKGNN — 4-body parity-sensitive via signed tetrahedral volumes.** `\citet{liu_interpretable_2022}` computes the scalar triple product $\xi = \tfrac{1}{6}(a \times b) \cdot c$ for each chiral centre and flips a similarity score when the sign disagrees. Architecturally the closest analogue to your signed-volume feature. Worth noting they do *not* use CIP priorities (they need four chemically distinct substituents), whereas you use CIP as the canonical ordering — a small but citable methodological difference.
- **Two categories of chirality encoding in the literature:** (i) 2D chiral tags propagated as node features (Pattanaik et al. 2020; Yang et al. 2019, both referenced by ChIRo but not in your `references.bib` — only cite if you want to contrast label-based and structure-based approaches, otherwise fine to skip); (ii) 3D structural features that are intrinsically parity-sensitive (ChIRo torsions, SphereNet oriented dihedrals, MolKGNN signed volumes). Your taxonomy is a principled way of unifying (ii).

### 2c. A clarifying observation you can make

None of the chirality-aware papers above formalise *what makes* their features chirality-sensitive — they gesture at directed torsions or signed volumes and move on. `\citet{joshi_expressive_2023}`'s GWL is the only prior framework that attempts a systematic expressivity account of geometric GNNs, but it treats $\mathfrak{G}$ as fixed (typically $O(3)$), so the question "which models can tell enantiomers apart?" never comes up. Your contribution is to name parity-sensitivity as the axis and place all three of ChIRo/SphereNet/MolKGNN within the same framework.

---

## 3. Local Reference Frames and Frame Averaging

### 3a. Frame Averaging (the key missing citation)

- **Puny et al. 2022 — you already invoke this in §\ref{sec:n_body_frame} but it is not in `references.bib`.** `\citet{puny_frame_2022}` introduces Frame Averaging: replace full group averaging over $G$ with averaging over a carefully chosen *frame* $\mathcal{F}(X) \subseteq G$, giving exact invariance/equivariance at a fraction of the cost. For SE(d), they restrict the frame to "orthogonal, positive-orientation matrices" ($\det = +1$), yielding $2^{d-1}$ frames in $d=3$ — exactly the four right-handed frames you use for the parity-sensitive $n$-body variant. Worth emphasising: Puny et al. already distinguish $E(d)$ from $SE(d)$ frames, but they do not motivate the distinction through chirality. Your contribution is to re-interpret their $SE(3)$-frame restriction as the canonical way to get a parity-sensitive $n$-body feature.

### 3b. Local frames with cross products

- **ClofNet — SO(3)-equivariant local frames that are *not* parity-sensitive.** `\citet{du_se3_2022}` constructs per-edge orthonormal frames via cross products ($a_{ij}, b_{ij}=a_{ij}\times \text{something}, c_{ij}=a_{ij}\times b_{ij}$). It is a useful foil: despite being local-frame-based, ClofNet explicitly notes (Remark A.4 in their paper) that it is *anti-symmetric* under central reflection, i.e. it is SO(3)-equivariant but E(3)-invariant at readout → falls in your parity-off column. This gives you a clean counter-example showing that "local frames" alone ≠ "parity-sensitive." The distinction is which frames you include: right-handed only (parity-on) vs. all sign-flips (parity-off).

### 3c. Pre-DL precedents from 3D computer vision

Optional depth — adds scholarly breadth since the idea of covariance-based local frames long predates ML for molecules.

- `\citet{mian_repeatability_2010}` and `\citet{tombari_unique_2010}` both build covariance/PCA-derived local reference frames for 3D shape description and keypoint matching. They face the same sign-ambiguity problem you address with frame averaging, but resolve it by *disambiguation heuristics* (sign-determination rules) rather than averaging. Citing these positions your choice of $|\mathcal{F}_i| = 4$ or $8$ within a longer tradition. One-line treatment is enough.

---

## 4. Equivariant Architectures as Theoretical Ceiling

This subsection exists to frame your IGWL-only experiments against the more powerful GWL class — useful for your limitations/outlook.

- **SEGNN as the canonical steerable-message equivariant model.** `\citet{brandstetter_geometric_2022}` propagates steerable (tensor-order > 0) features between layers. You already cite this in the table caption and in the Discussion. Worth reinforcing in related work: SEGNN (and in general the GWL class) sidesteps the IGWL bottleneck entirely, so any conclusion your paper draws applies specifically within IGWL.
- **Joshi et al.'s equivariant-strictly-more-expressive result** (`\citet{joshi_expressive_2023}`, Theorem 8): equivariant layers strictly dominate invariant ones. Pair this with your parity-sensitivity axis — you're showing that *within* the invariant class, there's still a meaningful expressivity stratification that GWL doesn't capture.
- **Optional:** you could briefly acknowledge NequIP/MACE-style equivariant models (irreps-based message passing). Not in your papers folder — only mention if you have time to cite responsibly; otherwise SEGNN alone covers the "ceiling" story.

---

## 5. Missing citations — please add to `references.bib`

Five of the papers you plan to cite are either already invoked in your text without BibTeX entries, or are strong candidates to add. Suggested entries:

```bibtex
@inproceedings{puny_frame_2022,
  title   = {Frame Averaging for Invariant and Equivariant Network Design},
  author  = {Puny, Omri and Atzmon, Matan and Ben-Hamu, Heli and Misra, Ishan
             and Grover, Aditya and Smith, Edward J. and Lipman, Yaron},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year    = {2022},
}

@article{pozdnyakov_incompleteness_2020,
  title   = {Incompleteness of Atomic Structure Representations},
  author  = {Pozdnyakov, Sergey N. and Willatt, Michael J. and Bart\'ok, Albert P.
             and Ortner, Christoph and Cs\'anyi, G\'abor and Ceriotti, Michele},
  journal = {Physical Review Letters},
  volume  = {125},
  number  = {16},
  pages   = {166001},
  year    = {2020},
}

@inproceedings{du_se3_2022,
  title   = {{SE(3)} Equivariant Graph Neural Networks with Complete Local Frames},
  author  = {Du, Weitao and Zhang, He and Du, Yuanqi and Meng, Qi and Chen, Wei
             and Zheng, Nanning and Shao, Bin and Liu, Tie-Yan},
  booktitle = {Proceedings of the 39th International Conference on Machine Learning (ICML)},
  year    = {2022},
  pages   = {5724--5735},
}

@article{mian_repeatability_2010,
  title   = {On the Repeatability and Quality of Keypoints for Local Feature-based
             {3D} Object Retrieval from Cluttered Scenes},
  author  = {Mian, Ajmal and Bennamoun, Mohammed and Owens, Robyn},
  journal = {International Journal of Computer Vision},
  volume  = {89},
  number  = {2--3},
  pages   = {348--361},
  year    = {2010},
}

@inproceedings{tombari_unique_2010,
  title   = {Unique Signatures of Histograms for Local Surface Description},
  author  = {Tombari, Federico and Salti, Samuele and Di Stefano, Luigi},
  booktitle = {European Conference on Computer Vision (ECCV)},
  pages   = {356--369},
  year    = {2010},
  publisher = {Springer},
}

% --- Optional: equivariant-architecture line, for §1 ---
@inproceedings{thomas_tensor_2018,
  title   = {Tensor Field Networks: Rotation- and Translation-Equivariant
             Neural Networks for {3D} Point Clouds},
  author  = {Thomas, Nathaniel and Smidt, Tess and Kearnes, Steven and Yang, Lusann
             and Li, Li and Kohlhoff, Kai and Riley, Patrick},
  booktitle = {arXiv preprint arXiv:1802.08219},
  year    = {2018},
}

@inproceedings{fuchs_se3_2020,
  title   = {{SE(3)}-Transformers: {3D} Roto-Translation Equivariant Attention Networks},
  author  = {Fuchs, Fabian B. and Worrall, Daniel E. and Fischer, Volker and Welling, Max},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year    = {2020},
}

@inproceedings{satorras_egnn_2021,
  title   = {{E(n)} Equivariant Graph Neural Networks},
  author  = {Satorras, V\'{i}ctor Garcia and Hoogeboom, Emiel and Welling, Max},
  booktitle = {Proceedings of the 38th International Conference on Machine Learning (ICML)},
  year    = {2021},
}

@inproceedings{schutt_equivariant_2021,
  title   = {Equivariant Message Passing for the Prediction of Tensorial Properties
             and Molecular Spectra},
  author  = {Sch\"{u}tt, Kristof T. and Unke, Oliver T. and Gastegger, Michael},
  booktitle = {Proceedings of the 38th International Conference on Machine Learning (ICML)},
  year    = {2021},
}

@article{batzner_e3_2022,
  title   = {{E(3)}-Equivariant Graph Neural Networks for Data-Efficient and Accurate
             Interatomic Potentials},
  author  = {Batzner, Simon and Musaelian, Albert and Sun, Lixin and Geiger, Mario
             and Mailoa, Jonathan P. and Kornbluth, Mordechai and Molinari, Nicola
             and Smidt, Tess E. and Kozinsky, Boris},
  journal = {Nature Communications},
  volume  = {13},
  pages   = {2453},
  year    = {2022},
}

@inproceedings{batatia_mace_2022,
  title   = {{MACE}: Higher Order Equivariant Message Passing Neural Networks
             for Fast and Accurate Force Fields},
  author  = {Batatia, Ilyes and Kov\'acs, D\'avid P\'eter and Simm, Gregor N. C.
             and Ortner, Christoph and Cs\'anyi, G\'abor},
  booktitle = {Advances in Neural Information Processing Systems (NeurIPS)},
  year    = {2022},
}
```

Double-check the Pozdnyakov venue — some versions of this work were submitted as a preprint before landing in Phys. Rev. Lett. The one in your Papers folder is the preprint PDF; the PRL version has the `Phys. Rev. Lett. 125 (16): 166001` citation above.

---

## 6. Suggested key narrative arc for the section (optional — ignore if you already have one)

1. Molecular property prediction with GNNs: from MPNNs (flat) to geometric GNNs (3D-aware) — `\citet{gilmer_neural_2017, bronstein_geometric_2021}`.
2. Body-order hierarchy among invariant models: SchNet → DimeNet → spherical/oriented-dihedral models, unified by GWL — `\citet{schutt_schnet_2018, gasteiger_directional_2019, joshi_expressive_2023}`.
3. Chirality is an orthogonal challenge that body-order alone doesn't solve — motivated by Pozdnyakov's incompleteness counterexample — `\citet{pozdnyakov_incompleteness_2020}`.
4. Existing chirality-aware models all inject a signed (parity-odd) feature, but frame it differently: ChIRo (torsions), SphereNet (oriented dihedrals), MolKGNN (signed volumes). None formalise what makes their features work — `\citet{adams_learning_2021, liu_spherical_2022, liu_interpretable_2022}`.
5. Local reference frames as a separate thread, predating DL (`\citet{mian_repeatability_2010, tombari_unique_2010}`), now formalised under Frame Averaging (`\citet{puny_frame_2022}`); ClofNet (`\citet{du_se3_2022}`) builds local frames but remains parity-insensitive, showing the choice of frame set (not the use of frames per se) determines chirality sensitivity.
6. Fully equivariant architectures (`\citet{brandstetter_geometric_2022}`, GWL class) sit above IGWL and largely sidestep the parity question at propagation-time — worth naming as the ceiling, but out of scope for this study.

This arc lets you: (a) reinforce what your Theorem adds over Pozdnyakov, (b) present the three existing chirality-aware models as instances of a unified taxonomy rather than scattered tricks, and (c) motivate Puny et al.'s frame construction as the natural $n$-body generalisation — which is exactly the setup for your LRF experiments.
