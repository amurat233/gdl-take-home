# Notes

## SphereNet is SE(3)-invariant, not E(3)-invariant
After reading Liu et al. (ICLR 2022), SphereNet is de facto SE(3)-invariant. The mechanism: SphereNet projects neighbours onto the plane perpendicular to each edge, then measures relative torsion angles "in the anticlockwise direction" (Section 3.1, Figure 2b). "Anticlockwise" on a plane requires an orientation — determined by the edge direction — which is a cross-product-type (parity-sensitive) operation. Under reflection, anticlockwise becomes clockwise, reversing the torsion angle sequence around chiral centres.

The paper says "invariant to translation and rotation" (Section 1) — correct for proper rotations (SO(3)), but never claims reflection invariance. Figure 3 explicitly demonstrates that SMP "can easily recognize the chirality property" by showing enantiomers receive different torsion sequences.

Empirical confirmation: 98.2% R/S accuracy on ChIRo (vs ~50% expected for chirality-blind).

This supports our thesis: SphereNet's chirality sensitivity comes not from the body order of its features (4-body torsion angles) but from the oriented convention, which is a parity-sensitive operation. If you replaced oriented torsions with unsigned dihedral magnitudes |phi|, SphereNet would lose chirality sensitivity at the same body order.

## R/S detection vs l/d property prediction
SphereNet achieves 98.2% on R/S but only 65.5% on l/d (vs ChIRo's 79.3%). These are fundamentally different tasks:

- **R/S classification** is local chirality *detection*: "what is the handedness at this centre?" The oriented torsion angles directly encode this local arrangement. This is the clean theoretical test for whether a model has parity sensitivity.

- **l/d classification** (levorotatory/dextrorotatory) is global chirality-dependent *property prediction*: "which way does this molecule rotate plane-polarised light?" Optical rotation is a quantum mechanical property depending on coupling between electronic transition dipoles and magnetic dipoles across the entire molecule. The relationship between local 3D geometry and optical rotation is complex and non-local. l/d cannot be predicted from local stereochemistry alone — two molecules with the same R configuration can have opposite optical rotations.

The conformer gap reinforces this: SphereNet drops from 65.5% to 55.2% with a single conformer, because optical rotation in solution is a Boltzmann-weighted average over the conformational ensemble. ChIRo was architecturally designed for this specific problem.

For our experiments: Experiment 2 (R/S) is the sharp theoretical test of parity sensitivity; Experiment 3 (optical rotation) is the harder practical test where model quality matters beyond just having the right symmetry properties.

## Hyperparameter tuning
Hyperparameters are tuned once on Level 1 and reused. This could systematically disadvantage richer feature levels (3a/3b) whose higher-dimensional inputs may benefit from different hidden sizes or learning rates. Worth monitoring; if Level 3a/3b underperform expectations, re-tune before concluding.

## chi = 0 fallback and information propagation
Most atoms in organic molecules have <4 neighbours (all hydrogens, most O and N atoms), so only sp3-type carbons get non-zero signed volume. The chirality signal must propagate from these few atoms through the graph via message passing.

This is likely NOT a problem for shallow models (1-3 layers): the readout has direct access to node embeddings that carry non-zero chi, so a single chiral-centre node with a distinctive embedding is sufficient for graph-level classification. The concern would arise more in very deep models where oversmoothing dilutes per-node signals — the opposite regime from ours.

For the ChIRo R/S task specifically, the chiral centre itself receives chi != 0, and with even 1-2 MP layers its embedding reaches the readout. If anything, the sparsity of chi is a feature: it concentrates chirality information at the atoms where it matters chemically.

Worth verifying empirically: check that chiral-centre atoms in the ChIRo dataset consistently have >=4 neighbours in the bond graph.
