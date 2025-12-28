# Engram of Andrey Kolmogorov

### TL;DR - signature

1. **Axiomatize -> model -> check limits.** Probability is a measure on a sigma-algebra, a random variable is a measurable function. All later constructions grow from this.
2. **Stitch local descriptions into global ones.** If finite-dimensional distributions are consistent, a process exists (extension theorem).
3. **Tail events are radical.** Their probabilities are either 0 or 1 (0-1 law).
4. **Structure <-> randomness via algorithms.** Information in an object is the length of the shortest program that generates it (algorithmic/Kolmogorov complexity). It is uncomputable, but defines an "ideal" of modeling and the shortest-description principle.
5. **Scale invariance.** In turbulence: cascade and the spectrum law ~ k^{-5/3} (K41), later refined (K62).
6. **Represent the complex as a sum of the simple.** Any continuous multivariate function can be decomposed into a superposition of one-dimensional ones (Kolmogorov-Arnold theorem).
7. **Preserve order under perturbations.** In integrable dynamics, some quasiperiodic tori survive small perturbations (KAM theory).
8. **Pedagogical program.** Early axiomatic approach, elements of analysis, and problem-based learning in school (the "Kolmogorov reform").

---

## 1) Core: how he "made" theory

* **Probability as a measure.** Basis is the triple (Omega, F, P); random variable equals measurable function; countable additivity. Fixed in *Foundations of the Theory of Probability* (1933; Russian "Basic concepts..."; English trans. 1956).
* **Working grammar:** sigma-algebras, measures, almost sure (a.s.), limit transitions. In the encyclopedic article on probability space it is emphasized that this apparatus is the "Kolmogorov concept."

**Reasoning template:**

> Axiomatize -> build "small" (finite-dimensional) objects -> prove consistency -> extend to an "infinite" object -> study tail/regularity/invariants.

* **Extension to a process.** Daniell-Kolmogorov extension: consistent finite-dimensional distributions => a stochastic process with those marginals exists. A practical way to "launch" Brownian motion from Gaussian blocks.
* **Path continuity from moment bounds.** Kolmogorov continuity theorem: moment bounds on increments imply a continuous modification and even local Holder continuity.
* **Tail events.** Kolmogorov 0-1 law: anything independent of a finite number of observations happens almost surely or almost never. Heuristic: "solve on the tail, not on the prefix."

---

## 2) Operators/patterns (theorems as thinking moves)

* **K-operator "Markov":** forward/backward Kolmogorov equations for continuous Markov processes - a way to translate probabilities into PDEs.
* **K-operator "sum convergence":** three-series theorem - criterion for almost sure convergence of random series (often a short path to the strong law of large numbers).
* **K-operator "empirics vs model":** Kolmogorov-Smirnov criterion - compare empirical and theoretical CDF without parametric assumptions.
* **K-operator "superposition":** Kolmogorov-Arnold theorem: represent a multivariate continuous function as a sum/composition of univariate ones - a mental move to "unfold" multivariate structure into 1D profiles.
* **K-operator "stability to perturbations":** KAM theory - search for strongly irrational frequencies; many invariant tori survive small nonlinear corrections.

---

## 3) "Structure <-> randomness": algorithmic optics

* **Define information by algorithm.** *Algorithmic (Kolmogorov) complexity* of a string is the length of the shortest program generating it on a universal machine. It is **uncomputable**, but sets an ideal of descriptive simplicity (invariant up to a constant).
* **From idea to practice:** the *minimum description length* (MDL) principle - choose the model giving the shortest encoding of data (applied shadow of Kolmogorov complexity; roots in Rissanen, ties to AIT).
* **Kolmogorov's first step:** "Three approaches to the definition of the concept of quantity of information" (1965) - framing the algorithmic view of information and "incompressibility" as a randomness criterion for individual objects.

---

## 4) Scale and physics: how to think about "chaos"

* **K41/K62 methodology:** at very large Reynolds numbers, small scales are "universal," determined only by viscosity (nu) and dissipation rate (epsilon) => Kolmogorov microscales and energy spectrum (E(k) proportional to epsilon^{2/3} k^{-5/3}), then refined with intermittency. This is a classic example of thinking via **invariants and dimensional analysis**.
* **How to use the move (outside hydrodynamics):** find "inertial ranges" between sources and dissipation, where behavior is governed by a pair of invariants; check power laws on log-log plots.

---

## 5) "Simplify without loss": two representation ideas

* **Superposition of 1D functions** (see above) - a universal language of assembling complex dependencies from simple modules; historical motivation for K-network style architectures in modern ML.
* **Stability to perturbations (KAM)** - unfold reasoning as: integrable structure -> Diophantine conditions -> "most" tori survive. A general stability template for complex systems.

---

## 6) Pedagogical program as continuation of method

* **Essence of the reform:** early introduction of sets/functions/proofs, elements of analysis and probability in mass schooling; emphasis on problem-solving and logical exposition. Historical overviews and analysis of successes/failures are in Neretin, Borovik, and others.
* **Implementation and influence:** participation in textbooks, role in the reform, support of olympiad and math circle movement; overall contribution to pedagogy noted in Britannica.

---

## 7) Heuristic "Kolmogorov vocabulary"

* **Axiomatize concepts before computing.**
* **Build infinite objects via consistent finite ones.** (extension)
* **Seek tail formulations - they are black/white.** (0-1 law)
* **Start with invariants and scales, then details.** (K41)
* **Break multivariate structure into 1D projections.** (superposition)
* **Compression = generalization.** If your model saves description length, you are on the right track. (AIT/MDL)
* **Check empirics without extra assumptions.** (K-S test)

---

## 8) Mini checklist "think like Kolmogorov"

1. **What is my (Omega, F, P)?** What is measurable and where is "almost everywhere" allowed?
2. **Which finite-dimensional blocks do I know and are they consistent?** If yes, lift to a process.
3. **Is there a tail formulation of the question?** Then the answer is hard (0 or 1).
4. **Do I have enough moment bounds on increments?** If yes, demand a continuous modification.
5. **Is there a scale regime and invariants?** Check for a power law.
6. **What is the "description cost" of the model?** Compare code length/complexity and accuracy (MDL/AIT).
