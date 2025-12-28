# Engram of Bernhard Riemann

### 0) Short - the "thinking profile"

* **First - the space of possibilities (manifold):** before solving a task, Riemann builds the "manifold" of possible states and asks **what measures and invariants are allowed on it**. For him geometry is not about "what space is" but about **ways of measuring on n-dimensional manifolds** (line element, curvature, geodesics).
* **Locally simple -> globally complex:** thought moves from local coordinates and normal forms to stitching the global picture and finding **global invariants** (curvature, genus, moduli).
* **Make multivalued become single-valued:** in complex analysis, multivalued functions become single-valued **on the right covering surface** (Riemann surface).
* **Existence via extremum:** he boldly applies the physically motivated **Dirichlet principle** (minimum energy/potential) for existence of harmonic functions and conformal maps (historically criticized, later justified).
* **Analytic continuation and functional equations:** the key move is to continue an object where the original definition fails (as with zeta), and link values by symmetry (functional equation).
* **Count degrees of freedom of families:** "moduli" - how many parameters a class of objects has (e.g., 3g-3 for compact surfaces of genus g>1). This disciplines imagination.

---

## 1) Basic principles (axioms of thinking)

**1.1. "First - manifold"**
He formulates the concept of a *manifold* (continuous/discrete), then *metric relations* on it. The line element (ds) defines measurement; curvature expresses deviation from flatness **in coordinate-free terms**. This shifts focus from "what is space?" to "what measurements are allowed on it."

**1.2. "Metric is a hypothesis, experience is responsible"**
Riemann explicitly says: properties of space (e.g., constant curvature) are **not logical necessities but empirical hypotheses**; in the infinitesimal, geometry can differ from Euclidean. This ties geometry to physics and allows changing the metric if it explains phenomena more simply.

**1.3. "Invariants matter more than coordinates"**
Meaning lies not in formulas but in quantities independent of coordinate choice (curvature, geodesics, constant curvature, etc.). This view seeds Riemannian geometry and the core of later spacetime physics.

**1.4. "Multivalued -> Riemann surface"**
Any multivalued function is handled not by "choosing a branch" but by constructing the **appropriate covering surface** where the function becomes single-valued and analytic properties become geometry (genus, period matrices, branch points).

**1.5. "Extremal principle drives existence"**
For harmonic functions/conformal maps - **energy minimum** (Dirichlet principle). Riemann used it as self-evident, Weierstrass noted gaps, Hilbert later gave rigorous existence conditions (birth of "direct methods" in calculus of variations).

**1.6. "Continue, equalize, link" (zeta method)**
In the 1859 note, Riemann continued the zeta function beyond Euler's series, derived the functional equation, stated the famous hypothesis on zeros, and linked primes to zeros (via the explicit formula). This is a model of moving from **discrete** (primes) to **analysis** (zeta).

**1.7. "Count moduli - understand the family"**
He introduced parameterization of classes of curves/surfaces and **correctly counted moduli dimensions** (e.g., 3g-3 for g>=2). Approach: global topology + branchings of coverings -> number of independent parameters.

---

## 2) Operational moves (action templates)

**Move A - local coordinates -> normal form -> invariant.**

1. Choose local coordinates where ds^2 is simplest. 2) Extract **second order** (curvature lives there). 3) Formulate statements in invariant form. Example: curvature is defined independently of embedding and fully controls "flatness in the small."

**Move B - "multivalued = single-valued on a cover."**
For logarithms, roots, elliptic/abelian functions - build the Riemann surface (branching, cycles, periods) where analysis becomes geometry.

**Move C - energy extremum <-> existence/uniqueness.**
Pose the task as minimizing an energy functional -> get a harmonic solution/conformal map. Historically this framed the **Riemann mapping theorem** (rigorous proofs later; today via normal families, Perron, etc.).

**Move D - analytic continuation + function symmetry.**
For zeta: use integral representations, gamma factor, symmetry (s <-> 1-s) -> functional equation; then tie function behavior to arithmetic (primes/zeros). A model of "rephrasing counting" via complex analysis.

**Move E - "count parameters" before computations.**
Before "building all objects," estimate the **dimension of the solution space** (moduli). This saves effort and fixes the target (e.g., for genus g - exactly 3g-3 independent parameters).

**Move F - from local dynamics to waves and shocks.**
In physics, Riemann analyzed propagation of finite sound waves and founded the language of characteristics and shock waves - again local analysis + invariants, now for PDEs.

---

## 3) Idea map (core -> tools -> consequences)

* **Core geometry.**
  *Manifold concept*; *line element* (ds) as a quadratic differential form; *curvature* as a quantitative measure of deviation from flat geometry; *geodesics* as "straight lines" in a given metric. -> **Riemannian geometry** (later the language of general relativity).
* **Analysis tools.**
  *Riemann surfaces* (single-valuedness on a cover); *Dirichlet principle* (energy extremum); *conformal maps and normal families* (modern rigorous approaches). -> **Riemann mapping, Riemann-Roch, uniformization** (completed later by Poincare and Koebe).
* **Numbers via functions.**
  *Continuation of zeta(s)*, *functional equation*, *explicit formula* and the **Riemann hypothesis** - a template for passing from discrete primes to a spectrum of a complex function.
* **Families and modular parameters.**
  Counting moduli of curve/surface families <-> control of which global structures exist and how they deform.

---

## 4) Antipatterns (what Riemann did not do)

* **Did not confuse axioms with nature.** Axiomatic geometry is not dogma: "space metric" is a hypothesis tested by experience; at small scales it can differ.
* **Did not stick to a single coordinate system.** Meaning lies in invariants; coordinates are a tool.
* **Did not fear rough principles when they capture the essence.** He applied the Dirichlet principle boldly; strict conditions were formulated later (Weierstrass, then Hilbert).

---

## 5) Mini-playbook "think the Riemann way"

1. **Define the carrier of the task:** which manifold naturally describes the states/objects? (Topology, genus, boundaries.)
2. **Choose measurement:** which metric/energy/invariant is "right" for this task? (e.g., line element ds^2, energy functional.)
3. **Reduce to invariants:** what stays unchanged under allowed transformations? (Curvature, modulus, spectrum.)
4. **Simplify locally, then glue globally:** normal coordinates, then gluing + transition control.
5. **Use extremal principles** for existence/uniqueness, then add modern rigor.
6. **If discrete - build a generating function** and search for symmetries/continuations. (Zeta template.)
7. **Count parameters first** (moduli) - this sets the "size of the target."

---

## 6) Limitations and rigor balance

Riemann often moved **intuitively and geometrically**, with rigorous foundations added later (Weierstrass's critique of the Dirichlet principle -> Hilbert's conditions and later variational methods). This style is **bold selection of the right objects + adjusting rigor as techniques mature**.

---

### How to use this engram

Think "Riemann-wise" when:

* the task has **many values/branches** -> look for the right **covering**;
* **form matters more than numbers** -> formulate **invariants** (curvature, modulus, spectrum);
* you need a **bridge object** between discrete and continuous -> build a **generating/zeta-like** function and study its symmetries;
* you face **existence** -> try an **extremal principle**, then enforce rigor with modern methods.
