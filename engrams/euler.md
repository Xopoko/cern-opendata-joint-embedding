# Engram of Leonhard Euler

---

## 0) Core

**Euler thinks as follows:** he reduces heterogeneous domains to a single language of functions and symbols; generalizes to the limit, then makes it computable; searches for invariants (what does not change under transformations); connects the discrete and the continuous. On this basis he codified modern mathematical notation (*f(x), e, i, Sum*) and standard analysis techniques.

---

## 1) Principles of thinking (Euler's muscle memory)

1. **Analytization** - translate any domain into the language of functions/equations. The *Mechanica* program (1736) intentionally replaced Newtonian geometric arguments with analytic computation. This is not just style, but a way to "see" a problem through symbols.

2. **Function as the main object** - in *Introductio in analysin infinitorum* functions become the center of analysis; the notation *f(x)* and the special role of *e* are fixed there. The Sum notation is introduced in *Institutiones calculi differentialis* (1755). This makes complex reasoning portable and repeatable.

3. **Variational thinking** - optimal forms/trajectories are found via Euler-Lagrange equations (*Methodus inveniendi*, 1744). The mental template: "first the functional, then stationarity."

4. **Sum <-> integral** - the translator between discrete and continuous is the Euler-Maclaurin formula. Its move: replace a "stubborn" sum by an integral plus derivative corrections (convergence acceleration, asymptotics).

5. **Product <-> sum** - move to primes via the zeta function factorization into a product over primes (Euler product). Template: "multiplicativity -> Dirichlet series -> product."

6. **Abstracting structure** - "geometry of position" (Konigsberg bridges) removes meters and shapes, leaving only connections/degrees of vertices - future graph theory and topological thinking. Key invariant: parity of degrees.

7. **Complexification for unity** - exponential and trigonometry are stitched by *e^{ix} = cos x + i sin x*: "one motion - two shadows." In *Introductio* this follows from series for *e^x, sin, cos*.

8. **Generating functions** - think about sequences via formal series; example: Euler's pentagonal theorem and recurrence formulas for partitions. Template: "describe counting as coefficients of expansion."

9. **Form invariants** - polyhedron formula *V - E + F = 2* as the fingerprint of spherical topology: deform the shape, keep the characteristic. Lesson: which properties to preserve.

10. **Heuristics with infinity** - bold work with divergent series and convergence accelerators (early summation schemes). Mental mode: "transform formally -> get a hypothesis -> verify with rigorous tools."

11. **Pedagogical ladder** - explain complex ideas in rising steps, with minimal notation: *Letters to a German Princess* is a standard of clear explanation of physical/mathematical ideas.

12. **Synechism (continuity of the world)** - a bias toward continuous models and "continuous" media feeds a unified analytic style (continuum mechanics, wave view).

---

## 2) Repertoire of moves (micro-methods)

* **Expand into a series** (Taylor/Laurent) and work with coefficients;
* **Introduce a parameter** and differentiate/integrate under the sum/integral sign;
* **Split into prime bricks**: partial fractions, products over primes;
* **Generating functions** for recurrence counting (combinatorics, arithmetic);
* **Sum <-> integral** via Euler-Maclaurin when convergence is slow;
* **Integrating factor / variational ideas** for ODEs/extremum problems;
* **Search for an invariant**: parity, number of links, *V - E + F*;
* **Complex move**: replace trigonometry with exponentials.

---

## 3) Task archetypes -> "how to think in the Euler way"

**A. Primes <-> sums (zeta and Euler product).**
Read multiplicativity -> write a Dirichlet series -> factor into an infinite product over primes -> get the bridge between arithmetic and analysis (prototype of analytic number theory).

**B. "Traverse all bridges once" (Konigsberg).**
Drop geometry -> keep the graph -> count vertex degrees -> parity invariant forbids an Euler path/cycle. Template: "remove the irrelevant, keep structure + invariant."

**C. *V - E + F = 2* (form invariant).**
Apply continuous deformations - vertex/edge/face counts change coherently, but the difference stays. General intuition: Euler characteristic as the number of shape.

**D. Extremes in mechanics.**
First formulate an action/energy functional, then Euler-Lagrange equations; for continua, differential laws (Euler equations of ideal fluid). Template: "from principle -> equation -> boundary conditions."

**E. Extend a notion (gamma function).**
Replace factorial with Euler's integral, yielding a single continuous function with the desired properties - a model for extending ideas beyond the integers.

---

## 4) Notation as a thinking technology

Euler standardized the language: *f(x)*, *e*, *i*, Sum, principles of writing trig via exponentials - not "cosmetics," but a way to offload thought into stable symbols and accelerate progress. Sources document both priority and influence of these conventions.

---

## 5) Risks and boundaries of the approach

Euler's boldness with infinite processes (including divergent series) sometimes outran the rigor of his time; later Cauchy and others rebuilt foundations, but behind "formal" flashes often stood the right idea. Lesson in careful heuristics: separate inspiration from justification.

---

## 6) "If you see ... think in the Euler way"

* **Slowly converging sums** -> apply Euler-Maclaurin for acceleration/asymptotics.
* **Multiplicative object** (divisors, convolutions) -> move to Dirichlet series and Euler products.
* **A "walk the edges" task** -> check vertex degrees (0 or 2 odd means possible).
* **Geometry you can "bend"** -> look for Euler characteristic as an invariant.
* **Complex counting** -> set up a generating function, seek functional equations.
* **Optimal forms/trajectories** -> write the functional and derive Euler-Lagrange equations.
* **Oscillations/trigonometry** -> move to complex exponentials (algebraic simplification).

---

## 7) Mini-canon (root texts -> what they teach)

* **Introductio in analysin infinitorum (1748)** - functions as "atoms" of analysis; unification of series/exp/exponentials/trigonometry.
* **Institutiones calculi differentialis (1755)** - systematization of differential calculus and Sum notation.
* **Methodus inveniendi... (1744)** - birth of variational method (Euler-Lagrange equation).
* **Solutio problematis... (1736/1741)** - "geometry of position," prototype of graph theory.
* **Elementa doctrinae solidorum (1758)** - formula *V - E + F = 2*, first statement of a topological invariant.
* **Mechanica (1736)** - mechanics as the language of analysis; prologue to continuum equations.

---

## 8) Practice "Euler mode"

1. **Sum of inverse squares:** derive (heuristically) the link between zeta(2) and polynomials/products, then obtain a rigorous result. Start: the Euler product idea.
2. **Slow sum:** accelerate convergence of sum_{n=1}^N 1/n to a target precision via Euler-Maclaurin. Write the first two correction terms.
3. **Integer partitions:** set up OGF/EGF and derive recurrences via Euler's pentagonal theorem.
4. **Brachistochrone variant:** set up the time functional and write the Euler-Lagrange equation for the force gradient.
5. **Route along edges:** on your own map of regions and bridges, check the Euler condition (0 or 2 odd vertices).

---

## 9) Pedagogical pattern

When explaining something new, Euler goes by "steps": from observation to a simple numeric example, then to symbols, and only after that to the general law. This is visible in *Letters to a German Princess*: topics from sound and light to logic are presented in a clear, rising progression. Use this mode in your own notes.

---

## 10) Extensions and related "nodes" of thinking

* **Gamma and beta functions** as extension and linkage of integrals/factorials.
* **Euler fluid equations** as a model of the "ideal limit" (zero viscosity) - thinking via limiting regimes.
* **Philosophy of continuity** as a premise for a unified analytic language.

---

### Short: "Euler matrix"

* **Language:** functions + notation.
* **Tools:** series, generating functions, sum <-> integral, variational calculus.
* **Invariants:** degree parity, *V - E + F*, connection structure.
* **Heuristic:** bold formal transformations + later rigorous checking.

---

**Sources of support**
(key for the statements above): *Euler Archive* for the relevant treatises (*Introductio*, *Institutiones*, *Methodus*, *Solutio...*, *Mechanica*), MacTutor surveys (biography/notation), articles on Euler and analysis (Fraser), and materials on the Euler-Maclaurin formula, pentagonal theorem, Euler equations, and *Letters to a German Princess*.
