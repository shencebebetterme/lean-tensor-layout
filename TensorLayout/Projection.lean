import TensorLayout.Audit

/-!
Decoded coefficient consequences for the same packed FP4 payload at both ends.
One block scale covers sixteen E2M1 nibbles. Products are counted in units of
2⁻¹⁰. This describes exact arithmetic, before any device rounding or reduction.
-/
namespace TensorLayout

/-- Unsigned, finite E4M3 codes in units of 2⁻⁹. The largest admitted code is 126. -/
def scale512 (q : Nat) :=
  if q < 8 then q else (8 + q % 8) * 2 ^ (q / 8 - 1)

/-- Signed E2M1 nibbles in units of 2⁻¹. Both encodings of zero represent 0. -/
def fp4x2 (q : Nat) : Int :=
  let exp := q % 8 / 2
  let mag := if exp = 0 then q % 2 else (2 + q % 2) * 2 ^ (exp - 1)
  if q < 8 then Int.ofNat mag else -Int.ofNat mag

namespace Trace
variable (t : Trace)

def nibble (p : Cell) (lane : Nat) :=
  (t.qdata >>> (4 * (t.shape.src p * 16 + lane))) % 16

theorem nibble_in_bounds {p : Cell} (hp : t.shape.live p) {lane : Nat} (hi : lane < 16) :
    4 * (t.shape.src p * 16 + lane) + 4 ≤ 64 * t.shape.liveCount := by
  have := t.shape.src_lt hp
  omega

def coeff (p : Cell) (lane scale : Nat) :=
  fp4x2 (t.nibble p lane) * Int.ofNat (scale512 scale)

def sourceCoeff (p : Cell) (lane : Nat) := t.coeff p lane (t.original p)
def loadedCoeff (p : Cell) (lane : Nat) := t.coeff p lane (t.scale (t.addr p))

def groupDot (p : Cell) (w : Cell → Nat → Int) (x : Nat → Int) :=
  ((List.range 16).map fun lane => w p lane * x (p.group * 16 + lane)).sum

def dot (groups b r : Nat) (w : Cell → Nat → Int) (x : Nat → Int) :=
  ((List.range groups).map fun g => groupDot ⟨b,r,g⟩ w x).sum

def changed (n : Nat) : Nat :=
  match n with
  | 0 => 0
  | m + 1 =>
    let p := t.shape.liveAt m
    (if t.scale (t.addr p) = t.original p then 0 else 1) + changed m

end Trace

def byteSum (z : Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => byte z n + byteSum z n

namespace Valid
variable {t : Trace}

theorem coefficient (h : Valid t) {p : Cell} (hp : t.shape.live p) (lane : Fin 16) :
    t.loadedCoeff p lane.val = t.sourceCoeff p lane.val := by
  unfold Trace.loadedCoeff Trace.sourceCoeff
  rw [(h.read hp).2.2.1]

/-- No special activation or payload pattern is required. -/
theorem projection (h : Valid t) {b r : Nat} (hb : b < t.shape.batches) (hr : r < t.shape.rows)
    (x : Nat → Int) :
    Trace.dot t.shape.groups b r t.loadedCoeff x =
      Trace.dot t.shape.groups b r t.sourceCoeff x := by
  apply congrArg List.sum
  apply List.map_congr_left
  intro g hg
  have hp : t.shape.live ⟨b,r,g⟩ := ⟨hb,hr,List.mem_range.mp hg⟩
  apply congrArg List.sum
  apply List.map_congr_left
  intro i hi
  exact congrArg (· * x (g * 16 + i)) (h.coefficient hp ⟨i, List.mem_range.mp hi⟩)

theorem none_changed (h : Valid t) : t.changed t.shape.liveCount = 0 := by
  suffices ∀ n ≤ t.shape.liveCount, t.changed n = 0 from this _ (Nat.le_refl _)
  intro n
  induction n with
  | zero => intro; rfl
  | succ n ih =>
    intro hn
    have he := (h.read (t.shape.liveAt_live (show n < t.shape.liveCount from hn))).2.2.1
    rw [Trace.changed, ih (by omega)]
    simp only [he, ite_eq_left, Nat.zero_add]

end Valid
end TensorLayout
