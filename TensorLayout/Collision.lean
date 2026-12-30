import TensorLayout.Projection

/-!
A sufficient condition for an all-ones probe to miss a wrong scale.
The changed groups may have different scales but share one balanced pattern
of 16 FP4 nibbles. This lets a small certificate derive the exact count of
changed coefficients without trusting a CPU count or enumerating every lane
in the kernel.
-/
namespace TensorLayout

def code (word lane : Nat) : Int := fp4x2 ((word >>> (4 * lane)) % 16)
def codeSum (word : Nat) := ((List.range 16).map (code word)).sum
def nonzeros (word : Nat) :=
  ((List.range 16).filter fun i => decide (code word i ≠ 0)).length

namespace Trace
variable (t : Trace)

def block (p : Cell) := (t.qdata >>> (64 * t.shape.src p)) % 2^64

theorem block_lane (p : Cell) {i : Nat} (hi : i < 16) :
    fp4x2 (t.nibble p i) = code (t.block p) i := by
  unfold nibble block code
  rw [show 4 * (t.shape.src p * 16 + i) = 64 * t.shape.src p + 4 * i by omega,
      Nat.shiftRight_add]
  simp only [Nat.shiftRight_eq_div_pow]
  have he : (2 : Nat)^64 = 2^(4*i) * 2^(64-4*i) := by
    rw [← Nat.pow_add, show 4*i + (64-4*i) = 64 by omega]
  have hd : 16 ∣ 2^(64-4*i) := Nat.pow_dvd_pow 2 (show 4 ≤ 64-4*i by omega)
  rw [he, Nat.mod_mul_right_div_self, Nat.mod_mod_of_dvd _ hd]

def groupChanges (p : Cell) :=
  ((List.range 16).filter fun i => decide (t.loadedCoeff p i ≠ t.sourceCoeff p i)).length

def changedCoeffs : Nat → Nat
  | 0 => 0
  | n + 1 => t.groupChanges (t.shape.liveAt n) + changedCoeffs n

private theorem sum_times (l : List Nat) (f : Nat → Int) (c : Int) :
    (l.map fun i => f i * c).sum = (l.map f).sum * c := by
  induction l with
  | nil => simp
  | cons a l ih => simp only [List.map_cons, List.sum_cons, ih, Int.add_mul]

theorem ones_factor (p : Cell) (s : Nat) :
    ((List.range 16).map fun i => t.coeff p i s * 1).sum =
      codeSum (t.block p) * Int.ofNat (scale512 s) := by
  rw [codeSum, ← sum_times]
  apply congrArg List.sum
  apply List.map_congr_left
  intro i hi
  rw [coeff, Int.mul_one, t.block_lane p (List.mem_range.mp hi)]

end Trace

def Balanced (t : Trace) (word : Nat) : Prop :=
  codeSum word = 0 ∧
  ∀ p, t.shape.live p → t.scale (t.addr p) ≠ t.original p →
    t.block p = word ∧ scale512 (t.scale (t.addr p)) ≠ scale512 (t.original p)

def testBalance (t : Trace) (word : Nat) :=
  (codeSum word == 0) && allBelow (fun i =>
    let p := t.shape.liveAt i
    t.scale (t.addr p) == t.original p ||
      (t.block p == word && scale512 (t.scale (t.addr p)) != scale512 (t.original p)))
      t.shape.liveCount

theorem balanced {t : Trace} {word : Nat} (h : testBalance t word = true) : Balanced t word := by
  simp only [testBalance, Bool.and_eq_true, allBelow_iff, Bool.or_eq_true, beq_iff_eq,
    bne_iff_ne] at h
  refine ⟨h.1, fun p hp ne => ?_⟩
  have hx := h.2 _ (t.shape.src_lt hp)
  rw [t.shape.liveAt_src hp] at hx
  exact hx.resolve_left ne

namespace Balanced
variable {t : Trace} {word : Nat}

theorem ones (h : Balanced t word) {b r : Nat} (hb : b < t.shape.batches)
    (hr : r < t.shape.rows) :
    Trace.dot t.shape.groups b r t.loadedCoeff (fun _ => 1) =
      Trace.dot t.shape.groups b r t.sourceCoeff (fun _ => 1) := by
  apply congrArg List.sum
  apply List.map_congr_left
  intro g hg
  let p : Cell := ⟨b,r,g⟩
  have hp : t.shape.live p := ⟨hb, hr, List.mem_range.mp hg⟩
  change ((List.range 16).map fun i => t.coeff p i (t.scale (t.addr p)) * 1).sum =
    ((List.range 16).map fun i => t.coeff p i (t.original p) * 1).sum
  rw [t.ones_factor, t.ones_factor]
  by_cases he : t.scale (t.addr p) = t.original p
  · rw [he]
  · rw [(h.2 p hp he).1, h.1, Int.zero_mul, Int.zero_mul]

private theorem group_count (h : Balanced t word) {p : Cell} (hp : t.shape.live p) :
    t.groupChanges p =
      (if t.scale (t.addr p) = t.original p then 0 else 1) * nonzeros word := by
  by_cases he : t.scale (t.addr p) = t.original p
  · simp [Trace.groupChanges, Trace.loadedCoeff, Trace.sourceCoeff, he]
  · rw [ite_eq_right he, Nat.one_mul]
    obtain ⟨hw, hn⟩ := h.2 p hp he
    apply congrArg List.length
    apply List.filter_congr
    intro lane hl
    apply decide_eq_decide.mpr
    simp only [Trace.loadedCoeff, Trace.sourceCoeff, Trace.coeff,
      t.block_lane p (List.mem_range.mp hl), hw]
    constructor
    · intro ne hz
      exact ne (by rw [hz, Int.zero_mul, Int.zero_mul])
    · intro nz e
      exact hn (Int.ofNat_inj.mp (Int.eq_of_mul_eq_mul_left nz e))

theorem count (h : Balanced t word) :
    t.changedCoeffs t.shape.liveCount = t.changed t.shape.liveCount * nonzeros word := by
  suffices ∀ n ≤ t.shape.liveCount, t.changedCoeffs n = t.changed n * nonzeros word
    from this _ (Nat.le_refl _)
  intro n
  induction n with
  | zero => simp [Trace.changedCoeffs, Trace.changed]
  | succ n ih =>
    intro hn
    have hp := t.shape.liveAt_live (show n < t.shape.liveCount from hn)
    rw [Trace.changedCoeffs, h.group_count hp, ih (by omega), Trace.changed]
    exact (Nat.add_mul ..).symm

end Balanced
end TensorLayout
